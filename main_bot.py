import os
import asyncio
import logging
from pathlib import Path
from typing import Tuple, Any, Dict, List, Optional
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
import pandas as pd

import torch
from ultralytics import YOLO

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command
from aiogram.types import (
    Message, FSInputFile, ReplyKeyboardMarkup, KeyboardButton, InputMediaPhoto
)

# --- пайплайны ---
from do_letterbox import CarLetterboxPipeline  # детектор
from angle_infer import AngleInferencePipeline  # угол
from model_classifier import ResnetModelClassifier # модель

from dotenv import load_dotenv

load_dotenv()

# ================== НАСТРОЙКИ ==================
BOT_TOKEN = os.getenv("API_TOKEN")
YOLO_WEIGHTS = "checkpoints/yolov8s.pt"
CAR_CLASSES = "checkpoints/class_names.csv"
ANGLE_CKPT = "checkpoints/ang_class_very_best.pth"
MODEL_CKPT = "checkpoints/car_classifier.pth"

CONF_TH = 0.75
MIN_AREA_RATIO = 0.01
MAX_AREA_RATIO = 0.80
EXPAND = 1.10
OUT_SIZE: Tuple[int, int] = (224, 224)
YOLO_IMGSZ = 640

OUTPUT_DIR = Path("tg_tmp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Сессия: минимум разницы по углу и требуемое число разных ракурсов
MIN_GAP_DEG = 25.0
TARGET_SHOTS = 4

# Ограничим одновременный инференс для MVP
INFER_CONCURRENCY = 1
sem = asyncio.Semaphore(INFER_CONCURRENCY)

# Кнопки
NEW_SESSION_LABEL = "🚀 Новая сессия"
END_SESSION_LABEL = "❌ Завершить"
MAIN_KB = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=NEW_SESSION_LABEL), KeyboardButton(text=END_SESSION_LABEL)]],
    resize_keyboard=True
)


# ================== ВСПОМОГАТЕЛЬНОЕ: УГЛЫ/ГАРД ==================
def ang_diff_deg(a_deg: np.ndarray, b_deg: float) -> np.ndarray:
    """
    Вектор разниц углов по модулю (0..180], учёт окружности: min(|a-b|, 360-|a-b|)
    """
    d = np.abs(a_deg - b_deg) % 360.0
    return np.minimum(d, 360.0 - d)


class SessionAngleGuard:
    """
    Простое правило: принимаем новый кадр, если он достаточно отличается по углу
    от уже принятых. Для 4 ракурсов типично 60–70°.
    """
    def __init__(self, min_gap_deg: float = 60.0):
        self.min_gap = float(min_gap_deg)
        self.angles: List[float] = []

    def consider(self, angle_deg: float) -> Tuple[bool, float]:
        """
        Возвращает (accept, min_diff_deg).
        accept=True, если минимальная разница по углу с уже принятыми >= min_gap.
        """
        if not self.angles:
            self.angles.append(float(angle_deg))
            return True, 180.0

        diffs = ang_diff_deg(np.array(self.angles, dtype=np.float32), float(angle_deg))
        min_diff = float(diffs.min()) if diffs.size > 0 else 180.0

        if min_diff >= self.min_gap:
            self.angles.append(float(angle_deg))
            return True, min_diff
        return False, min_diff


@dataclass
class SessionEntry:
    angle: float
    min_diff: float
    crop_path: Path
    score: Optional[float] = None
    bbox: Optional[Tuple[int, int, int, int]] = None


@dataclass
class SessionState:
    guard: SessionAngleGuard
    target_count: int = TARGET_SHOTS
    entries: List[SessionEntry] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# Память по чатам (MVP, в памяти процесса)
SESSIONS: Dict[int, SessionState] = {}


# ================== ИНИЦИАЛИЗАЦИЯ МОДЕЛЕЙ ==================
def build_models(device_str: str = None):
    device = torch.device(device_str) if device_str else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # YOLO
    yolo = YOLO(YOLO_WEIGHTS)

    # Пайплайн кропа
    crop_pipe = CarLetterboxPipeline(
        yolo=yolo,
        conf_th=CONF_TH,
        min_area_ratio=MIN_AREA_RATIO,
        max_area_ratio=MAX_AREA_RATIO,
        expand=EXPAND,
        out_size=OUT_SIZE,
        on_fail="return_none",   # если нет машины — вернём None
        imgsz=YOLO_IMGSZ
    )

    # Пайплайн угла
    angle_pipe = AngleInferencePipeline(
        ckpt_path=ANGLE_CKPT,
        device=device,
        img_size=OUT_SIZE[0]
    )

    model_pipe = ResnetModelClassifier(
        path_trained_params_model = MODEL_CKPT,
        classes = pd.read_csv(CAR_CLASSES, header=None)[0].astype(str).tolist(), #TO_DO нормально считывать кол-во классов
        device = device
    ) # объединять классы опционально. Для 33-х одинаково выглядящих моделей

    # Лёгкий прогрев (опционально)
    try:
        dummy = Image.new("RGB", OUT_SIZE, (0, 0, 0))
        _ = angle_pipe.predict(dummy)
    except Exception as e:
        logging.warning(f"Warmup failed: {e}")

    return crop_pipe, angle_pipe, model_pipe


CROP_PIPE, ANGLE_PIPE, MODEL_PIPE = build_models()


# ================== СИНХРОННЫЙ ИНФЕРЕНС (ОБЕРНУТ В to_thread) ==================
def _run_full_infer(pil_img: Image.Image):
    """
    PIL -> (кроп, мета) -> угол, эмбеддинг
    """
    out = CROP_PIPE(pil_img, return_info=True)
    if out is None:
        return None

    crop_img, info = out  # PIL 224x224, словарь

    angle, emb, _ = ANGLE_PIPE.predict(crop_img)
    sorted_probs, top_classes = MODEL_PIPE.predict(crop_img)

    return angle, emb, info, crop_img, sorted_probs, top_classes


async def run_full_infer_async(pil_img: Image.Image):
    return await asyncio.to_thread(_run_full_infer, pil_img)


# ================== AIROGRAM ==================
bot = Bot(BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "👋 Привет! Это MVP-проверка ракурсов.\n"
        "Нажми «🚀 Новая сессия», затем пришли 4 фото машины с разных углов.\n"
        f"Минимальная разница между ракурсами: {int(MIN_GAP_DEG)}°.",
        reply_markup=MAIN_KB
    )


@dp.message(Command("new"))
@dp.message(F.text == NEW_SESSION_LABEL)
async def new_session(message: Message):
    chat_id = message.chat.id
    SESSIONS[chat_id] = SessionState(guard=SessionAngleGuard(min_gap_deg=MIN_GAP_DEG))
    await message.answer(
        f"✅ Сессия запущена. Цель — {TARGET_SHOTS} разных ракурса.\n"
        f"Присылай фото. Я буду проверять, чтобы каждый ракурс отличался как минимум на {int(MIN_GAP_DEG)}°.",
        reply_markup=MAIN_KB
    )


@dp.message(Command("cancel"))
@dp.message(F.text == END_SESSION_LABEL)
async def end_session(message: Message):
    chat_id = message.chat.id
    state = SESSIONS.pop(chat_id, None)
    if not state or not state.entries:
        await message.answer("ℹ️ Активной сессии нет. Нажми «🚀 Новая сессия» для старта.", reply_markup=MAIN_KB)
        return

    # Отчёт по имеющимся снимкам
    angles = [e.angle for e in state.entries]
    diffs = [e.min_diff for e in state.entries]
    summary = "Сессия завершена вручную.\n" \
              + "\n".join(f"#{i+1}: {angles[i]:.1f}° (minΔ={diffs[i]:.1f}°)" for i in range(len(angles)))
    await message.answer(summary, reply_markup=MAIN_KB)

    # Отправим кропы одной группой
    media = [InputMediaPhoto(media=FSInputFile(e.crop_path), caption=f"#{i+1}: {e.angle:.1f}°")
             for i, e in enumerate(state.entries)]
    try:
        await message.answer_media_group(media)
    except Exception:
        # Игнорируем, если вдруг Telegram не принял группу
        pass


@dp.message(F.photo)
async def handle_photo(message: Message):
    chat_id = message.chat.id

    # Проверим, есть ли активная сессия
    state = SESSIONS.get(chat_id)
    if state is None:
        await message.answer("⚠️ Сначала нажми «🚀 Новая сессия», чтобы я сравнивал ракурсы.", reply_markup=MAIN_KB)
        return

    async with sem:
        local_in = None
        try:
            # Берём самое большое фото
            photo = message.photo[-1]
            file = await bot.get_file(photo.file_id)

            # Скачиваем локально
            local_in = OUTPUT_DIR / f"in_{photo.file_unique_id}.jpg"
            await bot.download_file(file.file_path, destination=local_in)

            # Открываем как PIL и считаем
            with Image.open(local_in).convert("RGB") as pil:
                result = await run_full_infer_async(pil)

            if result is None:
                await message.answer("🚗 Машина не помещается на фото, либо слишком далеко. Держи автомобиль по центру кадра так, " \
                "чтобы все его части помещались внутрь кадра с отступом от границ фотографии.")
                return

            angle, emb, info, crop_img, sorted_probs, top_classes = result

            # Сохраним кроп
            local_crop = OUTPUT_DIR / f"crop_{photo.file_unique_id}.jpg"
            crop_img.save(local_crop, quality=90)

            score = info.get("score", None)
            raw_box = info.get("raw_box", None)
            bbox_txt = ""
            if raw_box is not None:
                x1, y1, x2, y2 = raw_box
                bbox_txt = f"\nBBox: ({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)})"
            score_txt = f"\nYOLO score: {score:.3f}" if score is not None else ""

            # Секция состояния сессии
            async with state.lock:
                accept, mindiff = state.guard.consider(angle)

                if not accept:
                    await message.answer_photo(
                        FSInputFile(local_crop),
                        caption=(
                            f"🔁 Похожий ракурс: {angle:.1f}°. Минимальная разница до уже принятых: {mindiff:.1f}°."
                            f"Нужно ≥ {int(MIN_GAP_DEG)}°. Попробуй изменить ракурс.{score_txt}{bbox_txt}"
                        )
                    )
                    return

                # Приняли снимок
                entry = SessionEntry(
                    angle=angle,
                    min_diff=mindiff,
                    crop_path=local_crop,
                    score=score,
                    bbox=(int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3])) if raw_box else None
                )
                state.entries.append(entry)

                top3 = top_classes[:3]
                cls_txt = ", ".join([f"{name} ({prob:.2f})" for name, prob in top3])

                remain = state.target_count - len(state.entries)
                await message.answer_photo(
                    FSInputFile(local_crop),
                    caption=(
                        f"✅ Принято #{len(state.entries)}: {angle:.1f}° (minΔ={mindiff:.1f}°)."
                        f"\nАвтомобиль: {cls_txt}."
                        f"\nОсталось снимков: {max(remain, 0)}."
                        f"{score_txt}{bbox_txt}"
                    )
                )

                # Если набрали нужное число разных ракурсов — завершаем автоматически
                if len(state.entries) >= state.target_count:
                    angles = [e.angle for e in state.entries]
                    diffs = [e.min_diff for e in state.entries]

                    summary = "🎉 Сессия завершена: получены 4 разных ракурса.\n" \
                              + "\n".join(f"#{i+1}: {angles[i]:.1f}° (minΔ={diffs[i]:.1f}°)"
                                          for i in range(len(angles)))

                    await message.answer(summary)

                    # Отправим кропы одной группой
                    media = [InputMediaPhoto(media=FSInputFile(e.crop_path),
                                             caption=f"#{i+1}: {e.angle:.1f}°")
                             for i, e in enumerate(state.entries)]
                    try:
                        await message.answer_media_group(media)
                    except Exception:
                        pass

                    # Снимем состояние
                    SESSIONS.pop(chat_id, None)
                    await message.answer("Готово! Нажми «🚀 Новая сессия», чтобы начать заново.", reply_markup=MAIN_KB)

        except Exception as e:
            logging.exception("Inference error")
            await message.answer(f"❌ Ошибка инференса: {e}")
        finally:
            # Чистим входной файл
            try:
                if local_in:
                    local_in.unlink(missing_ok=True)
            except Exception:
                pass


@dp.message()
async def handle_other(message: Message):
    await message.answer("ℹ️ Принимаю только фотографии. Для старта нажми «🚀 Новая сессия».", reply_markup=MAIN_KB)


async def main():
    logging.basicConfig(level=logging.INFO)
    print("🤖 Бот запущен. Ожидаю фото...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
