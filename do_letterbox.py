import math
from typing import Tuple, Union, Literal, Optional, Dict, Any
from PIL import Image
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path

@torch.inference_mode()
def extract_car_boxes(result, names, conf_th: float, min_area_ratio: float, max_area_ratio: float):
    boxes_out = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return boxes_out

    #Информация об изображении
    H, W = result.orig_shape  # (h, w)
    frame_area = float(H * W)

    cH = H / 2.0
    cW = W / 2.0

    dH = H / 100.0
    dW = W / 100.0

    best = None
    best_area = -1.0

    for c, p, (x1, y1, x2, y2) in zip(
        boxes.cls.tolist(),
        boxes.conf.tolist(),
        boxes.xyxy.tolist()
    ):
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = max(0.0, (x2 - x1))
        h = max(0.0, (y2 - y1))

        # Оставляем только машины
        if names[int(c)] != "car":
            continue
        # Порог уверенности
        if p <= conf_th:
            continue
        
        #Не слишком ли далеко центр ббокса от центра кадра
        if abs(cW - cx) > (cW / 2.0) or abs(cH - cy) > (cH / 2.0):
            continue

        # Порог минимальной доли площади кадра
        area = w * h
        if min_area_ratio > 0.0 and frame_area > 0.0:
            if (area / frame_area) < min_area_ratio:
                continue

        # Порог максимальной доли площади кадра
        if max_area_ratio > 0.0 and frame_area > 0.0:
            if (area / frame_area) > max_area_ratio:
                continue

        # Чтобы не было обрезанных ббоксов машин
        if x1 <= dW or y1 <= dH or abs(W - x2) <= dW or abs(H - y2) <= dH:
            continue

        # Выбираем самый большой бокс
        if area > best_area:
            best_area = area
            best = [float(x1), float(y1), float(x2), float(y2), float(p)]

    if best is not None:
        boxes_out.append(best)

    return boxes_out

@torch.inference_mode()
def infer_one(yolo, image, conf_th: float, min_area_ratio: float, max_area_ratio: float, imgsz: int = 640):
    """
    Инференс для одной картинки.
    Возвращает dict с полями:
      - has_car: bool
      - boxes: список из 0 или 1 бокса [x1, y1, x2, y2, score]
    """
    results = yolo(image, imgsz=imgsz, batch=1, verbose=False)
    r = results[0]
    names = r.names
    bxs = extract_car_boxes(r, names, conf_th, min_area_ratio, max_area_ratio)
    return {"has_car": len(bxs) > 0, "boxes": bxs}

def expand_and_clip_bbox(x1, y1, x2, y2, W, H, expand=1.2, min_side=0):
    """Расширить bbox и обрезать по границам. Вернёт целочисленный (l,t,r,b)."""
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = max(1.0, (x2 - x1))
    h = max(1.0, (y2 - y1))

    w2 = w * float(expand)
    h2 = h * float(expand)

    if min_side and (w2 < min_side or h2 < min_side):
        scale = max(min_side / w2, min_side / h2)
        w2 *= scale
        h2 *= scale

    l = cx - w2 / 2.0
    t = cy - h2 / 2.0
    r = cx + w2 / 2.0
    b = cy + h2 / 2.0

    l = max(0.0, l)
    t = max(0.0, t)
    r = min(float(W), r)
    b = min(float(H), b)

    l = int(math.floor(l))
    t = int(math.floor(t))
    r = int(math.ceil(r))
    b = int(math.ceil(b))

    if r <= l:
        r = min(W, l + 1)
    if b <= t:
        b = min(H, t + 1)

    return l, t, r, b

def letterbox(im: Image.Image, dst_size: Tuple[int, int]) -> Image.Image:
    """Мягкий ресайз под фиксированный размер с паддингом (без искажения пропорций)."""
    dst_w, dst_h = dst_size
    src_w, src_h = im.size
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = im.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new("RGB", (dst_w, dst_h), (0, 0, 0))
    off_x = (dst_w - new_w) // 2
    off_y = (dst_h - new_h) // 2
    canvas.paste(resized, (off_x, off_y))
    return canvas

class CarLetterboxPipeline:
    """
    Пайплайн: YOLO -> выбор самого большого bbox -> expand+clip -> crop -> letterbox -> (224x224)
    """
    def __init__(
        self,
        yolo,
        conf_th: float = 0.25,
        min_area_ratio: float = 0.0,
        max_area_ratio: float = 0.0,
        expand: float = 1.2,
        min_side: int = 0,
        out_size: Tuple[int, int] = (224, 224),
        on_fail: Literal["letterbox_full", "raise", "return_none"] = "letterbox_full",
        imgsz: int = 640
    ):
        self.yolo = yolo
        self.conf_th = conf_th
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.expand = expand
        self.min_side = min_side
        self.out_size = out_size
        self.on_fail = on_fail
        self.imgsz = imgsz

    def _load_image(self, image: Union[str, Image.Image, np.ndarray]) -> Image.Image:
        if isinstance(image, Image.Image):
            im = image.convert("RGB")
        elif isinstance(image, str):
            im = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            # если пришёл BGR (OpenCV), конвертируем
            if image.ndim == 3 and image.shape[2] == 3:
                im = Image.fromarray(image[..., ::-1].copy())  # предполагаем BGR -> RGB
            else:
                im = Image.fromarray(image)
            im = im.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        return im

    def _crop_with_expand(self, im: Image.Image, box_xyxy: Tuple[float, float, float, float]) -> Image.Image:
        W, H = im.size
        x1, y1, x2, y2 = box_xyxy
        l, t, r, b = expand_and_clip_bbox(x1, y1, x2, y2, W, H, expand=self.expand, min_side=self.min_side)
        return im.crop((l, t, r, b)), (l, t, r, b)

    def process(
        self,
        image: Union[str, Image.Image, np.ndarray],
        return_info: bool = False
    ) -> Union[Image.Image, Tuple[Image.Image, Dict[str, Any]]]:
        """
        Возвращает PIL.Image 224x224 (по умолчанию) с применённым letterbox.
        Если return_info=True, дополнительно вернёт словарь с метаданными.
        """
        im = self._load_image(image)

        # Детекция на одной картинке
        det = infer_one(self.yolo, im, conf_th=self.conf_th, min_area_ratio=self.min_area_ratio,
                        max_area_ratio=self.max_area_ratio, imgsz=self.imgsz)
        has_car = det.get("has_car", False)
        boxes = det.get("boxes", [])

        info: Dict[str, Any] = {
            "has_car": has_car,
            "raw_box": None,
            "expanded_box": None,
            "score": None,
        }

        if has_car and boxes:
            x1, y1, x2, y2, score = boxes[0]
            info["raw_box"] = (x1, y1, x2, y2)
            info["score"] = float(score)

            crop_im, expanded = self._crop_with_expand(im, (x1, y1, x2, y2))
            info["expanded_box"] = expanded

            out_im = letterbox(crop_im, self.out_size)
        else:
            # Обработка «не нашли машину»
            if self.on_fail == "letterbox_full":
                out_im = letterbox(im, self.out_size)
            elif self.on_fail == "raise":
                raise RuntimeError("Car not detected on the image.")
            elif self.on_fail == "return_none":
                return None  # type: ignore
            else:
                # на всякий случай — поведение по умолчанию
                out_im = letterbox(im, self.out_size)

        if return_info:
            return out_im, info
        return out_im

    # удобный вызов
    __call__ = process

if __name__ == '__main__':
    yolo = YOLO("checkpoints/yolov8s.pt")
    pipe = CarLetterboxPipeline(yolo, conf_th=0.3, min_area_ratio=0.01, expand=1.1, out_size=(224, 224))

    input_root = Path('carsharing_examples/input')

    for i, p in enumerate(input_root.rglob('*')):
        out_img, info = pipe(f"{p}", return_info=True)
        out_img.save(f"carsharing_examples/out/{i}_224.jpeg")