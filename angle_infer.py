"""
angle_infer_pipeline.py

Минимальный пайплайн-инференс для угло-чувствительного энкодера.

Использование:
    pipe = AngleInferencePipeline(ckpt_path="checkpoints/resnet50_angle_nce_best.pth", device=None, img_size=224)
    angle_deg, embedding, path_used = pipe.predict("/path/to/image.jpg", save_csv=None)
"""

import os
import math
from typing import Tuple, Optional, Union
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
import pandas as pd


# ------------------ Модель ------------------
class AngleEncoder(nn.Module):
    """
    ResNet50 backbone (fc -> Identity) =>
      - embedding_head: 2048 -> EMBED_DIM, L2-норм.
      - angle_head:     2048 -> 2 (cos, sin)
    """
    def __init__(self, embed_dim=128, pretrained=False):
        super().__init__()
        backbone = torchvision.models.resnet50(
            weights=(torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        )
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim),
        )
        self.angle_head = nn.Linear(2048, 2)

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)            # (B, 2048)
        z = self.embedding_head(feats)      # (B, D)
        z = F.normalize(z, dim=-1)
        cos_sin = self.angle_head(feats)    # (B, 2), не нормирован
        return z, cos_sin


# ------------------ Утилиты ------------------
def cos_sin_to_deg(cs: torch.Tensor) -> torch.Tensor:
    """
    Нормируем (cos, sin) и переводим в градусы [0..360).
    cs: (B, 2)
    """
    cs = F.normalize(cs, dim=-1)
    theta = torch.rad2deg(torch.atan2(cs[:, 1], cs[:, 0])) % 360.0
    return theta


def build_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _ensure_pil(img_or_path: Union[str, Image.Image]) -> Tuple[Image.Image, Optional[str]]:
    if isinstance(img_or_path, Image.Image):
        return img_or_path.convert("RGB"), None
    elif isinstance(img_or_path, str):
        img = Image.open(img_or_path).convert("RGB")
        return img, img_or_path
    else:
        raise TypeError("img_or_path должен быть путем (str) или PIL.Image.Image")


# ------------------ Загрузка модели ------------------
def _load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[AngleEncoder, dict, int]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("cfg", {})

    embed_dim = 128
    if isinstance(cfg, dict):
        embed_dim = int(cfg.get("EMBED_DIM", embed_dim))

    model = AngleEncoder(embed_dim=embed_dim, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg, embed_dim


# ------------------ Пайплайн ------------------
class AngleInferencePipeline:
    """
    Класс-пайплайн:
      - Инициализация: загрузка чекпоинта, сборка трансформа
      - predict(img): возвращает (angle_deg: float, embedding: np.ndarray[D], path_used: Optional[str])
      - save_csv опционален (save_csv="preds.csv")
    """
    def __init__(self, ckpt_path: str, device: Optional[Union[str, torch.device]] = None, img_size: int = 224):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        self.device = device
        self.img_size = int(img_size)
        self.model, self.cfg, self.embed_dim = _load_model_from_ckpt(ckpt_path, self.device)
        self.tf = build_transform(self.img_size)

    @torch.inference_mode()
    def predict(self,
                img_or_path: Union[str, Image.Image],
                save_csv: Optional[str] = None) -> Tuple[float, np.ndarray, Optional[str]]:
        """
        img_or_path: путь к изображению или PIL.Image.Image
        save_csv:    путь к CSV (если None — не сохранять)
        Возвращает:
          angle_deg: float
          embedding: np.ndarray формы (D,), L2-нормирован
          path_used: исходный путь или None, если подавали PIL
        """
        pil_img, path_used = _ensure_pil(img_or_path)
        x = self.tf(pil_img).unsqueeze(0).to(self.device, non_blocking=True)  # (1,3,H,W)

        with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
            z, cs = self.model(x)             # z: (1,D), cs: (1,2)
            theta = cos_sin_to_deg(cs)        # (1,)

        angle = float(theta.item())
        emb = z.squeeze(0).detach().cpu().numpy().astype(np.float32)  # (D,)

        # опциональное сохранение в CSV
        if save_csv is not None:
            os.makedirs(os.path.dirname(save_csv) or ".", exist_ok=True)
            df = pd.DataFrame({
                "path": [path_used if path_used is not None else ""],
                "angle_pred_deg": [angle],
                "embedding": [",".join(f"{v:.6f}" for v in emb)]
            })
            # если файл уже есть — допишем; иначе создадим
            header = not os.path.exists(save_csv)
            df.to_csv(save_csv, mode="a", header=header, index=False)

        return angle, emb, path_used

if __name__ == "__main__":
    angle_pipeline = AngleInferencePipeline(
        ckpt_path="checkpoints/resnet50_angle_nce_best.pth",  # путь к .pth чекпоинту
        device="cpu",                                        # или "cpu"
        img_size=224                                          # тот же, что был при обучении
    )

    input_root = Path('carsharing_examples/out')

    for i, p in enumerate(input_root.rglob('*')):
        angle, embedding, path_used = angle_pipeline.predict(f"{p}")
        print(f"Угол: {angle:.1f}° для фотки {i}")