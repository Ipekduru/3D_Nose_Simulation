"""Yollar ve ayarlar. Ortam değişkeniyle değiştirilebilir (örn. USE_VGGT=0)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

FLAME_NPZ = ASSETS / "flame" / "flame2023_open.npz"
FLAME_UV = ASSETS / "flame" / "uv.npz"
MP_EMBEDDING = ASSETS / "flame" / "mp_embedding.npz"
MP_TASK = ASSETS / "mediapipe" / "face_landmarker.task"
VGGT_MODEL = os.getenv("VGGT_MODEL", "facebook/VGGT-1B-Commercial")

USE_VGGT = os.getenv("USE_VGGT", "0") == "1"  # varsayılan kapalı; yalnız ticari checkpoint + 4050 testi geçerse 1
DEVICE = os.getenv("DEVICE", "cuda")  # torch yoksa / GPU yoksa pipeline "cpu"ya düşer

REQUIRED_PHOTOS = ("front", "right45", "left45")
OPTIONAL_INPUTS = ("right90", "left90", "top", "bottom", "video")   # top/bottom: üstten/alttan (yalnız doku)

IRIS_DIAMETER_MM = 11.7      # ölçek referansı (CONTRACT §1)
TEXTURE_SIZE = 2048          # hız sorunu olursa 1024
EXPECTED_YAW_DEG = {"front": 0, "right45": -45, "left45": 45, "right90": -90, "left90": 90}
YAW_TOLERANCE_DEG = 15


def flame_ready() -> bool:
    return FLAME_NPZ.exists()
