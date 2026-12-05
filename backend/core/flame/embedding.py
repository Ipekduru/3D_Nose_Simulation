"""MediaPipe (478 nokta) ↔ FLAME eşlemesi. Sahibi: A.

Kaynak: FLAME sitesindeki "FLAME Mediapipe Landmark Embedding"
(assets/flame/mediapipe_landmark_embedding.npz, 105 nokta). Lisansı FLAME 2023 Open'dan
ayrı ve büyük ihtimalle ticari değil → README'de ❌ ile işaretli olmalı.
Dosyadaki adlar → bizim adlar:
  landmark_indices → mp_idx  (K,)    MediaPipe nokta indeksleri
  lmk_face_idx     → faces   (K,)    her noktanın düştüğü FLAME üçgeni
  lmk_b_coords     → bary    (K, 3)  üçgen içindeki barisentrik koordinat
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

OFFICIAL_NAME = "mediapipe_landmark_embedding.npz"


@dataclass
class Embedding:
    mp_idx: np.ndarray    # (K,)
    faces: np.ndarray     # (K,)
    bary: np.ndarray      # (K, 3)
    vert_idx: np.ndarray  # (K, 3) üçgen köşeleri (FLAME faces ile çözülmüş)


def load(path, flame_faces: np.ndarray) -> Embedding:
    path = Path(path)
    if not path.exists():                       # config mp_embedding.npz bekliyor; resmi dosyaya düş
        path = path.with_name(OFFICIAL_NAME)
    d = np.load(path)
    if "landmark_indices" in d.files:
        mp_idx, faces, bary = d["landmark_indices"], d["lmk_face_idx"], d["lmk_b_coords"]
    else:
        mp_idx, faces, bary = d["mp_idx"], d["faces"], d["bary"]
    faces = faces.astype(np.int64)
    return Embedding(mp_idx.astype(np.int64), faces, bary.astype(np.float32), flame_faces[faces])


def landmarks_3d(verts, emb: Embedding):
    """FLAME köşelerinden (K, 3) 3D landmark: verts[faces[emb.faces]] · bary.

    verts numpy ya da torch (V, 3) olabilir.
    """
    if isinstance(verts, torch.Tensor):
        vi = torch.as_tensor(emb.vert_idx, device=verts.device)
        b = torch.as_tensor(emb.bary, device=verts.device)
        return (verts[vi] * b[..., None]).sum(1)
    return (verts[emb.vert_idx] * emb.bary[..., None]).sum(1)
