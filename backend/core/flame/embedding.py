"""MediaPipe (478 nokta) ↔ FLAME eşlemesi. Sahibi: A.

assets/flame/mp_embedding.npz (scripts/build_embedding.py çıktısı):
  "mp_idx"  (K,)    kullanılan MediaPipe nokta indeksleri
  "faces"   (K,)    her noktanın düştüğü FLAME üçgeni
  "bary"    (K, 3)  üçgen içindeki barisentrik koordinat
Hazır eşlemeler ticari olmayan lisanslı olabilir → kendimiz çıkarıyoruz.
"""
from __future__ import annotations


def load(path):
    raise NotImplementedError("TODO(A)")


def landmarks_3d(verts, emb):
    """FLAME köşelerinden (K, 3) 3D landmark: verts[faces[emb.faces]] · bary."""
    raise NotImplementedError("TODO(A)")
