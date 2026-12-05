"""Adım 3a (ana yol): burnu kişiye özgü yapma. Sahibi: A.

Burun bölgesine (regions.nose_all) köşe offset'i; çapraz/profil fotoğraflardaki burun
silueti/kontur çizgisine uydurma; Laplacian düzgünlük + kenarda yumuşak geçiş.
Profil fotoğrafı (right90/left90) varsa doğrudan hedef olarak kullan. Video varsa ±90°'ye yakın
kareleri (MediaPipe yaw ile seç) ek görünüm olarak kullan → F13 video bonusu (+5).

Dönüş: {"verts": (5023, 3) m}
"""
from __future__ import annotations


def refine(verts, fitted: dict, lms: dict, inputs: dict) -> dict:
    raise NotImplementedError("TODO(A): burun kontur uydurma")
