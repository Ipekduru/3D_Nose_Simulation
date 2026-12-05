"""Adım 3b (isteğe bağlı, yalnız GPU): VGGT nokta bulutu ile burun ince ayarı. Sahibi: A.

3 fotoğraf → VGGT → nokta bulutu → benzerlik dönüşümüyle FLAME'e hizala →
yalnız burun bölgesini noktalara çek (non-rigid ICP). Video VGGT'ye verilmez.
Koşullu (RESEARCH §4 karar 1): yalnız VGGT-1B-Commercial ile; 4050'de (6 GB) bellek yetmezse,
> 10 sn sürerse ya da burun net değilse kapalı kalır (USE_VGGT=0, varsayılan).
Bellek: Windows VRAM dolunca sessizce RAM'e taşar ve çok yavaşlar; gerçek sınır ~4,9 GB.
Ağırlıkları önce CPU'ya yükle, bf16'ya çevir, sonra GPU'ya taşı.

Dönüş: {"verts": (5023, 3) m}
"""
from __future__ import annotations


def load_model(name: str, device: str):
    raise NotImplementedError("TODO(A): VGGT.from_pretrained(name).to(device).eval()")


def refine(verts, fitted: dict, inputs: dict, model) -> dict:
    raise NotImplementedError("TODO(A): VGGT ile burun")
