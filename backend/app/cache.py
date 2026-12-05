"""Adım çıktılarını outputs/<job_id>/<adım>.npz olarak yazar/okur (CONTRACT §9).

Her adım dict[str, np.ndarray] döndürür. Böylece doku üzerinde çalışan kişi
fit adımını yeniden çalıştırmadan kayıtlı fit.npz'den başlar.
"""
from pathlib import Path

import numpy as np


def save(job_dir: Path, step: str, data: dict) -> None:
    np.savez(job_dir / f"{step}.npz", **{k: np.asarray(v) for k, v in data.items()})


def load(job_dir: Path, step: str) -> dict | None:
    path = job_dir / f"{step}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
