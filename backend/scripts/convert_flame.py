"""FLAME .pkl → assets/flame/flame2023_open.npz (chumpy'siz). Sahibi: A.

Kullanım (backend/ içinden):
    py -3.11 -m scripts.convert_flame ..\\assets\\flame\\flame2023_Open.pkl

Neden: .pkl, eski "chumpy" kütüphanesinin nesnelerini içerir; chumpy yeni NumPy/Python ile
çalışmaz. Burada chumpy nesneleri sahte bir sınıfa yönlendirilip içlerindeki diziler alınır
ve yalnız düz NumPy dizileri .npz olarak kaydedilir. .npz pickle'sız yüklenir (güvenli, hızlı).

Yalnız resmi FLAME sitesinden indirilen dosyayla kullanın (pickle güvenilmeyen dosyada tehlikeli).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse

KEYS = ["v_template", "shapedirs", "posedirs", "J_regressor", "kintree_table", "weights", "f"]
OUT = Path(__file__).resolve().parents[2] / "assets" / "flame" / "flame2023_open.npz"


class _Chumpy:
    """chumpy.Ch yerine geçer; pickle state'ini saklar."""

    def __setstate__(self, state):
        self.state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Chumpy
        if module.startswith("scipy.sparse"):       # eski modül yolları (scipy.sparse.csc vb.)
            return getattr(scipy.sparse, name)
        if module.startswith("numpy.core"):         # NumPy 2'de numpy._core oldu
            module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)


def to_array(v):
    if isinstance(v, _Chumpy):
        st = v.state
        if isinstance(st, dict) and "x" in st:
            return np.asarray(st["x"])
        raise TypeError(f"Beklenmeyen chumpy nesnesi: {type(st)} {list(st)[:10] if isinstance(st, dict) else ''}")
    if scipy.sparse.issparse(v):
        return v.toarray()
    return np.asarray(v)


def main(pkl_path: str):
    with open(pkl_path, "rb") as fh:
        data = _Unpickler(fh, encoding="latin1").load()

    print("pkl anahtarları:", sorted(data))
    out = {}
    for k in KEYS:
        if k not in data:
            raise KeyError(f"'{k}' pkl içinde yok")
        out[k] = to_array(data[k])

    out["f"] = out["f"].astype(np.int64)
    for k in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights"):
        out[k] = out[k].astype(np.float32)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)

    for k, v in out.items():
        print(f"  {k:<14} {str(v.shape):<18} {v.dtype}")
    v = out["v_template"]
    size = v.max(0) - v.min(0)
    print(f"köşe: {len(v)}  üçgen: {len(out['f'])}  boyut (x,y,z) metre: {np.round(size, 3)}")
    print(f"shapedirs son boyutu (shape + expr): {out['shapedirs'].shape[-1]}")
    print("kaydedildi:", OUT)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Kullanım: py -3.11 -m scripts.convert_flame <flame2023_Open.pkl>")
    main(sys.argv[1])
