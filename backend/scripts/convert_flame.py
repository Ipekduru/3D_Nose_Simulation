"""FLAME .pkl → assets/flame/flame2023_open.npz (chumpy'siz). Sahibi: A.

Kullanım (backend/ içinden):
    python -m scripts.convert_flame <FLAME2023_Open.pkl>

İpucu: pickle.Unpickler alt sınıfında find_class, "chumpy" modülleri için sahte bir sınıf
döndürür; bu sınıfın __setstate__'i state'i saklar, dizi state["x"] içindedir.
scipy.sparse (J_regressor) → .toarray(). Dosyayı encoding="latin1" ile aç.
Yalnız resmi FLAME sitesinden indirilen dosyayla kullan (pickle güvenilmeyen dosyada tehlikeli).
Saklanacak anahtarlar: v_template, shapedirs, posedirs, J_regressor, kintree_table, weights, f.
Sonunda her anahtarın şeklini yazdır (shapedirs'in son boyutu: shape + expr sayısı).
"""
import sys

if __name__ == "__main__":
    raise SystemExit("TODO(A): " + (sys.argv[1] if len(sys.argv) > 1 else "pkl yolu ver"))
