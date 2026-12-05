"""MediaPipe ↔ FLAME eşlemesini üret → assets/flame/mp_embedding.npz. Sahibi: A.

Öneri: MediaPipe'ın kanonik yüz mesh'i (478 nokta, metrik) ile FLAME şablonunu
birkaç belirgin noktadan (göz köşeleri, burun ucu, ağız köşeleri, çene) benzerlik
dönüşümüyle hizala; her MediaPipe noktası için en yakın FLAME üçgeni + barisentrik.
Burun noktalarını (ör. 1, 2, 4, 5, 6, 48, 278, 98, 327, 168, 197, 195) özellikle kontrol et.
"""
if __name__ == "__main__":
    raise SystemExit("TODO(A)")
