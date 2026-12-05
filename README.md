# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026). Üç telefon fotoğrafından dokulu, kişiye özgü 3D kafa; burun düzenleme araçları; öncesi/sonrası karşılaştırma.

- Plan: [ROADMAP.md](ROADMAP.md) · Araştırma: [RESEARCH.md](RESEARCH.md) · Kurulum: [TEKNOLOJI_W11.md](TEKNOLOJI_W11.md)
- **Ortak sözleşme (birim, eksen, API, JSON): [docs/CONTRACT.md](docs/CONTRACT.md)**. Kod yazmadan önce oku.

## Hızlı başlangıç
```bat
:: Arka uç (repo kökünden)
cd backend
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

:: Arayüz (ikinci terminal)
cd frontend
npm install
npm run dev
```
Tarayıcı: `http://localhost:5173`. FLAME dosyası yokken arka uç **placeholder** modunda çalışır (küre döner), böylece arayüz ilk saatten itibaren uçtan uca denenebilir.

## Yapı
```
backend/
  app/main.py          FastAPI uçları
  app/pipeline.py      adımları sırayla çağırır, süre ölçer, yedek zinciri
  app/config.py        yollar ve ayarlar
  app/cache.py         adım çıktılarını outputs/<job_id>/ altına yazar/okur
  core/photo_check.py  1  kalite + poz kontrolü
  core/landmarks.py    1  MediaPipe, iris, yaw
  core/flame/          2  FLAME ileri geçişi (chumpy'siz) + MediaPipe↔FLAME eşlemesi
  core/fit.py          2  üç fotoğrafa oturtma
  core/nose_contour.py 3a burun konturu (ana yol)
  core/nose_vggt.py    3b VGGT (isteğe bağlı)
  core/texture.py      4  UV doku (Open3D görünürlük)
  core/regions.py         burun bölge maskeleri ve ağırlıkları
  core/export.py       5  GLB + regions.json
  scripts/             convert_flame.py, build_embedding.py, time_run.py
frontend/src/
  upload/ viewer/ tools/ compare/ export/
assets/   (git'e girmez) FLAME .npz, MediaPipe .task, VGGT ağırlıkları
data/     (git'e girmez) geliştirme seti: data/<kişi>/front.jpg ...
outputs/  (git'e girmez) üretilen modeller ve ara dosyalar
```

## Donanım
Sunucu: NVIDIA RTX 4050, 6 GB VRAM, Windows 11. Sunum için doldurulacak: Kişi 1 süresi.

## Kullanılan modeller ve lisanslar
| Bileşen | Kullanım | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker | yüz noktaları, iris, baş açısı | Apache 2.0 | ✅ |
| FLAME 2023 Open | kafa şablonu | CC-BY-4.0 | ✅ |
| FLAME Mediapipe Landmark Embedding | MediaPipe ↔ FLAME eşlemesi (105 nokta) | FLAME model lisansı (ticari olmayan) | ❌ |
| FLAME Vertex Masks | burun bölgesi için referans; `regions.py` geometrik seçime geçince kaldırılır | FLAME model lisansı (ticari olmayan) | ❌ |
| MediaPipe Image Segmenter | profil fotoğrafında siluet | Apache 2.0 | ✅ |
| VGGT kodu + VGGT-1B-Commercial | burun için nokta bulutu (koşullu: yalnız ticari checkpoint onaylanır ve 4050 testini geçerse) | VGGT lisansı (askerî hariç ticari) | ✅ · ticari olmayan `VGGT-1B` kullanılmaz |
| PyTorch, Open3D, trimesh, xatlas, FastAPI, Three.js | | BSD / MIT | ✅ |

Ticari kullanıma kapalı bir şey eklenirse bu tabloya ❌ ile yazılır (yarışma kuralı 10.3). FLAME'in açık lisansı **yalnız FLAME 2023 Open modelini** kapsar; sitedeki diğer dosyalar ticari değildir.

## Atıf
FLAME lisansı atıf istiyor (README ve sunumda):
> T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 36(6), 2017.

## Veri
Yüz fotoğrafları kişisel veridir: repoya girmez (`.gitignore`), internete yüklenmez, etkinlik sonunda `data/` ve `outputs/` silinir.
