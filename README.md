# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026). Telefon fotoğraflarından dokulu, kişiye özgü 3D kafa; burun düzenleme araçları; öncesi/sonrası karşılaştırma.

- **Girdi:** 3 zorunlu fotoğraf (ön, sağ 45°, sol 45°) + isteğe bağlı sağ/sol profil (±90°), üstten ve alttan. Fotoğraflar toplu seçilebilir; açılar otomatik tahmin edilip yerleştirilir, yanlış yerleşen sürükleyerek düzeltilir.
- **Çıktı:** dokulu GLB model, 12 burun aracı (6 temel + 6 ek), öncesi/sonrası yan yana, perde ve fotoğrafla karşılaştırma, fark haritası, pafta (PNG), değişiklik JSON'u.
- **Süre:** yüklemeden düzenlenebilir modele 7 fotoğrafla yaklaşık **23–33 sn** (Apple M2, yalnız CPU).

- Plan: [ROADMAP.md](ROADMAP.md) · Araştırma: [RESEARCH.md](RESEARCH.md) · Kurulum: [TEKNOLOJI_W11.md](TEKNOLOJI_W11.md)
- **Ortak sözleşme (birim, eksen, API, JSON): [docs/CONTRACT.md](docs/CONTRACT.md)**. Kod yazmadan önce oku.

## Hızlı başlangıç

### macOS (test ve demo makinesi)
```bash
# Arka uç (repo kökünden)
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch            # CPU sürümü; CUDA yok, pipeline otomatik olarak CPU'da çalışır
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Arayüz (ikinci terminal)
cd frontend
npm install
npm run dev
```

### Windows (NVIDIA GPU)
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
  core/view_guess.py      toplu yüklemede fotoğrafın açısını tahmin eder (/api/classify)
  core/photo_check.py  1  kalite + poz kontrolü (yüz, bulanıklık, açı)
  core/landmarks.py    1  MediaPipe, iris, baş açısı
  core/focal.py        1  odak uzaklığı (EXIF yoksa tahmin)
  core/flame/          2  FLAME ileri geçişi (chumpy'siz) + MediaPipe↔FLAME eşlemesi
  core/fit.py          2  ön ve çapraz fotoğraflara şekil + kamera oturtma
  core/face_contour.py 2  yüz çevresi (çene, yanak) konturuna ince ayar
  core/profile.py      3  ±90° profil fotoğrafları: siluet + profil kamerası
  core/extra_cams.py   3  üstten / alttan fotoğrafların kamerası (PnP)
  core/nose_contour.py 3a burun: bütün görünümlerle ortak oturtma (ana yol)
  core/nose_lmk.json      burun alt bölgesi ve sırt için ek MediaPipe↔FLAME noktaları
  core/nose_vggt.py    3b VGGT (isteğe bağlı)
  core/texture.py      4  UV doku (Open3D görünürlük)
  core/regions.py         burun bölge maskeleri ve ağırlıkları
  core/export.py       5  GLB + regions.json
  core/photo_cams.py   5  "Fotoğrafla" karşılaştırması için oturtulmuş kameralar
  scripts/             convert_flame.py, build_embedding.py, build_nose_lmk.py, build_nostril.py, time_run.py
frontend/src/
  upload/ viewer/ tools/ compare/ export/
assets/   (git'e girmez) FLAME .npz, MediaPipe .task, VGGT ağırlıkları
data/     (git'e girmez) geliştirme seti: data/<kişi>/front.jpg ...
outputs/  (git'e girmez) üretilen modeller ve ara dosyalar
```

## Mimari (kısaca)
1. **Fotoğraf kontrolü:** MediaPipe Face Landmarker yüzü ve 478 noktayı bulur; poz ve bulanıklık kontrol edilir, sorun varsa teknik olmayan bir uyarı gösterilir.
2. **Kafa şekli:** FLAME 2023 Open şablonu (sabit topoloji), ön ve çapraz fotoğraflardaki yüz noktalarına ve yüz çevresine oturtulur; kameralar birlikte bulunur.
3. **Kişiye özgü burun:** Burun bölgesi bütün fotoğraflarla tek bir amaç fonksiyonunda ayarlanır. Ön fotoğrafın payı %50, diğerleri eşit paylaşır. Ön ve alttan fotoğrafta burun ucu, delik, kanat ve sırt noktaları; çapraz, üstten ve alttan fotoğraflarda görünen burun konturu; profillerde siluet ve burun sırtı çizgisi kullanılır. Her fotoğrafın kamerasına küçük bir kayma payı verilir.
4. **Doku:** Fotoğraflar UV haritasına izdüşürülür ve görünürlüğe göre harmanlanır; doku tamamen kişinin kendi fotoğraflarından gelir.
5. **Araçlar ve karşılaştırma (tarayıcı, Three.js):** Her araç burnun tanımlı bir bölgesini yumuşak geçişle mm ya da derece cinsinden değiştirir. Öncesi ve sonrası aynı kamerayla çizilir. "Fotoğrafla" modu modeli fotoğrafın kendi kamerasından, fotoğrafın üstüne çizer.

## Donanım
Test ve demo: **Apple MacBook (M2, 16 GB, macOS 26)**, GPU kullanılmıyor (PyTorch CPU). Kişi başı süre yüklemeden düzenlenebilir modele **yaklaşık 23–33 sn** (7 fotoğraf); en uzun adımlar odak tahmini (~12 sn) ve doku (~6 sn).
Geliştirmede ayrıca: NVIDIA RTX 4050 (6 GB VRAM), Windows 11.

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
