# Çalışma Adımları ve Teknoloji Tablosu (Windows 11)

> Hedef makine: Windows 11, Python 3.11, (varsa) NVIDIA GPU. Her şey **yerelde** çalışır; yüz fotoğrafları internete çıkmaz.
> Lisans ve sürüm bilgilerini kurulumda bir kez daha kontrol edin.

---

## 1. Çalışma adımları (pipeline)

Her katman bir öncekinin çıktısını iyileştirir. Bir katman çökerse bir önceki katmanın çıktısıyla devam edilir. Böylece Kişi 1 her durumda model alır.

| # | Adım | Girdi → Çıktı | Nasıl | Hedef süre (GPU / CPU) |
|---|---|---|---|---|
| 0 | **Güvenli mod** | — | 1. ve 2. adım + yalnız ön fotoğraftan doku. Her zaman çalışan kaba sürüm. | < 20 sn / < 1 dk |
| 1 | **Fotoğraf kontrolü** | 3 fotoğraf → 478 nokta, baş açısı, kalite | MediaPipe Face Landmarker; yaw ile 0°/±45° kontrolü; Laplacian varyansı ile bulanıklık; iris çapından (~11,7 mm) ölçek | < 1 sn |
| 2 | **Temel kafa** | noktalar → kişiye özgü FLAME mesh + 3 kamera | PyTorch ile optimizasyon: ortak shape, nötre yakın expression, fotoğraf başına kamera. Kayıp: landmark izdüşüm + regularizasyon. MediaPipe ↔ FLAME eşlemesini **kendimiz** çıkarırız (lisans temiz). | 5–15 sn / 30–90 sn |
| 3a | **Burun: kontur (ana yol)** | mesh + çapraz/profil fotoğraflar → kişiye özgü burun | Burun bölgesine vertex offset; fotoğraftaki burun silueti/kontur çizgisine uydurma; Laplacian düzgünlük + kenarda yumuşak geçiş. Profil fotoğrafı varsa doğrudan hedef. | 2–5 sn / 10–20 sn |
| 3b | **Burun: VGGT (koşullu)** | 3 fotoğraf → nokta bulutu | Yalnız VGGT-1B-Commercial onaylanırsa. Nokta bulutu benzerlik dönüşümüyle hizalanır; yalnız burun bölgesi noktalara çekilir. **Sadece GPU'da.** 4050'de bir kez test: bellek, < 10 sn, burun net; biri olmazsa `USE_VGGT=0`. | 2–10 sn / — |
| 4 | **Doku** | mesh + 3 fotoğraf → UV doku (PNG) | Her fotoğraf UV'ye izdüşer. Ağırlık = cos(normal, bakış) × görünürlük (Open3D raycasting). Renk eşitleme, kenar harmanlama, boşlukları `cv2.inpaint` ile doldurma. | 2–5 sn |
| 5 | **Dışa aktarma** | mesh + doku → GLB | trimesh ile GLB; model kanonik pozda (baş dik, karşıya bakıyor) | < 1 sn |
| 6 | **Görüntüleyici + araçlar** | GLB → tarayıcı | Three.js; burun araçları JavaScript'te anlık: `yön × mm × ağırlık(smoothstep)`; kalkıklık için dönme; genişlikler orta çizgiye göre simetrik | anlık |
| 7 | **Karşılaştırma** | orijinal + düzenlenmiş mesh | 6 sabit kamera; yan yana ve `renderer.setScissor` ile perde; fark haritası = yer değiştirme büyüklüğü → renk | anlık |

**Toplam hedef:** GPU'da < 1 dk (+20 bonus), CPU'da < 3 dk (+10 bonus).

---

## 2. Teknoloji tablosu (Windows 11)

### 2.1. Sistem araçları
| Araç | Ne için | Windows 11 kurulumu | Lisans | Not |
|---|---|---|---|---|
| Git | Sürüm kontrolü | `winget install --id Git.Git -e` | GPL-2.0 | `git config --global core.longpaths true` |
| Python 3.11 | Backend | `winget install --id Python.Python.3.11 -e` | PSF | MediaPipe, Open3D ve PyTorch için en güvenli sürüm. 3.13 kullanmayın. |
| Node.js LTS | Frontend (Vite) | `winget install --id OpenJS.NodeJS.LTS -e` | MIT | |
| NVIDIA sürücüsü | GPU | NVIDIA App / GeForce Experience | — | `nvidia-smi` ile kontrol. **CUDA Toolkit kurmaya gerek yok**, PyTorch kendi CUDA'sını getirir. |
| VS Code | Editör | `winget install --id Microsoft.VisualStudioCode -e` | MIT | |

### 2.2. Backend (Python)
| Paket | Ne için | Windows'ta durum | Lisans |
|---|---|---|---|
| `torch` (CUDA) | Fitting, VGGT | ✅ Hazır wheel. GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu128` · CPU: `pip install torch` | BSD-3 |
| `mediapipe` | Yüz noktaları, iris, baş açısı | ✅ `pip install mediapipe` | Apache 2.0 |
| `opencv-python` | Bulanıklık, inpaint, görüntü işleme | ✅ | Apache 2.0 |
| `open3d` | Görünürlük (raycasting), mesh araçları | ✅ `pip install open3d` | MIT |
| `trimesh` | GLB / OBJ dışa aktarma | ✅ | MIT |
| `xatlas` | UV açma (FLAME UV'si kullanılamazsa) | ✅ | MIT |
| `numpy`, `scipy` | Hesaplama, seyrek Laplacian | ✅ | BSD |
| `fastapi`, `uvicorn`, `python-multipart` | API, fotoğraf yükleme | ✅ | MIT / BSD |
| VGGT (`git+https://github.com/facebookresearch/vggt`) | Nokta bulutu (opsiyonel) | ⚠️ Saf PyTorch, çalışması beklenir; **ilk saatte test edin**. ≥ 8 GB VRAM önerilir. HF girişi: `huggingface-cli login` | Kod: ticari açık (askerî hariç) · Ağırlık: **VGGT-1B-Commercial** kullanın |
| FLAME 2023 Open | Kafa şablonu | ✅ Kayıtla indirilir (`.pkl`). | CC-BY-4.0 |

### 2.3. Frontend
| Paket | Ne için | Kurulum | Lisans |
|---|---|---|---|
| Vite | Geliştirme sunucusu | `npm create vite@latest frontend -- --template vanilla` | MIT |
| three | 3D görüntüleme, OrbitControls, GLTFLoader, scissor | `npm install three` | MIT |
| jsPDF (ops.) | Pafta PDF | `npm install jspdf` | MIT |

### 2.4. Windows'ta bilerek kullanmadıklarımız
| Araç | Neden |
|---|---|
| **PyTorch3D** | Windows için hazır wheel yok, kaynaktan derleme saatler sürebilir. Yerine Open3D + kendi izdüşüm kodumuz. |
| **nvdiffrast** | Lisansı ticari olmayan kullanımla sınırlı; Windows'ta derleme gerekir. |
| **chumpy** | FLAME `.pkl` dosyalarının eski bağımlılığı; yeni NumPy ve Python 3.11 ile bozuk. `.pkl` dosyasını chumpy olmadan açan küçük bir yükleyici yazılır (chumpy nesnelerini NumPy dizisine çeviren özel `Unpickler`) ve model bir kez `.npz`'ye dönüştürülür. |
| **smplx / FLAME_PyTorch** | Lisansları ticari olmayabilir. FLAME ileri geçişi (blendshape + LBS) ~100 satır; kendimiz yazarız. |
| DECA / MICA / EMOCA / Pixel3DMM | Ticari değil; burnu ortalamaya çeker. |
| Genel image-to-3D (TRELLIS, Hunyuan3D vb.) | Detay uydurur, sabit topoloji vermez. |

---

## 3. Windows 11 kurulum adımları

```bat
:: 1) Proje klasörü
cd %USERPROFILE%\3D_Nose_Simulation

:: 2) Python sanal ortamı
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip

:: 3) PyTorch (GPU varsa cu128, yoksa ikinci satır)
pip install torch --index-url https://download.pytorch.org/whl/cu128
:: pip install torch

:: 4) Diğer paketler
pip install mediapipe opencv-python open3d trimesh xatlas numpy scipy fastapi uvicorn python-multipart

:: 5) GPU testi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

:: 6) Frontend
npm create vite@latest frontend -- --template vanilla
cd frontend
npm install three
npm run dev
```

**Ağda paylaşım (sunucu tek laptopta, diğerleri bağlanır):**
```bat
uvicorn app:app --host 0.0.0.0 --port 8000
```
Windows Güvenlik Duvarı izin sorarsa yalnızca **Özel ağ**'a izin verin. Herkes aynı Wi-Fi'da olmalı.

**B planı:** Bir paket Windows'ta kurulmazsa WSL2 (Ubuntu) kullanılabilir: `wsl --install`. GPU WSL2 içinde de çalışır, ama kurulumu 30–60 dk sürebilir; yalnız gerekirse.

---

## 4. İlk saatte yapılacak testler
- [ ] `nvidia-smi` → GPU modeli ve VRAM
- [ ] `torch.cuda.is_available()` → `True`
- [ ] MediaPipe örnek fotoğrafta 478 nokta + iris
- [ ] FLAME `.pkl` chumpy olmadan açılıp `.npz`'ye dönüştürüldü
- [ ] Open3D raycasting ile görünürlük maskesi çıkıyor
- [ ] (GPU varsa) VGGT geliştirme setindeki bir kişiyle nokta bulutu üretiyor → burun net mi?
- [ ] Three.js'de örnek GLB dönüyor
