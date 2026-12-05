# Ön Araştırma: Benzer Çalışmalar ve Teknolojiler

> Amaç: Koda başlamadan önce yaklaşımı seçmek. **Süre sınırı: en fazla 1–1,5 saat.** 24 saatlik bir yarışmada araştırma uzarsa geliştirme süresi kısalır.
> Lisans bilgileri Aralık 2026 itibarıyla kaynaklardan derlendi. Kullanmadan önce her modelin güncel lisansını kontrol edin.

---

## 1. Piyasadaki benzer ürünler

| Ürün | Ne yapıyor | Bizim için anlamı |
|---|---|---|
| **Crisalix** | Web tabanlı. **3 standart 2D fotoğraftan** 3D öncesi/sonrası simülasyonu üretiyor. | Yarışma konusunun ticari karşılığı. Arayüz ve akış için referans. |
| **Rhinoplasty Simulator Pro** | Hekimlere yönelik. Gerçek zamanlı morphing, öncesi/sonrası dışa aktarma, cihaz üzerinde çalışıyor. | Kaydırıcı tabanlı düzenleme fikrine örnek. |
| **Refina** | 5 fotoğraf istiyor (ön, sol, sağ, yukarı eğik, aşağı eğik). Fotoğraflar sunucuya gidiyor. | Daha fazla açı = daha iyi sonuç. Bizim isteğe bağlı profil ve video girdisini destekliyor. |
| **ProNose AI, Nosefix, Cleopatra vb.** | Tek fotoğraf üzerinde **2D** yapay zekâ düzenlemesi. | Raporun "kabul edilmeyen çıktı" dediği şey bu: 2D rötuş yeterli değil. |
| **AEDIT** | iPhone TrueDepth derinlik kamerasıyla yüz verisi topluyor. | Derinlik sensörü olmadan aynı işi yapmamız bekleniyor. |

**Akademik literatür:** Levin ve arkadaşlarının taramasında rinoplasti planlaması için 5 web sitesi ve 6 mobil uygulama incelenmiş. Bir kısmı 3D yüz gösterimi sunuyor. Yazarlar, hastaların bu simülasyonların ameliyatta gerçekten elde edilip edilemeyeceğini değerlendiremediğini belirtiyor. Bu bulgu sunumdaki "sınırlar" kısmında kullanılabilir.

---

## 2. Teknik yaklaşımlar

### 2.1. 3DMM fitting (önerilen ana yol)
Hazır bir parametrik kafa modelini (FLAME) fotoğraflardaki yüz noktalarına ve siluete optimizasyonla oturtmak.
- ✅ Sabit topoloji: burun bölgesi her kişide aynı vertex'ler, bu yüzden araçlar bir kez yazılır.
- ✅ Metrik ölçek (mm doğru), hızlı (GPU'da saniyeler), lisansı ticari kullanıma açık.
- ❌ Shape uzayı burnu ortalamaya çeker. Burun için **ek vertex offset ve siluet uydurma** şart.

### 2.2. Hazır FLAME regresörleri (tek fotoğraftan parametre tahmini)
| Model | Ne yapıyor | Lisans |
|---|---|---|
| **Pixel3DMM** (ICLR 2026) | Ekran uzayında normal/UV tahmini + FLAME fitting; tek görüntü ve video | **CC BY-NC 4.0, ticari değil** |
| DECA / EMOCA / MICA | Tek görüntüden FLAME parametreleri | MPI ticari olmayan lisans (kontrol edin) |

Bu modeller başlangıç tahmini olarak işe yarar. Ama ticari kullanıma kapalılar: Pro Sicht'in kullanım hakkı açısından README'de **"ticari değil"** diye işaretlenmeleri gerekir. Rapor da tek görüntüden şablon tahmininin burnu ortalamaya çektiğini söylüyor.

### 2.3. Az görüntüden geometri (çok görünümlü rekonstrüksiyon)
| Model | Ne yapıyor | Durum / Lisans |
|---|---|---|
| **VGGT** (Meta) | Birkaç görüntüden kamera pozları + derinlik + nokta bulutu, tek ileri geçişte | Kod ticari kullanıma açık (askerî hariç). **Ağırlıklar:** `VGGT-1B` ticari değil (CC-BY-NC-4.0); `VGGT-1B-Commercial` ticari kullanıma açık (form ile erişim). |
| **Skullptor** (Ubisoft La Forge, CVPR 2026) | 3–10 görüntüden normal haritası tahmini + inverse rendering ile yüksek detaylı kafa. 10 kamerada ~30 sn. | Makalede "kod ve model yayımlanacak" yazıyor. **Yayımlanıp yayımlanmadığı doğrulanmalı.** |

Kullanım şekli: Bu yöntemlerden gelen nokta bulutu ya da mesh'e FLAME'i **non-rigid ICP** ile oturtup burun detayını aktarmak. Raporun "Dikkat" notu tek başına bunların da yetmeyeceğini söylüyor. FLAME ile birleştirmek gerekiyor.

### 2.4. Genel image-to-3D modelleri (önerilmez)
Tek görselden 3D obje üreten genel modeller detayı **uyduruyor**. Rapor bunun kişiye özgü burun için yetmeyeceğini açıkça yazıyor. Kapalı ve ücretli olanlar zaten yasak.

---

## 3. Teknoloji yığını (öneri)

| Katman | Seçim | Lisans | Not |
|---|---|---|---|
| Yüz noktaları | MediaPipe Face Landmarker (478 3D nokta) | Apache 2.0 | Poz kontrolü ve fitting için |
| Kafa şablonu | **FLAME 2023 Open** | CC-BY-4.0 (Kasım 2025'ten beri) | Önceki FLAME sürümleri ticari değil. Kayıt gerekli. |
| Fitting | PyTorch (siluet/kontur kaybı kendi kodumuzla) | BSD | Landmark + siluet kaybı, Adam optimizer. PyTorch3D Windows'ta derleme ister; nvdiffrast ticari değil → kullanmıyoruz (bkz. TEKNOLOJI_W11.md) |
| Geometri desteği (ops.) | VGGT-1B-Commercial | Ticari açık | B planı: burun detayı |
| Doku | Kendi kodumuz: UV izdüşümü + görünürlük ağırlıklı harmanlama (Open3D raycasting, OpenCV, NumPy) | — | FLAME hazır albedo'su ticari değil, **kullanmıyoruz** |
| Mesh / dışa aktarma | trimesh → GLB | MIT | |
| Arka uç | FastAPI | MIT | |
| Ön yüz | Vite + Three.js (OrbitControls) | MIT | Burun araçları tarayıcıda, gerçek zamanlı |

---

## 4. Verilmesi gereken kararlar
1. **Geometri:** ✅ **Karar:** Ana yol kontur/siluet uydurma (3a). VGGT yalnız bir kez denenir; ticari checkpoint onaylanmazsa ya da 4050'de (6 GB) bellek, süre (< 10 sn) veya burun netliği testinden birini geçemezse kapatılır. Video kareleri VGGT'ye değil kontur adımına gider.
2. **Başlangıç tahmini:** ✅ **Karar:** Ortalama FLAME yüzünden sıfırdan optimizasyon; her fotoğrafın başlangıç açısı MediaPipe yaw'ından. Hazır regresör (Pixel3DMM/DECA) yalnız oturtma sürekli yanlış çözüme takılırsa B planı.
3. **Burun araçları nerede çalışacak:** Tarayıcıda (öneri, anlık tepki) mı, sunucuda mı?
4. **Donanım:** ✅ Sunucu laptopu NVIDIA RTX 4050, 6 GB VRAM (boşta ~4,4 GB). Hız hedefi < 1 dk.

---

## 5. Araştırma görev dağılımı (4 kişi, ~1 saat)
| Kişi | Konu | Çıktı |
|---|---|---|
| **A** (3D şekil) | FLAME 2023 Open indirme, örnek fitting kodu (flame-fitting, Pixel3DMM fitting kısmı), MediaPipe → FLAME nokta eşlemesi | FLAME yüklenip Python'da mesh çıkıyor mu? |
| **B** (Doku) | FLAME UV düzeni, fotoğraf → UV izdüşümü örnekleri, görünürlük hesaplama | Doku yaklaşımının 5 maddelik özeti |
| **C** (Arayüz/araçlar) | Three.js GLB yükleme, OrbitControls, vertex deformasyonu, FLAME burun maskesi | Tarayıcıda dönen bir GLB |
| **D** (Karşılaştırma/sunum) | Crisalix vb. akışları, Three.js scissor ile perde görünümü, lisans tablosu | Arayüz taslağı + lisans tablosu |

Araştırma sonunda 10 dakikalık bir toplantıyla 4. bölümdeki kararlar verilir ve Faz 1'e geçilir.

---

## Kaynaklar
- [FLAME resmi sitesi](https://flame.is.tue.mpg.de/) · [FLAME model lisansı](https://flame.is.tue.mpg.de/modellicense.html)
- [VGGT-1B-Commercial (Hugging Face)](https://huggingface.co/facebook/VGGT-1B-Commercial)
- [Skullptor (arXiv 2602.21100)](https://arxiv.org/abs/2602.21100) · [Ubisoft La Forge yazısı](https://www.ubisoft.com/en-us/studio/laforge/news/6OjEwYYCVdydDvDYStOXP6/skullptor-highfidelity-3d-head-reconstruction-in-seconds)
- [Pixel3DMM (GitHub)](https://github.com/SimonGiebenhain/pixel3dmm) · [Pixel3DMM proje sayfası](https://simongiebenhain.github.io/pixel3dmm)
- [flame-fitting (GitHub)](https://github.com/Rubikplayer/flame-fitting)
- [Crisalix (App Store)](https://apps.apple.com/gb/app/crisalix/id505979028) · [Rhinoplasty Simulator Pro](https://apps.apple.com/app/id6769796394) · [Refina](https://apps.apple.com/us/app/id6746223163)
- [Rinoplasti simülasyon yazılımları taraması (Levin vd.)](https://www.thieme-connect.com/products/ejournals/html/10.1055/s-0041-1729911)
