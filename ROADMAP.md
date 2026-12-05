# Yol Haritası: Fotoğraftan 3D Burun Simülasyonu

> Süre: 5 Aralık ~12:30 → 6 Aralık 12:30 (kod dondurma). Test üretimi 12:30–13:00, sunum 13:30–16:00.
> Kural: **Önce uçtan uca kaba ama çalışan akış, sonra iyileştirme.** Kişi 1'in modeli 10 dk içinde çıkmazsa takım puan alamaz.

İşaretler: 🔴 Zorunlu (Must) · 🟢 İsteğe bağlı / bonus · `F#` = rapordaki gereksinim kodu

---

## Ekip (4 kişi)
| Rol | Ana sorumluluk | Fazlar |
|---|---|---|
| **A: 3D şekil** | MediaPipe, FLAME fitting, kişiye özgü burun | 1.3, 2.1–2.4 |
| **B: Doku + arka uç** | Fotoğraf kontrolü, UV doku, FastAPI, GLB üretimi | 1.2, 1.4, 2.5–2.6, 5.1 |
| **C: Arayüz + araçlar** | Yükleme ekranı, Three.js görüntüleyici, 6 burun aracı | 1.1, 1.5, Faz 3 |
| **D: Karşılaştırma + sunum** | 6 görünüm, perde, dışa aktarma, ekstralar, README, sunum, test | Faz 4, 5.2–5.6, Faz 6 |

## Faz 0: Araştırma ve kurulum (0–2. saat)
- [ ] 0.1 FLAME 2023 Open + maskeler + UV dosyasını indir (kayıt gerekli, **ilk iş**)
- [ ] 0.2 Ön araştırma, **en fazla 1 saat**, kişi başı bir konu → bkz. [RESEARCH.md](RESEARCH.md) §5
- [ ] 0.3 10 dk karar toplantısı: geometri yaklaşımı, başlangıç tahmini, araçların çalışacağı yer, donanım (RESEARCH.md §4)
- [ ] 0.4 Repo iskeleti: `backend/` (FastAPI + PyTorch), `frontend/` (Vite + Three.js)
- [ ] 0.5 GPU ortamı, MediaPipe Face Landmarker modeli
- [ ] 0.6 `.gitignore`: yüz fotoğrafları ve üretilen modeller repoya girmez
- [ ] 0.7 Geliştirme setini al

## Faz 1: Temel özellik: fotoğraf → 3D kafa (2–6. saat) 🎯 Kontrol noktası 1
> **En öncelikli iş.** Diğer her şey bunun üzerine kurulur ve puan almanın ön şartıdır.
> Akış: 3 fotoğraf yükle → kontrol et → FLAME oturt → doku giydir → GLB olarak tarayıcıda göster.
- [ ] 1.1 🔴 Yükleme ekranı: 3 etiketli alan + örnek poz çizimi (F1)
- [ ] 1.2 🔴 Fotoğraf kontrolü: yüz var mı, poz açısı (0° / ±45°), bulanıklık → anlaşılır uyarı (F2)
- [ ] 1.3 🔴 Kaba FLAME oturtma: 3 görünümün yüz noktalarına shape/pose/kamera optimizasyonu (F3)
- [ ] 1.4 🔴 Kaba doku: ön fotoğrafın UV'ye izdüşümü (F4)
- [ ] 1.5 🔴 GLB üretimi + Three.js görüntüleyici, döndürme/yakınlaştırma (F5)
- [ ] 1.6 İlerleme göstergesi + geçen süre

**Çıkış kriteri:** Fotoğraf yüklenince ekranda dokulu, dönen bir kafa görünüyor.

## Faz 2: Benzerlik (6–14. saat), A kriteri, 40 puan
- [ ] 2.1 🔴 Çok görünümlü fitting iyileştirme: ortak shape, görünüm başına pose, regularizasyon
- [ ] 2.2 🔴 Kafa hizalama: baş dik ve düz karşıya bakıyor (standart görünümler için şart)
- [ ] 2.3 🔴 Kişiye özgü burun: burun bölgesine vertex offset + Laplacian düzgünlük; burun noktaları ve çapraz/profil siluetine uydurma
- [ ] 2.4 🟢 İsteğe bağlı, koşullu: VGGT nokta bulutu + burun bölgesinde non-rigid ICP. **Yalnız** VGGT-1B-Commercial onaylanırsa ve 4050'de (6 GB) testi geçerse (bellek yetiyor, < 10 sn, burun net). Biri olmazsa kapatılır, geri dönülmez.
- [ ] 2.5 🔴 Çok görünümlü doku: açı/görünürlük ağırlıklı harmanlama, renk eşitleme, dikiş yumuşatma
- [ ] 2.6 🔴 Görünmeyen bölgeleri doldurma (inpaint / ortalama ten rengi)
- [ ] 2.7 Geliştirme setinde model ile fotoğrafı aynı açıdan yan yana koyup kontrol et

**Çıkış kriteri:** Kişi modelde ilk bakışta tanınıyor; burun profilde fotoğrafla örtüşüyor.

## Faz 3: Burun araçları (6–16. saat, Faz 2 ile paralel), B kriteri, 30 puan
- [ ] 3.1 🔴 FLAME burun vertex'leri üzerinde bölge maskeleri + yumuşak geçiş ağırlıkları
- [ ] 3.2 🔴 Araç 1: Burun sırtı kemeri (profil, mm, −4/+2)
- [ ] 3.3 🔴 Araç 2: Burun ucu çıkıklığı (profil/alt, mm, ±4)
- [ ] 3.4 🔴 Araç 3: Burun ucu kalkıklığı (profil, derece, ±15)
- [ ] 3.5 🔴 Araç 4: Burun ucu genişliği (ön/alt, mm, −3/+1)
- [ ] 3.6 🔴 Araç 5: Kanat tabanı genişliği (ön/alt, mm, −4/+2)
- [ ] 3.7 🔴 Araç 6: Burun sırtı genişliği (ön, mm, ±2)
- [ ] 3.8 🔴 Kaydırıcı paneli + anlık mm/derece değeri (F6)
- [ ] 3.9 🔴 Araç seçilince kamera referans görünüme döner (F7)
- [ ] 3.10 🔴 Geri al / sıfırla (F11)
- [ ] 3.11 🔴 Doğrulama: ölçek testi (2 mm = 2 mm), simetri, uç değerlerde bozulma yok

**Çıkış kriteri:** 6 aracın hepsi çalışıyor, birimler tutarlı, yüzeyde yırtılma yok.

## Faz 4: Karşılaştırma ve dışa aktarma (14–18. saat), C kriteri, 20 puan
- [ ] 4.1 🔴 6 sabit kamera, tek tıkla: ön, ±45°, ±90°, alt (F10)
- [ ] 4.2 🔴 Öncesi/sonrası yan yana, aynı kamera, açık etiketli (F8)
- [ ] 4.3 🔴 Kaydırmalı (perde) karşılaştırma (F9)
- [ ] 4.4 🔴 Dışa aktarma: düzenlenmemiş model GLB + doku, değişiklik JSON'u (F12)

**Çıkış kriteri:** Tüm zorunlu gereksinimler (F1–F12) çalışıyor.

## Faz 5: Ekstralar (18–21. saat), puan/efor sırasıyla
- [ ] 5.1 🟢 Hız optimizasyonu: modeller açılışta yüklü, iterasyon azaltma, aşama süreleri log (+5/+10/+20)
- [ ] 5.2 🟢 Ekranda süre sayacı (F18)
- [ ] 5.3 🟢 Video desteği: videodan ±90°'ye yakın kareleri seçip kontur adımına (3a) ek görünüm olarak ver; VGGT'ye video verilmez (F13, +5)
- [ ] 5.4 🟢 Fark haritası, mm cinsinden renkli (F16)
- [ ] 5.5 🟢 Ölçüm çizgileri: alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu (F15)
- [ ] 5.6 🟢 Pafta: 6 görünüm öncesi/sonrası tek PNG/PDF (F17)
- [ ] 5.7 🟢 Ek burun araçları: kök, uzunluk, delikler arası köprü, kanat açıklığı, eğrilik, uç üstü çukurluğu (F14)
- [ ] 5.8 🟢 Mobil uyumlu arayüz (F19)

## Faz 6: Sağlamlaştırma ve prova (21–24. saat) 🔒 Yeni özellik yok
- [ ] 6.1 Gizli test provası: yeni bir kişiyle tam akış, süre ölçümü, ekran kaydında saat görünüyor mu
- [ ] 6.2 3 kişiyi 30 dakikada işleme planı (sıra: Kişi 1 → 2 → 3)
- [ ] 6.3 Hata durumları: boş ekran, kötü fotoğraf, sunucu hatası
- [ ] 6.4 README: kurulum, donanım, mimari, model lisans tablosu (ticari kullanıma kapalı olanlar işaretli)
- [ ] 6.5 Sunum taslağı (5–7 slayt) + jüri sorularına cevaplar
- [ ] 6.6 12:30'da kod dondurma + sürüm etiketi

## Test günü (6 Aralık)
- [ ] 12:30 Ekran kaydını başlat → Kişi 1 → Kişi 2 → Kişi 3; modeller + JSON dışa aktar
- [ ] 13:00 Ekran kaydı ve modelleri hackathon.prosicht.com'a yükle
- [ ] 13:00–13:30 Test sonuçlarını sunuma ekle, sunum dosyasını yükle
- [ ] 13:30–16:00 Sunum (en fazla 5 dk) + canlı demo

---

## Kontrol noktaları
| Saat | Hedef |
|---|---|
| 6 | Kaba akış uçtan uca çalışıyor |
| 14 | Model kişiye benziyor |
| 16 | 6 temel araç çalışıyor |
| 18 | Karşılaştırma + dışa aktarma hazır (tüm Must'lar tamam) |
| 21 | Özellik dondurma, sadece hata düzeltme |

## Riskler
| Risk | B planı |
|---|---|
| FLAME indirmesi gecikir | Bu arada MediaPipe 478 noktalı mesh ile iskeleti kur |
| Burun ortalamada kalıyor | Siluet ağırlığını artır; VGGT + ICP |
| Dokuda dikiş izi | Ön fotoğrafa öncelik, kenarlarda feather/Poisson harmanlama |
| Süre > 1 dk | İterasyon ve doku çözünürlüğünü düşür (benzerlik hızdan önemli) |
| Kişi 1 > 10 dk | Kaba ama garanti çalışan "güvenli mod" akışı hazır |
