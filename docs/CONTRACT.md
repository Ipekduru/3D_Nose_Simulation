# Ortak Sözleşme (CONTRACT)

> Herkesin kodu bu dosyaya göre yazılır. Değiştirmek gerekirse önce ekibe söyle, sonra burayı güncelle.

## 1. Birimler
| Yer | Uzunluk | Açı |
|---|---|---|
| Arka uç (FLAME, fitting, GLB) | **metre** | radyan |
| Arayüz (kaydırıcı, JSON, ekranda) | **mm** | **derece** |

Dönüşüm yalnız arayüzde yapılır: `metre = mm / 1000`. glTF standardı zaten metredir.

## 2. Koordinat sistemi (kanonik poz)
- Sağ el kuralı. **+Y yukarı**, **+Z yüzün baktığı yön** (ön görünümde kameraya doğru), **+X kişinin solu** (ön görünümde ekranın sağı).
- Orta çizgi düzlemi **x = 0**. Simetrik araçlar buna göre çalışır. Hizalamadan (ROADMAP 2.2) sonra GLB bu pozda çıkar.
- FLAME'in kendi eksenleri farklıysa `export.py` kanonik poza çevirir. Arayüz hiçbir zaman eksen düzeltmesi yapmaz.

## 3. Standart görünümler
Kamera hedefi: burun ucu (`regions.json → anchors.tip`). Mesafe ve FOV sabit, öncesi/sonrası aynı kamera.

| id | Ad | Kamera yönü (azimut, yükseklik) |
|---|---|---|
| `front` | Ön | (0°, 0°) |
| `right45` | Sağ çapraz: baş **sağa** dönük, **sol** yanak görünür | (+45°, 0°) |
| `right90` | Sağ profil: baş sağa dönük, sol yüz yarısı görünür | (+90°, 0°) |
| `left45` | Sol çapraz: baş **sola** dönük, **sağ** yanak görünür | (−45°, 0°) |
| `left90` | Sol profil: baş sola dönük, sağ yüz yarısı görünür | (−90°, 0°) |
| `bottom` | Alt | (0°, −65°), alttan yukarı bakar |

Azimut +Y etrafında, +Z'den +X'e doğru pozitif. Tanım yarışma raporundan: "Sağ çapraz: baş sağa yaklaşık 45° dönük" (4.1) ve görünüm tablosu "Sağ çapraz +45°, Sağ profil +90°, Sol çapraz −45°" (6.1). Ekip testinde baş kendi sağına dönünce MediaPipe yaw ≈ −41° ölçüldü.

- **MediaPipe yaw işareti azimutun tersidir.** Oturtmada kamera başlangıcı: `azimut = −yaw` (etikete bakmadan).
- **Yön etiketten değil yaw'ın işaretinden bulunur.** Etiket ters gelirse akış durmaz; yalnız iki çapraz fotoğraf aynı tarafa dönükse uyarı verilir.
- Tam profilde (±90°) MediaPipe yüz bulamaz. Profil fotoğrafı "yüz yok" diye reddedilmez; açı etiketten alınır, burun çizgisi siluetten (MediaPipe Image Segmenter) çıkarılır.
- **Yapılacak:** Geliştirme seti gelince organizasyonun "sağ çapraz" fotoğrafının aynı anlamda olduğunu bir kez kontrol edin.

## 4. Fotoğraf girdi adları
`front`, `right45`, `left45` (zorunlu) · `right90`, `left90`, `video` (isteğe bağlı). API alanları, `data/<kişi>/` dosya adları ve kod sözlük anahtarları aynı adı kullanır: `data/kisi1/front.jpg`.

## 5. API
| Uç | Girdi | Çıktı |
|---|---|---|
| `GET /api/health` | — | `{"ok": true, "flame_ready": bool, "vggt": bool}` |
| `POST /api/check` | multipart, §4'teki alanlar | `{"photos": {"front": {"ok": bool, "yaw_deg": float, "blur": float, "messages": [str]}}, "ok": bool}` |
| `POST /api/reconstruct` | multipart, §4'teki alanlar | §5.1 |
| `GET /api/files/<job_id>/<dosya>` | — | `model.glb`, `regions.json`, `texture.png` vb. |

### 5.1. `/api/reconstruct` cevabı
```json
{
  "job_id": "20261205-160501-ab12",
  "mode": "full | safe | placeholder",
  "glb_url": "/api/files/<job_id>/model.glb",
  "regions_url": "/api/files/<job_id>/regions.json",
  "timings": {"check": 0.4, "landmarks": 0.3, "fit": 8.1, "...": 0},
  "total_sec": 21.7,
  "warnings": ["Sol çapraz fotoğraf biraz bulanık."],
  "fallbacks": ["nose_vggt: CUDA out of memory → nose_contour çıktısı kullanıldı"]
}
```
Fotoğraf uygunsuzsa `422` ve `{"detail": {"photos": {...}}}` (§5'teki `/api/check` biçimi). Uyarı metinleri **teknik olmayan Türkçe**.

## 6. `regions.json`
```json
{
  "units": "m",
  "vertex_count": 5118,
  "anchors": {"tip": [0, 0, 0], "radix": [0, 0, 0], "subnasale": [0, 0, 0], "dorsum_hump": [0, 0, 0],
              "dorsum_l": [0, 0, 0], "dorsum_r": [0, 0, 0], "tip_l": [0, 0, 0], "tip_r": [0, 0, 0],
              "alar_l": [0, 0, 0], "alar_r": [0, 0, 0], "supratip": [0, 0, 0], "columella": [0, 0, 0],
              "flare_l": [0, 0, 0], "flare_r": [0, 0, 0], "glabella": [0, 0, 0], "philtrum": [0, 0, 0]},
  "regions": {
    "nose_all":     {"indices": [1, 2, 3], "weights": [1.0, 0.8, 0.2]},
    "dorsum":       {"indices": [], "weights": []},
    "dorsum_sides": {"indices": [], "weights": []},
    "tip":          {"indices": [], "weights": []},
    "alar_base":    {"indices": [], "weights": []},
    "radix": {}, "length": {}, "supratip": {}, "columella": {}, "alar_rim": {}, "deviation": {},
    "nose_midline": {"indices": [], "weights": [1.0]}
  }
}
```
- Bölgeler `backend/scripts/build_regions.py` ile FLAME şablonundan geometriyle üretilir → `backend/core/nose_regions.json` (FLAME köşe indeksleri, repoda). Kişiye göre değişmez; dayanakların konumu kişinin mesh'inden okunur.
- `_l` = +X tarafı (kişinin solu), `_r` = −X tarafı.

| Bölge | Kullanan araç | Ağırlık 1 olan dayanak |
|---|---|---|
| `nose_all` | sınır: hiçbir araç bunun dışını oynatmaz (çekirdek burun ∪ `radix`) | `glabella`, `philtrum` dışındaki bütün dayanaklar |
| `dorsum` | `dorsal_hump` | `dorsum_hump` |
| `dorsum_sides` | `dorsum_width` | `dorsum_l`, `dorsum_r` |
| `tip` | `tip_projection`, `tip_rotation` (pivot `subnasale`), `tip_width` | `tip`, `tip_l`, `tip_r` |
| `alar_base` | `alar_base_width` | `alar_l`, `alar_r` |
| `radix` | `radix` (alına doğru çekirdeğin dışına taşar) | `radix` |
| `length` | `length` (kök 0 → uç 1; subnasale ve kanat tabanı 0) | `tip` |
| `supratip` | `supratip` (uç ve kemer noktası 0) | `supratip` |
| `columella` | `columella_show` (uç ve subnasale 0) | `columella` |
| `alar_rim` | `alar_flare` (kanat tabanı `alar_l/r` 0) | `flare_l`, `flare_r` |
| `deviation` | `deviation` (çekirdek burun ağırlığı) | burun orta çizgisi |
| `nose_midline` | `deviation`: şablonda x≈0 olan burun sırtı/uç/kolumella köşeleri; sapma bunlardan ölçülür | — |
- `glabella` (alın) ve `philtrum` (üst dudak) burun dışındaki orta çizgi noktalarıdır; yüz orta çizgisi bu ikisinden geçen doğrudur. Hiçbir araç onları oynatmaz.
- **İndeksler GLB'deki köşe sırasına göredir, FLAME sırasına göre değil.** UV dikişlerinde köşeler çoğaldığı için GLB'de 5023'ten fazla köşe olur. `regions.py` bölgeleri FLAME'de tanımlar, `export.py` bunları GLB sırasına çevirir. Dışa aktarmada `trimesh` ile `process=False` kullanılır (köşeler birleştirilmez, sıra bozulmaz).
- Ağırlık 0–1. Bölge merkezinde 1, kenara doğru smoothstep ile 0.
- Bölge adları serbest, araçlar ihtiyaç duydukça eklenir. Yeni bölge ekleyen bu tabloya bir satır yazar.

## 7. Burun araçları
`frontend/src/tools/tools.js` içindeki `TOOLS` tablosu tek kaynaktır.

| id | Ad | Birim | Aralık | Referans görünüm | Seviye |
|---|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | mm | −4 / +2 | `right90` | Temel |
| `tip_projection` | Burun ucu çıkıklığı | mm | −4 / +4 | `right90` | Temel |
| `tip_rotation` | Burun ucu kalkıklığı | deg | −15 / +15 | `right90` | Temel |
| `tip_width` | Burun ucu genişliği | mm | −3 / +1 | `front` | Temel |
| `alar_base_width` | Kanat tabanı genişliği | mm | −4 / +2 | `bottom` | Temel |
| `dorsum_width` | Burun sırtı genişliği | mm | −2 / +2 | `front` | Temel |
| `radix` | Burun kökü | mm | −3 / +3 | `right90` | Ek |
| `length` | Burun uzunluğu | mm | −5 / +5 | `right90` | Ek |
| `columella_show` | Delikler arası köprü | mm | −3 / +3 | `right90` | Ek |
| `alar_flare` | Kanat açıklığı | mm | −2 / +2 | `bottom` | Ek |
| `deviation` | Eğrilik düzeltme | % | 0 / 100 | `front` | Ek |
| `supratip` | Uç üstü çukurluğu | mm | −2 / +2 | `right90` | Ek |

**Ölçek kuralı:** Bölge merkezindeki dayanak köşesi kaydırıcıdaki değer kadar yer değiştirir (ağırlık = 1). Test: `dorsal_hump = −2` iken `anchors.dorsum_hump` noktası z ekseninde tam 2 mm geri gider.

**Yönler (+ değer):** kök öne çıkar · burun uzar (uç kök→uç doğrultusunda, yan bileşen yok) · kolumella aşağı iner (daha çok görünür) · kanatlar dışa açılır · uç üstü çukuru derinleşir (geri) · eğrilik %0 dokunmaz, %100 burun orta çizgisini yüz orta çizgisine tam çeker.

**Eğrilik kuralı:** Simetri kuralının tek istisnası. Her `nose_midline` köşesinin yüz orta çizgisinden x sapması ölçülür, y'ye göre ara değerlenir; her köşe `yüzde × sapma(y) × ağırlık` kadar geri çekilir. Genişlik araçları düzeltilmiş orta çizgiyi kullanır. Test: yapay olarak eğilmiş burunda %100 → uç ve kemer noktasının sapması 0.

**Sıra:** eğrilik → genişlikler → uzunluk → kök → kemer → uç üstü → uç çıkıklığı → kolumella → uç kalkıklığı.

**Genişlik kuralı:** Genişlik araçlarında değer **toplam genişlik** değişimidir; her taraf değerin yarısı kadar hareket eder. Yanal hareket `değer/2 × clamp(x / x_ref, −1, 1) × ağırlık`; `x_ref` o taraftaki dayanağın orta çizgiye uzaklığıdır (orta çizgi hareket etmez, yüzey ortadan yırtılmaz). Test: `alar_base_width = −4` iken `alar_l` ile `alar_r` arası x mesafesi tam 4 mm azalır. Kanat açıklığı da genişlik aracıdır (`flare_l`–`flare_r`).

Testler: `cd frontend && npm test` (şablonda 38 kontrol: her aracın ölçeği, korunan noktalar, bütün araçlar uçtayken burun dışı hareketsiz).

## 8. Değişiklik JSON'u (dışa aktarma, F12)
```json
{
  "version": 1,
  "job_id": "20261205-160501-ab12",
  "exported_at": "2026-12-06T12:41:00+03:00",
  "units": {"length": "mm", "angle": "deg"},
  "values":  {"dorsal_hump": -2.0, "tip_rotation": 5.0},
  "history": [{"tool": "dorsal_hump", "from": 0, "to": -2.0, "t": "2026-12-06T12:40:10+03:00"}]
}
```
`values` yalnız sıfırdan farklı araçları içerir. GLB **düzenlenmemiş** modeldir; düzenlenmiş hâl bu JSON'dan yeniden üretilir.

## 9. Ara çıktılar (`outputs/<job_id>/`)
| Dosya | Yazan adım | İçerik |
|---|---|---|
| `input/` | API | yüklenen fotoğraflar (git'e girmez) |
| `check.npz`, `landmarks.npz` | 1 | noktalar (piksel), iris, yaw |
| `fit.npz` | 2 | `verts` (5023×3, m), `betas`, `cams` |
| `nose_contour.npz`, `nose_vggt.npz` | 3a, 3b | `verts` |
| `texture.npz` + `texture.png` | 4 | UV doku |
| `regions.json`, `model.glb` | 5 | arayüze gidenler |
| `timings.json` | pipeline | adım süreleri |

Bir adım üzerinde çalışan kişi önceki adımları yeniden çalıştırmaz: `python -m scripts.time_run data/kisi1 --job kisi1 --from texture`.
