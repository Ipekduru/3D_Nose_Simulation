// Burun araçları: tek kaynak (CONTRACT §7). Sahibi: C.
// short: kart başlığı · desc: ne yapar ve + / − yönü · region: dokununca modelde renklenen bölge
export const TOOLS = [
  { id: 'dorsal_hump',     label: 'Burun sırtı kemeri',     short: 'Kemer',          unit: 'mm', min: -4, max: 2,   step: 0.1, view: 'right90', level: 'temel', region: 'dorsum',
    desc: 'Burun sırtındaki çıkıntı. − düzleştirir, + belirginleştirir.' },
  { id: 'tip_projection',  label: 'Burun ucu çıkıklığı',    short: 'Uç çıkıklığı',   unit: 'mm', min: -4, max: 4,   step: 0.1, view: 'right90', level: 'temel', region: 'tip',
    desc: 'Ucun yüzden ne kadar öne çıktığı. + öne, − geriye.' },
  { id: 'tip_rotation',    label: 'Burun ucu kalkıklığı',   short: 'Uç kalkıklığı',  unit: '°',  min: -15, max: 15, step: 0.5, view: 'right90', level: 'temel', region: 'tip',
    desc: 'Ucun açısı. + yukarı kalkar, − aşağı iner.' },
  { id: 'tip_width',       label: 'Burun ucu genişliği',    short: 'Uç genişliği',   unit: 'mm', min: -3, max: 1,   step: 0.1, view: 'front',   level: 'temel', region: 'tip',
    desc: 'Burun ucunun eni. − inceltir, + genişletir.' },
  { id: 'alar_base_width', label: 'Kanat tabanı genişliği', short: 'Kanat tabanı',   unit: 'mm', min: -4, max: 2,   step: 0.1, view: 'bottom',  level: 'temel', region: 'alar_base',
    desc: 'Kanatların yüze bağlandığı yerdeki genişlik. − daraltır.' },
  { id: 'dorsum_width',    label: 'Burun sırtı genişliği',  short: 'Sırt genişliği', unit: 'mm', min: -2, max: 2,   step: 0.1, view: 'front',   level: 'temel', region: 'dorsum_sides',
    desc: 'Burun sırtının eni. − inceltir, + genişletir.' },
  // Ek araçlar (F14)
  { id: 'radix',           label: 'Burun kökü',             short: 'Kök',            unit: 'mm', min: -3, max: 3,   step: 0.1, view: 'right90', level: 'ek', region: 'radix',
    desc: 'Gözlerin arasındaki başlangıç noktası. + yükseltir, − alçaltır.' },
  { id: 'length',          label: 'Burun uzunluğu',         short: 'Uzunluk',        unit: 'mm', min: -5, max: 5,   step: 0.1, view: 'right90', level: 'ek', region: 'length',
    desc: 'Kökten uca uzunluk. + uzatır, − kısaltır; kök yerinde kalır.' },
  { id: 'supratip',        label: 'Uç üstü çukurluğu',      short: 'Uç üstü',        unit: 'mm', min: -2, max: 2,   step: 0.1, view: 'right90', level: 'ek', region: 'supratip',
    desc: 'Ucun hemen üstündeki hafif çukur. + derinleştirir, − doldurur.' },
  { id: 'columella_show',  label: 'Delikler arası köprü',   short: 'Köprü',          unit: 'mm', min: -3, max: 3,   step: 0.1, view: 'right90', level: 'ek', region: 'columella',
    desc: 'Burun delikleri arasındaki köprü. + yandan daha çok görünür.' },
  { id: 'alar_flare',      label: 'Kanat açıklığı',         short: 'Kanat açıklığı', unit: 'mm', min: -2, max: 2,   step: 0.1, view: 'bottom',  level: 'ek', region: 'alar_rim',
    desc: 'Burun deliklerinin dışa açılması. + açar, − daraltır.' },
  { id: 'deviation',       label: 'Eğrilik düzeltme',       short: 'Eğrilik',        unit: '%',  min: 0,  max: 100, step: 1,   view: 'front',   level: 'ek', region: 'deviation',
    desc: 'Eğri burnu yüzün orta çizgisine çeker. %100 tam düzeltir.' },
];

const MM = 0.001;
const DEG = Math.PI / 180;

/**
 * Düzenlenmemiş köşe konumlarından düzenlenmiş konumları hesaplar (CONTRACT §6–7).
 * @param {Float32Array} base   orijinal position dizisi (metre, GLB köşe sırası); DEĞİŞTİRİLMEZ
 * @param {object} regions      regions.json (indices GLB sırasında, weights 0–1, anchors metre)
 * @param {object} values       { tool_id: mm | derece }
 * @returns {Float32Array}      yeni position dizisi
 *
 * Kurallar:
 *  - Her bölgenin ağırlığı nose_all ile çarpılmış gelir → burnun dışı hiç hareket etmez.
 *  - Dayanak köşesinde ağırlık 1 → dayanak tam kaydırıcıdaki kadar hareket eder (ölçek kuralı).
 *  - Genişlikler: değer TOPLAM genişlik; her taraf değer/2 × clamp(x/x_ref) kadar → orta çizgi sabit.
 *  - Eğrilik düzeltme simetri kuralının tek istisnası: burnu yüz orta çizgisine çeker.
 *  - Sıra sabit: eğrilik → genişlikler → uzunluk → kök → kemer → uç üstü → uç çıkıklığı
 *    → kolumella → uç kalkıklığı.
 */
export function applyTools(base, regions, values) {
  const out = base.slice();
  const A = regions.anchors;
  const R = regions.regions;
  if (!A?.tip || !R) return out;
  let midX = A.tip[0];

  // Eğrilik düzeltme (%): burun orta çizgisinin yüz orta çizgisinden sapması, ağırlıkla geri çekilir.
  // Yüz orta çizgisi burun dışındaki iki noktadan (alın: glabella, üst dudak: philtrum) geçen doğru.
  const dev = values.deviation;
  if (dev && R.deviation && R.nose_midline && A.glabella && A.philtrum) {
    const [gx, gy] = A.glabella, [px, py] = A.philtrum;
    const faceX = (y) => gx + ((y - gy) * (px - gx)) / (py - gy);
    const pts = R.nose_midline.indices
      .map((j) => [base[j * 3 + 1], base[j * 3] - faceX(base[j * 3 + 1])])   // [y, sapma]
      .sort((a, b) => a[0] - b[0]);
    const offset = (y) => {   // y'de doğrusal ara değer; uçlarda sabit
      if (y <= pts[0][0]) return pts[0][1];
      for (let k = 1; k < pts.length; k++) {
        if (y <= pts[k][0]) {
          const [y0, o0] = pts[k - 1], [y1, o1] = pts[k];
          return y1 === y0 ? o1 : o0 + ((y - y0) * (o1 - o0)) / (y1 - y0);
        }
      }
      return pts[pts.length - 1][1];
    };
    const f = Math.max(0, Math.min(100, dev)) / 100;
    const reg = R.deviation;
    for (let k = 0; k < reg.indices.length; k++) {
      const i = reg.indices[k] * 3;
      out[i] -= f * offset(base[i + 1]) * reg.weights[k];
    }
    midX -= f * offset(A.tip[1]);   // genişlik araçları düzeltilmiş orta çizgiyi kullanır
  }

  // Genişlik: x yönünde, orta çizgiye göre simetrik
  const width = (regionName, leftAnchor, rightAnchor, mm) => {
    const reg = R[regionName];
    if (!mm || !reg || !A[leftAnchor] || !A[rightAnchor]) return;
    const half = (mm * MM) / 2;
    const refL = Math.abs(A[leftAnchor][0] - midX);
    const refR = Math.abs(A[rightAnchor][0] - midX);
    for (let k = 0; k < reg.indices.length; k++) {
      const i = reg.indices[k] * 3;
      const dx = out[i] - midX;
      const ref = dx >= 0 ? refL : refR;
      const s = Math.max(-1, Math.min(1, dx / ref));
      out[i] += half * s * reg.weights[k];
    }
  };

  // Öne/arkaya (z) öteleme
  const shiftZ = (regionName, mm) => {
    const reg = R[regionName];
    if (!mm || !reg) return;
    const d = mm * MM;
    for (let k = 0; k < reg.indices.length; k++) out[reg.indices[k] * 3 + 2] += d * reg.weights[k];
  };

  width('dorsum_sides', 'dorsum_l', 'dorsum_r', values.dorsum_width);
  width('tip', 'tip_l', 'tip_r', values.tip_width);
  width('alar_base', 'alar_l', 'alar_r', values.alar_base_width);
  width('alar_rim', 'flare_l', 'flare_r', values.alar_flare);   // + : delikler dışa açılır

  // Uzunluk: kök sabit, uç kök→uç doğrultusunda (yan bileşen yok). + : burun uzar
  const len = values.length;
  if (len && R.length && A.radix) {
    const dy = A.tip[1] - A.radix[1], dz = A.tip[2] - A.radix[2];
    const n = Math.hypot(dy, dz);
    const d = len * MM;
    const reg = R.length;
    for (let k = 0; k < reg.indices.length; k++) {
      const i = reg.indices[k] * 3;
      out[i + 1] += (d * dy / n) * reg.weights[k];
      out[i + 2] += (d * dz / n) * reg.weights[k];
    }
  }

  shiftZ('radix', values.radix);             // + : kök yükselir (öne çıkar)
  shiftZ('dorsum', values.dorsal_hump);      // − : kemer azalır (geri), + : artar
  shiftZ('supratip', values.supratip && -values.supratip);   // + : çukur derinleşir (geri)
  shiftZ('tip', values.tip_projection);      // + : uç öne çıkar

  // Kolumella: + : aşağı iner, profilde daha çok görünür
  const col = values.columella_show;
  if (col && R.columella) {
    const d = col * MM;
    const reg = R.columella;
    for (let k = 0; k < reg.indices.length; k++) out[reg.indices[k] * 3 + 1] -= d * reg.weights[k];
  }

  // Kalkıklık: uç bölgesi subnasale çevresinde x ekseninde döner. + : uç yukarı kalkar.
  const rot = values.tip_rotation;
  if (rot && R.tip && A.subnasale) {
    const [, py, pz] = A.subnasale;
    const reg = R.tip;
    for (let k = 0; k < reg.indices.length; k++) {
      const i = reg.indices[k] * 3;
      const a = rot * DEG * reg.weights[k];
      const y = out[i + 1] - py;
      const z = out[i + 2] - pz;
      // y-z düzleminde, uç (+z) yukarı (+y) doğru dönecek yönde
      out[i + 1] = py + y * Math.cos(a) + z * Math.sin(a);
      out[i + 2] = pz - y * Math.sin(a) + z * Math.cos(a);
    }
  }
  return out;
}
