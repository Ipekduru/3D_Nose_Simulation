// Burun araçları: tek kaynak (CONTRACT §7). Sahibi: C.
export const TOOLS = [
  { id: 'dorsal_hump',     label: 'Burun sırtı kemeri',    unit: 'mm',  min: -4, max: 2,  step: 0.1, view: 'right90', level: 'temel' },
  { id: 'tip_projection',  label: 'Burun ucu çıkıklığı',   unit: 'mm',  min: -4, max: 4,  step: 0.1, view: 'right90', level: 'temel' },
  { id: 'tip_rotation',    label: 'Burun ucu kalkıklığı',  unit: '°',   min: -15, max: 15, step: 0.5, view: 'right90', level: 'temel' },
  { id: 'tip_width',       label: 'Burun ucu genişliği',   unit: 'mm',  min: -3, max: 1,  step: 0.1, view: 'front',   level: 'temel' },
  { id: 'alar_base_width', label: 'Kanat tabanı genişliği', unit: 'mm', min: -4, max: 2,  step: 0.1, view: 'bottom',  level: 'temel' },
  { id: 'dorsum_width',    label: 'Burun sırtı genişliği', unit: 'mm',  min: -2, max: 2,  step: 0.1, view: 'front',   level: 'temel' },
  // Ek araçlar (F14) — hazır olunca açılır
  // { id: 'radix', label: 'Burun kökü', unit: 'mm', min: -3, max: 3, step: 0.1, view: 'right90', level: 'ek' },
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
 *  - Sıra sabit: genişlikler → kemer → uç çıkıklığı → uç kalkıklığı.
 */
export function applyTools(base, regions, values) {
  const out = base.slice();
  const A = regions.anchors;
  const R = regions.regions;
  if (!A?.tip || !R) return out;
  const midX = A.tip[0];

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
  shiftZ('dorsum', values.dorsal_hump);      // − : kemer azalır (geri), + : artar
  shiftZ('tip', values.tip_projection);      // + : uç öne çıkar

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
