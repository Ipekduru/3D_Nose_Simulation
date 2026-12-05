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

/**
 * Düzenlenmemiş köşe konumlarından düzenlenmiş konumları hesaplar.
 * @param {Float32Array} base   orijinal position dizisi (metre, GLB köşe sırası)
 * @param {object} regions      regions.json
 * @param {object} values       { tool_id: mm | derece }
 * @returns {Float32Array}      yeni position dizisi
 *
 * TODO(C): her araç = yön × (değer/1000) × ağırlık; tip_rotation = subnasale çevresinde x ekseninde dönme;
 * genişlikler x = 0 düzlemine göre simetrik ölçekleme. Ölçek testi: CONTRACT §7.
 */
export function applyTools(base, regions, values) {
  return base.slice();
}
