// Burun araçları ölçek ve güvenlik testi (CONTRACT §7). Sahibi: C.
// Kullanım (frontend/ içinden):  npm test            → ../outputs/template
//                                node tests/tools.test.mjs ../outputs/<job_id>
// Önce şablon üretilir: backend/ içinden  py -3.11 -m scripts.build_regions --glb ..\outputs\template
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { TOOLS, applyTools, personalize } from '../src/tools/tools.js';

const dir = process.argv[2] ?? '../outputs/template';
const regions = JSON.parse(readFileSync(join(dir, 'regions.json'), 'utf8'));
const base = readGlbPositions(join(dir, 'model.glb'));

const TOL_MM = 0.01;
let failed = 0;
const check = (name, got, want, unit = 'mm') => {
  const ok = Math.abs(got - want) <= TOL_MM;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} ${name}: ${got.toFixed(3)} ${unit} (beklenen ${want})`);
};

// Dayanak konumlarından köşe indeksi
const idx = {};
for (const [k, p] of Object.entries(regions.anchors)) {
  let best = -1, bd = Infinity;
  for (let i = 0; i < base.length; i += 3) {
    const d = (base[i] - p[0]) ** 2 + (base[i + 1] - p[1]) ** 2 + (base[i + 2] - p[2]) ** 2;
    if (d < bd) { bd = d; best = i / 3; }
  }
  idx[k] = best;
}
const P = (arr, k) => [arr[idx[k] * 3], arr[idx[k] * 3 + 1], arr[idx[k] * 3 + 2]];
const mm = (m) => m * 1000;
const run = (values) => applyTools(base, regions, values);

// 1) Ölçek: her araç tek başına
let out = run({ dorsal_hump: -2 });
check('Kemer −2 → dorsum_hump z', mm(P(out, 'dorsum_hump')[2] - P(base, 'dorsum_hump')[2]), -2);

out = run({ tip_projection: 3 });
check('Uç çıkıklığı +3 → tip z', mm(P(out, 'tip')[2] - P(base, 'tip')[2]), 3);

const ang = (arr) => {
  const t = P(arr, 'tip'), s = P(arr, 'subnasale');
  return Math.atan2(t[1] - s[1], t[2] - s[2]) * 180 / Math.PI;
};
out = run({ tip_rotation: 10 });
check('Kalkıklık +10° → uç açısı', ang(out) - ang(base), 10, '°');
check('Kalkıklık → subnasale (pivot) hareketi', mm(Math.hypot(...P(out, 'subnasale').map((v, i) => v - P(base, 'subnasale')[i]))), 0);

const widthCase = (tool, l, r, value) => {
  const o = run({ [tool]: value });
  const w0 = P(base, l)[0] - P(base, r)[0];
  const w1 = P(o, l)[0] - P(o, r)[0];
  check(`${tool} ${value > 0 ? '+' : ''}${value} → ${l}–${r} genişliği`, mm(w1 - w0), value);
  const dl = mm(P(o, l)[0] - P(base, l)[0]);
  const dr = mm(P(o, r)[0] - P(base, r)[0]);
  check(`${tool} simetri (sol + sağ hareket)`, dl + dr, 0);
};
widthCase('tip_width', 'tip_l', 'tip_r', -2);
widthCase('alar_base_width', 'alar_l', 'alar_r', -4);
widthCase('dorsum_width', 'dorsum_l', 'dorsum_r', 2);

// 1b) Ek araçlar (F14): ölçek + korunması gereken noktalar yerinde
const moved = (o, k) => mm(Math.hypot(...P(o, k).map((v, i) => v - P(base, k)[i])));
const dist = (arr, a, b) => mm(Math.hypot(...P(arr, a).map((v, i) => v - P(arr, b)[i])));

out = run({ radix: 2 });
check('Kök +2 → radix z', mm(P(out, 'radix')[2] - P(base, 'radix')[2]), 2);
check('Kök → uç hareketi', moved(out, 'tip'), 0);

out = run({ length: 3 });
check('Uzunluk +3 → kök–uç mesafesi', dist(out, 'tip', 'radix') - dist(base, 'tip', 'radix'), 3);
for (const k of ['radix', 'subnasale', 'alar_l', 'alar_r']) check(`Uzunluk → ${k} hareketi`, moved(out, k), 0);

out = run({ supratip: 1.5 });
check('Uç üstü +1,5 → supratip z', mm(P(out, 'supratip')[2] - P(base, 'supratip')[2]), -1.5);
for (const k of ['tip', 'dorsum_hump']) check(`Uç üstü → ${k} hareketi`, moved(out, k), 0);

out = run({ columella_show: 2 });
check('Köprü +2 → kolumella y', mm(P(out, 'columella')[1] - P(base, 'columella')[1]), -2);
for (const k of ['tip', 'subnasale']) check(`Köprü → ${k} hareketi`, moved(out, k), 0);

widthCase('alar_flare', 'flare_l', 'flare_r', 2);
out = run({ alar_flare: 2 });
for (const k of ['alar_l', 'alar_r']) check(`Kanat açıklığı → ${k} (taban) hareketi`, moved(out, k), 0);

// Eğrilik: şablon burnu düz olduğu için burnu yapay olarak 3 mm sola eğip düzeltiyoruz
{
  const A = regions.anchors;
  const faceX = (y) => A.glabella[0] + ((y - A.glabella[1]) * (A.philtrum[0] - A.glabella[0])) / (A.philtrum[1] - A.glabella[1]);
  const bent = base.slice();
  const reg = regions.regions.deviation;
  reg.indices.forEach((j, k) => { bent[j * 3] += 0.003 * reg.weights[k]; });
  const offMid = (arr, k) => mm(P(arr, k)[0] - faceX(P(arr, k)[1]));
  const before = offMid(bent, 'tip');
  for (const pct of [0, 50, 100]) {
    const o = applyTools(bent, regions, { deviation: pct });
    check(`Eğrilik %${pct} → ucun orta çizgiden sapması`, offMid(o, 'tip'), +(before * (1 - pct / 100)).toFixed(3));
  }
  const o = applyTools(bent, regions, { deviation: 100 });
  check('Eğrilik %100 → kemer noktası sapması', offMid(o, 'dorsum_hump'), 0);
  const still = ['glabella', 'philtrum'].every((k) => P(o, k).every((v, i) => v === P(bent, k)[i]));
  if (!still) failed++;
  console.log(`${still ? '✓' : '✗'} Eğrilik → yüz orta çizgisi noktaları (alın, üst dudak) yerinde`);
  // Şablonun kendi küçük sapması da düzeltilir → eğik ve düz burun %100'de aynı yere gelmeli
  const straight = applyTools(base, regions, { deviation: 100 });
  for (const k of ['tip', 'alar_l', 'alar_r']) {
    check(`Eğrilik %100 → ${k}: eğik ve düz burun aynı yerde`, mm(Math.hypot(...P(o, k).map((v, i) => v - P(straight, k)[i]))), 0);
  }
}

// 2) Güvenlik: bütün araçlar uç değerlerde
const inNose = new Set(regions.regions.nose_all.indices);
for (const pick of ['min', 'max']) {
  const values = Object.fromEntries(TOOLS.map((t) => [t.id, t[pick]]));
  const o = run(values);
  let moved = 0, nan = 0;
  for (let i = 0; i < base.length; i++) {
    if (!Number.isFinite(o[i])) nan++;
    else if (!inNose.has(Math.floor(i / 3)) && o[i] !== base[i]) moved++;
  }
  const ok = moved === 0 && nan === 0;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} Bütün araçlar ${pick}: burun dışında hareket eden ${moved}, geçersiz değer ${nan}`);
}

// 2b) Kişiye göre kemer: sırtın alt yarısına 2 mm yapay kemer eklenir
{
  const A = regions.anchors, R = regions.regions;
  const flat = personalize(base, regions);
  const okFlat = flat.regions.dorsum === regions.regions.dorsum && !flat.regions.dorsum_straighten;
  if (!okFlat) failed++;
  console.log(`${okFlat ? '✓' : '✗'} Düz sırtta (şablon) kemer bölgesi değişmiyor`);

  const yc = A.supratip[1] + 0.3 * (A.radix[1] - A.supratip[1]);
  const b2 = base.slice();
  R.nose_all.indices.forEach((j, k) => {
    const x = base[j * 3] - A.tip[0], y = base[j * 3 + 1];
    b2[j * 3 + 2] += 0.002 * R.nose_all.weights[k] * Math.exp(-0.5 * ((y - yc) / 0.004) ** 2) * Math.exp(-0.5 * (x / 0.005) ** 2);
  });
  const reg2 = personalize(b2, regions);
  const h = reg2.hump_mm ?? 0;
  const okFound = h > 1.5 && h < 2.1 && Math.abs(reg2.anchors.dorsum_hump[1] - yc) < 0.003;
  if (!okFound) failed++;
  console.log(`${okFound ? '✓' : '✗'} Yapay 2 mm kemer bulundu: ${h.toFixed(2)} mm, tepe ${((reg2.anchors.dorsum_hump[1] - yc) * 1000).toFixed(1)} mm uzakta`);

  // Kemer kadar alınınca sırt kökten uç üstüne düz çizgi olmalı
  const excess = (arr) => {
    const p = R.nose_midline.indices.map((j) => [arr[j * 3 + 1], arr[j * 3 + 2]])
      .filter(([y]) => y <= A.radix[1] && y >= A.supratip[1]).sort((a, b) => b[0] - a[0]);
    const [y0, z0] = p[0], [y1, z1] = p[p.length - 1];
    return Math.max(...p.map(([y, z]) => z - (z0 + ((z1 - z0) * (y - y0)) / (y1 - y0)))) * 1000;
  };
  const o2 = applyTools(b2, reg2, { dorsal_hump: -h });
  const ex = excess(o2);
  const okStraight = ex < 0.15;
  if (!okStraight) failed++;
  console.log(`${okStraight ? '✓' : '✗'} Kemer −${h.toFixed(2)} → sırtta kalan kemer ${ex.toFixed(2)} mm (öncesi ${excess(b2).toFixed(2)})`);

  const o3 = applyTools(b2, reg2, { dorsal_hump: -3 });
  const hi = (() => { let best = 0, bd = Infinity; for (let i = 0; i < b2.length; i += 3) { const d = (b2[i] - reg2.anchors.dorsum_hump[0]) ** 2 + (b2[i + 1] - reg2.anchors.dorsum_hump[1]) ** 2 + (b2[i + 2] - reg2.anchors.dorsum_hump[2]) ** 2; if (d < bd) { bd = d; best = i / 3; } } return best; })();
  const got = (o3[hi * 3 + 2] - b2[hi * 3 + 2]) * 1000;
  const okScale = Math.abs(got + 3) < 0.05;
  if (!okScale) failed++;
  console.log(`${okScale ? '✓' : '✗'} Kemer −3 → kemer tepesi z: ${got.toFixed(3)} mm (beklenen −3)`);

  const inNose = new Set(R.nose_all.indices);
  let moved = 0;
  for (let i = 0; i < o3.length; i++) if (!inNose.has(Math.floor(i / 3)) && o3[i] !== b2[i]) moved++;
  if (moved) failed++;
  console.log(`${moved ? '✗' : '✓'} Kişiye göre kemer: burun dışında hareket eden ${moved}`);
}

// 2c) Uç geri alınınca alt sırt takip etmeli (ucun üstünde çentik yok)
{
  const A = regions.anchors, R = regions.regions;
  const reg = personalize(base, regions);
  const o = applyTools(base, reg, { tip_projection: -4 });
  check('Uç çıkıklığı −4 (kişiye göre) → tip z', mm(P(o, 'tip')[2] - P(base, 'tip')[2]), -4);
  // Sırt profilinde (uçun 3 mm üstünden köke) en keskin kırılma, araçtan önceki değeri aşmamalı
  const bend = (arr) => {
    const p = R.nose_midline.indices.map((j) => [arr[j * 3 + 1], arr[j * 3 + 2]])
      .filter(([y]) => y <= A.radix[1] && y >= A.tip[1] + 0.003).sort((a, b) => b[0] - a[0]);
    let m = 0;
    for (let i = 1; i < p.length - 1; i++) {
      const s1 = Math.atan2(p[i][1] - p[i - 1][1], p[i - 1][0] - p[i][0]);
      const s2 = Math.atan2(p[i + 1][1] - p[i][1], p[i][0] - p[i + 1][0]);
      m = Math.max(m, Math.abs(s2 - s1) * 180 / Math.PI);
    }
    return m;
  };
  const b0 = bend(base), b1 = bend(o);
  const ok = b1 <= b0 + 3;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} Uç −4 → sırtta en keskin kırılma ${b1.toFixed(0)}° (öncesi ${b0.toFixed(0)}°, eski küre bölgeyle ${bend(applyTools(base, regions, { tip_projection: -4 })).toFixed(0)}°)`);
  const inNose = new Set(R.nose_all.indices);
  let moved = 0;
  for (let i = 0; i < o.length; i++) if (!inNose.has(Math.floor(i / 3)) && o[i] !== base[i]) moved++;
  if (moved) failed++;
  console.log(`${moved ? '✗' : '✓'} Kişiye göre uç: burun dışında hareket eden ${moved}`);
}

// 2d) Uygulamadaki gibi (personalize + mesh üzerinde yumuşatma) ölçek kuralı: dayanak tam değer kadar
{
  const index = readGlbIndices(join(dir, 'model.glb'));
  const reg = personalize(base, regions, index);
  for (const [tool, val, anc, ax, sign] of [['tip_projection', 3, 'tip', 2, 1], ['radix', 2, 'radix', 2, 1],
    ['supratip', 1.5, 'supratip', 2, -1], ['tip_projection', -4, 'tip', 2, 1],
    ['columella_show', 2, 'columella', 1, -1], ['columella_show', -2, 'columella', 1, -1]]) {
    const o = applyTools(base, reg, { [tool]: val });
    check(`Yumuşatılmış ${tool} ${val} → ${anc}`, mm(P(o, anc)[ax] - P(base, anc)[ax]), sign * val);
  }
  const o = applyTools(base, reg, { length: 3 });
  const dy = regions.anchors.tip[1] - regions.anchors.radix[1], dz = regions.anchors.tip[2] - regions.anchors.radix[2], nn = Math.hypot(dy, dz);
  check('Yumuşatılmış uzunluk 3 → uç, kök→uç doğrultusunda', mm(((P(o, 'tip')[1] - P(base, 'tip')[1]) * dy + (P(o, 'tip')[2] - P(base, 'tip')[2]) * dz) / nn), 3);
  const inNose = new Set(regions.regions.nose_all.indices);
  let moved = 0;
  const all = applyTools(base, reg, Object.fromEntries(TOOLS.map((t) => [t.id, t.max])));
  for (let i = 0; i < all.length; i++) if (!inNose.has(Math.floor(i / 3)) && all[i] !== base[i]) moved++;
  if (moved) failed++;
  console.log(`${moved ? '✗' : '✓'} Yumuşatılmış bölgeler: burun dışında hareket eden ${moved}`);
}

// 3) Orijinal dizi değişmemeli
const copy = base.slice();
run({ dorsal_hump: -4, tip_rotation: 15 });
const same = copy.every((v, i) => v === base[i]);
if (!same) failed++;
console.log(`${same ? '✓' : '✗'} applyTools orijinal diziyi değiştirmiyor`);

console.log(failed ? `\n${failed} kontrol BAŞARISIZ` : '\nBütün kontroller geçti');
process.exit(failed ? 1 : 0);

// --- GLB'den ilk mesh'in POSITION dizisini okur (glTF 2.0, gömülü buffer) ---
function readGlbPositions(path) {
  const buf = readFileSync(path);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  const binStart = 20 + jsonLen + 8;
  const acc = gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION];
  const view = gltf.bufferViews[acc.bufferView];
  const start = binStart + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const ab = buf.buffer.slice(buf.byteOffset + start, buf.byteOffset + start + acc.count * 12);
  return new Float32Array(ab);
}

function readGlbIndices(path) {
  const buf = readFileSync(path);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  const ii = gltf.meshes[0].primitives[0].indices;
  if (ii === undefined) return null;
  const acc = gltf.accessors[ii];
  const view = gltf.bufferViews[acc.bufferView];
  const start = 20 + jsonLen + 8 + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const T = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array }[acc.componentType];
  return new T(buf.buffer.slice(buf.byteOffset + start, buf.byteOffset + start + acc.count * T.BYTES_PER_ELEMENT));
}
