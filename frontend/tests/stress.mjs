// Burun araçları stres testi: hangi değerlerde yüzey bozuluyor? Sahibi: C.
// Kullanım (frontend/ içinden):  node tests/stress.mjs                    → ../outputs/template
//                                node tests/stress.mjs ../outputs/<job_id> → gerçek kişinin modeli
// Model ve fotoğraf dışarı çıkmaz; yalnız sayı yazar.
//
// Her senaryoda araçlar uygulamadaki gibi (personalize + applyTools) çalışır, sonra yüzey ölçülür:
//   kırışma : komşu iki üçgen arasındaki açının araçtan sonra ne kadar sertleştiği (derece). Çentik, basamak, sırt.
//   ters    : yönü tersine dönen üçgen sayısı (yüzey kendi üstüne katlanmış).
//   gerilme : kenar uzunluğu oranı (sonra/önce) en büyük ve en küçük. Doku gerilir ya da ezilir.
//   sırt    : orta çizgi profilinde (uç üstünden köke) en keskin kırılma, araçtan önceki değere göre artış.
// Eşikler aşağıda; aşan senaryolar ✗ ile işaretlenir, en kötüler başta.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { TOOLS, applyTools, personalize } from '../src/tools/tools.js';

const LIMIT = { crease: 20, flips: 0, stretch: 1.6, squash: 0.6, ridge: 8 };

const dir = process.argv[2] ?? '../outputs/template';
const raw = JSON.parse(readFileSync(join(dir, 'regions.json'), 'utf8'));
const base = readGlbPositions(join(dir, 'model.glb'));
const faces0 = readGlbIndices(join(dir, 'model.glb'));
const ITERS = process.env.SMOOTH_ITERS !== undefined ? +process.env.SMOOTH_ITERS : undefined;
const opts = {};
if (ITERS !== undefined) opts.iters = ITERS;
if (process.env.SMOOTH_NAMES) opts.names = process.env.SMOOTH_NAMES.split(',');
const regions = personalize(base, raw, faces0, opts);
const R = regions.regions, A = regions.anchors;
const n = base.length / 3;

// --- Topoloji: UV dikişinde kopyalanan köşeler birleştirilir (aynı konum = aynı köşe) ---
const weld = new Int32Array(n);
{
  const map = new Map();
  for (let i = 0; i < n; i++) {
    const k = `${Math.round(base[i * 3] * 1e6)},${Math.round(base[i * 3 + 1] * 1e6)},${Math.round(base[i * 3 + 2] * 1e6)}`;
    if (!map.has(k)) map.set(k, map.size);
    weld[i] = map.get(k);
  }
}
const faces = faces0 ?? Array.from({ length: n }, (_, i) => i);
const nose = new Set(R.nose_all.indices);
// Yalnız burnun ve çevresinin üçgenleri (en az bir köşesi burunda)
const tris = [];
for (let t = 0; t < faces.length; t += 3) {
  const a = faces[t], b = faces[t + 1], c = faces[t + 2];
  if (nose.has(a) || nose.has(b) || nose.has(c)) tris.push([a, b, c]);
}
// Kenar → iki üçgen (birleşik köşelerle)
const edgeTris = new Map();
tris.forEach(([a, b, c], ti) => {
  for (const [p, q] of [[a, b], [b, c], [c, a]]) {
    const u = weld[p], v = weld[q];
    const k = u < v ? `${u}_${v}` : `${v}_${u}`;
    if (!edgeTris.has(k)) edgeTris.set(k, { p, q, t: [] });
    edgeTris.get(k).t.push(ti);
  }
});
const edges = [...edgeTris.values()];
const pairs = edges.filter((e) => e.t.length === 2);

const normal = (P, [a, b, c]) => {
  const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
  const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
};
const angle = (n1, n2) => Math.acos(Math.max(-1, Math.min(1, n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]))) * 180 / Math.PI;
const dist = (P, i, j) => Math.hypot(P[i * 3] - P[j * 3], P[i * 3 + 1] - P[j * 3 + 1], P[i * 3 + 2] - P[j * 3 + 2]);
const baseN = tris.map((t) => normal(base, t));
const baseDih = pairs.map((e) => angle(baseN[e.t[0]], baseN[e.t[1]]));

// Bir köşenin burundaki yeri (dayanaklara göre, insan diliyle)
const where = (i) => {
  const x = Math.abs(base[i * 3] - A.tip[0]) * 1000, y = base[i * 3 + 1] * 1000, z = base[i * 3 + 2] * 1000;
  const yt = A.tip[1] * 1000, ys = A.subnasale[1] * 1000, yr = A.radix[1] * 1000, zt = A.tip[2] * 1000;
  let s;
  if (y > yr - 4) s = 'kök';
  else if (y > yt + 9) s = x < 6 ? 'sırt' : 'sırt yanı';
  else if (y > yt + 2.5) s = x < 6 ? 'uç üstü' : 'uç üstü yanı';
  else if (y > yt - 4 && z > zt - 6) s = 'uç';
  else if (y > ys - 2) s = x < 4 ? 'kolumella' : x < 11 ? 'burun deliği / kanat kenarı' : 'kanat tabanı';
  else s = 'üst dudak geçişi';
  return `${s} (uçtan ${(y - yt) >= 0 ? '+' : ''}${(y - yt).toFixed(0)} mm, yanda ${x.toFixed(0)} mm)`;
};

function ridge(P) {
  const p = R.nose_midline.indices.map((j) => [P[j * 3 + 1], P[j * 3 + 2]])
    .filter(([y]) => y <= A.radix[1] && y >= A.tip[1] + 0.003).sort((a, b) => b[0] - a[0]);
  let m = 0;
  for (let i = 1; i < p.length - 1; i++) {
    const s1 = Math.atan2(p[i][1] - p[i - 1][1], p[i - 1][0] - p[i][0]);
    const s2 = Math.atan2(p[i + 1][1] - p[i][1], p[i][0] - p[i + 1][0]);
    m = Math.max(m, Math.abs(s2 - s1) * 180 / Math.PI);
  }
  return m;
}
const baseRidge = ridge(base);

function measure(values) {
  const P = applyTools(base, regions, values);
  let crease = 0, creaseAt = -1, flips = 0, stretch = 1, squash = 1, stretchAt = -1;
  const N = tris.map((t) => normal(P, t));
  tris.forEach((t, i) => {
    const d = baseN[i][0] * N[i][0] + baseN[i][1] * N[i][1] + baseN[i][2] * N[i][2];
    if (d < 0) flips++;
  });
  pairs.forEach((e, k) => {
    const inc = angle(N[e.t[0]], N[e.t[1]]) - baseDih[k];
    if (inc > crease) { crease = inc; creaseAt = e.p; }
  });
  for (const e of edges) {
    const r = dist(P, e.p, e.q) / (dist(base, e.p, e.q) || 1);
    if (r > stretch) { stretch = r; stretchAt = e.p; }
    if (r < squash) { squash = r; if (squash < LIMIT.squash) stretchAt = e.p; }
  }
  const rd = ridge(P) - baseRidge;
  const bad = crease > LIMIT.crease || flips > LIMIT.flips || stretch > LIMIT.stretch || squash < LIMIT.squash || rd > LIMIT.ridge;
  const worst = crease > LIMIT.crease ? creaseAt : stretchAt >= 0 ? stretchAt : creaseAt;
  return { crease, flips, stretch, squash, ridge: rd, bad, at: worst >= 0 ? where(worst) : '-' };
}

// Teşhis: DETAIL='{"tip_projection":-4}' → en çok sertleşen 6 kenar (önceki açı, artış, üçgen boyu, yer)
if (process.env.DETAIL) {
  const P = applyTools(base, regions, JSON.parse(process.env.DETAIL));
  const N = tris.map((t) => normal(P, t));
  const list = pairs.map((e, k) => ({ e, k, inc: angle(N[e.t[0]], N[e.t[1]]) - baseDih[k] })).sort((a, b) => b.inc - a.inc).slice(0, 6);
  for (const { e, k, inc } of list) {
    const len = dist(base, e.p, e.q) * 1000;
    const facing = (baseN[e.t[0]][2] + baseN[e.t[1]][2]) / 2;
    console.log(`artış ${inc.toFixed(0)}°  önceki açı ${baseDih[k].toFixed(0)}°  kenar ${len.toFixed(1)} mm  yüzey ${facing > 0.3 ? 'öne' : facing < -0.3 ? 'arkaya' : 'yana/aşağı'} bakıyor  ${where(e.p)}`);
  }
  process.exit(0);
}

// --- Senaryolar ---
const T = Object.fromEntries(TOOLS.map((t) => [t.id, t]));
const S = [];
for (const t of TOOLS) {
  S.push({ name: `${t.short} en az`, v: { [t.id]: t.min } });
  S.push({ name: `${t.short} en çok`, v: { [t.id]: t.max } });
}
const combos = {
  'Uç geri + yukarı': { tip_projection: -4, tip_rotation: 15 },
  'Uç geri + aşağı': { tip_projection: -4, tip_rotation: -15 },
  'Uç öne + yukarı': { tip_projection: 4, tip_rotation: 15 },
  'Kemer alınır + uç geri': { dorsal_hump: -4, tip_projection: -4 },
  'Kemer alınır + uç üstü derin': { dorsal_hump: -4, supratip: 2 },
  'Kemer alınır + kök alçalır': { dorsal_hump: -4, radix: -3 },
  'Kısalt + uç yukarı': { length: -5, tip_rotation: 15 },
  'Uzat + uç aşağı': { length: 5, tip_rotation: -15 },
  'Daraltma hepsi': { tip_width: -3, alar_base_width: -4, dorsum_width: -2, alar_flare: -2 },
  'Uç dar + uç geri': { tip_width: -3, tip_projection: -4 },
  'Kolumella + uç yukarı': { columella_show: 3, tip_rotation: 15 },
  'Eğrilik + daraltma': { deviation: 100, dorsum_width: -2, tip_width: -3 },
  'Tipik rinoplasti': { dorsal_hump: -3, tip_projection: -2, tip_rotation: 8, tip_width: -2, alar_base_width: -2, dorsum_width: -1.5 },
  'Hepsi en az': Object.fromEntries(TOOLS.map((t) => [t.id, t.min])),
  'Hepsi en çok': Object.fromEntries(TOOLS.map((t) => [t.id, t.max])),
};
for (const [name, v] of Object.entries(combos)) S.push({ name, v });
// Rastgele 150 kombinasyon (sabit tohum → her çalıştırmada aynı)
let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
for (let k = 0; k < 150; k++) {
  const v = {};
  for (const t of TOOLS) if (rnd() < 0.5) v[t.id] = Math.round((t.min + rnd() * (t.max - t.min)) / t.step) * t.step;
  S.push({ name: `rastgele ${k + 1}`, v, random: true });
}

const rows = S.map((s) => ({ ...s, ...measure(s.v) }));
const fmt = (r) => `${r.bad ? '✗' : '✓'} ${r.name.padEnd(30)} kırışma ${r.crease.toFixed(0).padStart(3)}°  ters ${String(r.flips).padStart(2)}  ` +
  `gerilme ${r.stretch.toFixed(2)}/${r.squash.toFixed(2)}  sırt +${Math.max(0, r.ridge).toFixed(0).padStart(2)}°  yer: ${r.at}`;
const valStr = (v) => Object.entries(v).map(([k, x]) => `${T[k].short} ${x > 0 ? '+' : ''}${+x.toFixed(2)}`).join(', ');

console.log(`Model: ${dir}   (eşikler: kırışma > ${LIMIT.crease}°, ters > ${LIMIT.flips}, gerilme > ${LIMIT.stretch} ya da < ${LIMIT.squash}, sırt > +${LIMIT.ridge}°)`);
console.log(`Burun üçgeni ${tris.length}; kemer ${regions.hump_mm ? regions.hump_mm.toFixed(1) + ' mm (kişiye göre)' : 'yok (şablon bölgesi)'}\n`);
console.log('— Tek araç, uç değerler —');
rows.slice(0, TOOLS.length * 2).forEach((r) => console.log(fmt(r)));
console.log('\n— Birbirini etkileyen araçlar —');
rows.filter((r) => !r.random && !r.name.includes(' en ')).forEach((r) => console.log(fmt(r)));
const rbad = rows.filter((r) => r.random && r.bad).sort((a, b) => b.crease - a.crease);
console.log(`\n— Rastgele 150 kombinasyon: ${rbad.length} tanesi eşiği aşıyor —`);
rbad.slice(0, 8).forEach((r) => console.log(fmt(r) + `\n    ${valStr(r.v)}`));

const failed = rows.filter((r) => r.bad).length;
const excess = rows.reduce((a, r) => a + Math.max(0, r.crease - LIMIT.crease), 0);
const flipsAll = rows.reduce((a, r) => a + r.flips, 0);
if (process.env.SUMMARY) { console.log(`ÖZET aşan ${failed}/${rows.length} kırışma_fazlası ${excess.toFixed(0)} ters ${flipsAll} en_kötü ${Math.max(...rows.map((r) => r.crease)).toFixed(0)}`); process.exit(0); }
console.log(`\n${failed ? `${failed} / ${rows.length} senaryo eşiği aşıyor` : `${rows.length} senaryonun hepsi eşik içinde`}`);

// --- GLB okuma ---
function glb(path) {
  const buf = readFileSync(path);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  return { buf, gltf, binStart: 20 + jsonLen + 8 };
}
function readGlbPositions(path) {
  const { buf, gltf, binStart } = glb(path);
  const acc = gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION];
  const view = gltf.bufferViews[acc.bufferView];
  const start = binStart + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  return new Float32Array(buf.buffer.slice(buf.byteOffset + start, buf.byteOffset + start + acc.count * 12));
}
function readGlbIndices(path) {
  const { buf, gltf, binStart } = glb(path);
  const ii = gltf.meshes[0].primitives[0].indices;
  if (ii === undefined) return null;
  const acc = gltf.accessors[ii];
  const view = gltf.bufferViews[acc.bufferView];
  const start = binStart + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const T = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array }[acc.componentType];
  const bytes = acc.count * T.BYTES_PER_ELEMENT;
  return new T(buf.buffer.slice(buf.byteOffset + start, buf.byteOffset + start + bytes));
}
