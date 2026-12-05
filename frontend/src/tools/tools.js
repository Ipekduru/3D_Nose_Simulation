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

// Kemer kişiye göre (personalize): build_regions.py ile aynı yanal geçiş
const HUMP_MIN_MM = 0.5;          // bundan küçük kemer yok sayılır → şablondaki genel sırt bölgesi
const HUMP_SMOOTH_MM = 2.5;       // profil yumuşatma (Gauss σ)
const HUMP_TAPER_MM = 3.0;        // kök ve uç üstü uçlarında sıfıra iniş
const DORSUM_CORE_X = 4.0, DORSUM_EDGE_X = 9.0;
// Uç hareketi: build_regions.py'deki uç bölgesi, ama geçişi sırt boyunca (uçtan köke doğru) uzatılmış
const TIP_CORE_R = 8.5, TIP_EDGE_R = 15.0;
const TIP_UP_STRETCH = 2.5;
const TIP_BACK_STRETCH = 1.5;   // uçun arkasına (kanatlara doğru) geçiş bu kat uzun
const TIP_SIDE_STRETCH = 1.5;   // yanlara doğru
// Kolumella (build_regions ile aynı nokta; geçiş çalışma anında). Stres testiyle seçildi:
// + (aşağı iner) geniş geçiş ister; − (yukarı çekilir) dar ister, yoksa burun deliği kenarı içeri ezilir.
const COL_DOWN = { core: 2.0, edge: 12.0, coreX: 3.0, edgeX: 9.0 };   // şablon: 27° → 13°
const COL_UP = { core: 2.0, edge: 9.0, coreX: 2.0, edgeX: 5.0 };      // şablon: 23° → 22°

const smoothstep = (e0, e1, x) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};
const lerpTable = (xs, ys, x) => {   // xs artan; uçlarda sabit
  if (x <= xs[0]) return ys[0];
  for (let k = 1; k < xs.length; k++) {
    if (x <= xs[k]) return xs[k] === xs[k - 1] ? ys[k] : ys[k - 1] + ((x - xs[k - 1]) * (ys[k] - ys[k - 1])) / (xs[k] - xs[k - 1]);
  }
  return ys[ys.length - 1];
};

/**
 * Kemer aracını kişinin kendi burnuna uyarlar. Model yüklenince BİR KEZ çağrılır, sonucu applyTools'a verilir.
 * Şablondaki sırt bölgesi kemeri her burunda aynı yerde (kök→uç %40) arar; kemeri daha aşağıda olan
 * kişide sırtın üstü çöker, asıl kemer kalır → profil dalgalanır. Burada:
 *  1. Orta çizgi profili kökten uç üstüne çekilen doğruyla karşılaştırılır; doğrunun önünde kalan kısım kemerdir.
 *  2. Kemer − yönde önce bu fazlalık oranında alınır (kemer en yüksek yerinde tam değer kadar, doğru üstünde 0)
 *     → profil düzleşir. Değer kemerden büyükse kalanı kemerin tepesine ortalanmış yumuşak çukurla iner.
 * Kemer HUMP_MIN_MM'den küçükse (düz sırt, şablon) regions aynen döner.
 * @returns regions kopyası: regions.dorsum (kemere ortalanmış), regions.dorsum_straighten, hump_mm, anchors.dorsum_hump
 */
export function personalize(base, regions, index = null, opts = {}) {
  const r = personalizeHump(base, personalizeColumella(base, personalizeLength(base, personalizeTip(base, regions))));
  return index ? smoothRegions(base, index, r, opts) : r;
}

// Bölge ağırlığı yumuşatma: mesh üzerinde kaç adım (her adım ~1 kenar, ~3 mm) ve hangi bölgeler
// Stres testiyle seçildi: 3 adım en iyisi (6 ve 10 geçişi fazla yayıyor). Genişlik araçları ve uzunluk
// dışarıda: burun deliğinin iç ve dış yüzeyi ağda komşu, yumuşatınca ağırlık deliğin içine sızıp kırışıyor.
const SMOOTH_ITERS = 3;
const SMOOTH_REGIONS = ['tip', 'tip_move', 'columella', 'columella_up', 'supratip', 'radix'];

/**
 * Bölge ağırlıklarını burun yüzeyinde yumuşatır. Şablondaki bölgeler mesafe eşikleriyle (smoothstep) kurulu;
 * kaba ağda (sırtta köşeler 3–4 mm arayla) geçişler dar kalıyor, hareket eden kısımla komşusu arasında
 * kırışık/çentik oluşuyordu (tests/stress.mjs). Burada:
 *  - UV dikişindeki kopya köşeler tek köşe sayılır (aynı konum),
 *  - ağırlığı 1 olan çekirdek sabit kalır (dayanak yine tam değer kadar oynar: ölçek kuralı),
 *  - geri kalanı komşu ortalamasına doğru SMOOTH_ITERS adım yumuşatılır (geçiş genişler ve düzleşir),
 *  - sonuç nose_all ağırlığıyla sınırlanır (burnun dışı yine hiç oynamaz).
 * @param index  üçgen köşe indeksleri (GLB sırası)
 */
export function smoothRegions(base, index, regions, { iters = SMOOTH_ITERS, names = SMOOTH_REGIONS } = {}) {
  const R = regions?.regions;
  if (!R?.nose_all || !index?.length || iters <= 0) return regions;
  const n = base.length / 3;
  const map = new Map(), weld = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const k = `${Math.round(base[i * 3] * 1e6)},${Math.round(base[i * 3 + 1] * 1e6)},${Math.round(base[i * 3 + 2] * 1e6)}`;
    if (!map.has(k)) map.set(k, map.size);
    weld[i] = map.get(k);
  }
  const m = map.size;
  const cap = new Float32Array(m);
  R.nose_all.indices.forEach((j, k) => { cap[weld[j]] = Math.max(cap[weld[j]], R.nose_all.weights[k]); });
  // Komşuluk yalnız burun ve bir halka çevresi için (hız)
  const nbr = Array.from({ length: m }, () => new Set());
  for (let t = 0; t < index.length; t += 3) {
    const a = weld[index[t]], b = weld[index[t + 1]], c = weld[index[t + 2]];
    if (!cap[a] && !cap[b] && !cap[c]) continue;
    nbr[a].add(b).add(c); nbr[b].add(a).add(c); nbr[c].add(a).add(b);
  }
  const live = [];
  for (let v = 0; v < m; v++) if (cap[v] > 0) live.push(v);
  const out = { ...R };
  for (const name of names) {
    const reg = R[name];
    if (!reg) continue;
    let w = new Float32Array(m);
    reg.indices.forEach((j, k) => { w[weld[j]] = Math.max(w[weld[j]], reg.weights[k]); });
    const pin = w.map((x) => (x >= 0.999 ? 1 : 0));
    for (let it = 0; it < iters; it++) {
      const nw = w.slice();
      for (const v of live) {
        if (pin[v]) continue;
        let s = 0;
        for (const u of nbr[v]) s += w[u];
        nw[v] = 0.5 * w[v] + 0.5 * (nbr[v].size ? s / nbr[v].size : w[v]);
      }
      w = nw;
    }
    const sm = { indices: [], weights: [] };
    for (let i = 0; i < n; i++) {
      const x = Math.min(w[weld[i]], cap[weld[i]]);
      if (x > 1e-4) { sm.indices.push(i); sm.weights.push(x); }
    }
    out[name] = sm;
  }
  return { ...regions, regions: out };
}

/**
 * Uç çıkıklığı ve kalkıklığı için uç bölgesi. Şablondaki uç bölgesi küre biçiminde (15 mm): uç 4 mm geri
 * alınınca hemen üstündeki uç üstü ve alt sırt yerinde kalıyor, ucun üstünde çentik oluşuyordu
 * (cerrahide "polly beak"). Burada çekirdek aynı, ama geçiş sırt doğrultusunda TIP_UP_STRETCH kat uzun:
 * uç hareket edince alt sırt azalarak takip eder. Uç köşesinde ağırlık 1 (ölçek kuralı).
 */
function personalizeTip(base, regions) {
  const A = regions?.anchors, R = regions?.regions;
  if (!base || !A?.tip || !A?.radix || !R?.nose_all) return regions;
  const t = A.tip;
  let ux = A.radix[0] - t[0], uy = A.radix[1] - t[1], uz = A.radix[2] - t[2];
  const L = Math.hypot(ux, uy, uz);
  if (!L) return regions;
  ux /= L; uy /= L; uz /= L;
  const core = TIP_CORE_R * MM, out = { indices: [], weights: [] };
  const all = R.nose_all;
  for (let k = 0; k < all.indices.length; k++) {
    const j = all.indices[k];
    const dx = base[j * 3] - t[0], dy = base[j * 3 + 1] - t[1], dz = base[j * 3 + 2] - t[2];
    const a = dx * ux + dy * uy + dz * uz;                       // sırt doğrultusunda (köke doğru +)
    const px = dx - a * ux, py = dy - a * uy, pz = dz - a * uz;
    const perp = Math.hypot(px / TIP_SIDE_STRETCH, py, pz < 0 ? pz / TIP_BACK_STRETCH : pz);
    const along = a > core ? core + (a - core) / TIP_UP_STRETCH : a;
    const r = Math.hypot(perp, along) / MM;
    const w = all.weights[k] * (1 - smoothstep(TIP_CORE_R, TIP_EDGE_R, r));
    if (w > 1e-4) { out.indices.push(j); out.weights.push(w); }
  }
  return { ...regions, regions: { ...R, tip_move: out } };
}

/** Kolumella bölgeleri (aşağı / yukarı): dayanaktan uzaklık (çekirdekte 1) × orta çizgiden yanal geçiş. */
function personalizeColumella(base, regions) {
  const A = regions?.anchors, R = regions?.regions;
  if (!base || !A?.columella || !A?.tip || !R?.nose_all) return regions;
  const c = A.columella, cx = A.tip[0], all = R.nose_all;
  const build = (q) => {
    const out = { indices: [], weights: [] };
    for (let k = 0; k < all.indices.length; k++) {
      const j = all.indices[k];
      const x = base[j * 3], y = base[j * 3 + 1], z = base[j * 3 + 2];
      const r = Math.hypot(x - c[0], y - c[1], z - c[2]) / MM;
      const w = all.weights[k] * (1 - smoothstep(q.core, q.edge, r)) * (1 - smoothstep(q.coreX, q.edgeX, Math.abs(x - cx) / MM));
      if (w > 1e-4) { out.indices.push(j); out.weights.push(w); }
    }
    return out;
  };
  return { ...regions, regions: { ...R, columella: build(COL_DOWN), columella_up: build(COL_UP) } };
}

// Uzunluk: kökten uca doğru artan pay × kanat tabanı ve burun altından uzaklık (sabit noktalar)
const LEN_FIX_NEAR = 0.0, LEN_FIX_FAR = 24.0;   // mm: sabit noktaya bu kadar yakın 0, bu kadar uzak 1

/**
 * Uzunluk bölgesi. Şablondaki bölge kanat tabanını yanal ve derinlik eşikleriyle sabit tutuyordu; kanat
 * kenarıyla uç arasında basamak/kırışık oluşuyordu (stres testi: uzunluk ±5 → ~42°). Burada iki pürüzsüz
 * çarpan: (1) kökten uca doğrultuda 0 → 1, (2) iki kanat tabanı ve burun altı (subnasale) noktasından uzaklıkla
 * 0 → 1. Burun ucu ve onunla gelen loblar birlikte hareket eder, kanat tabanı ve dudak yerinde kalır.
 */
function personalizeLength(base, regions) {
  const A = regions?.anchors, R = regions?.regions;
  if (!base || !A?.tip || !A?.radix || !A?.alar_l || !A?.alar_r || !A?.subnasale || !R?.nose_all) return regions;
  const t = A.tip, r0 = A.radix;
  const ux = t[0] - r0[0], uy = t[1] - r0[1], uz = t[2] - r0[2];
  const L2 = ux * ux + uy * uy + uz * uz;
  if (!L2) return regions;
  const fixed = [A.alar_l, A.alar_r, A.subnasale];
  const keepAt = (x, y, z) => {
    let d = Infinity;
    for (const f of fixed) d = Math.min(d, Math.hypot(x - f[0], y - f[1], z - f[2]));
    return smoothstep(LEN_FIX_NEAR * MM, LEN_FIX_FAR * MM, d);
  };
  const tipKeep = keepAt(t[0], t[1], t[2]);   // uçta ağırlık 1 olsun diye bölünür (ölçek kuralı)
  if (!tipKeep) return regions;
  const out = { indices: [], weights: [] }, all = R.nose_all;
  for (let k = 0; k < all.indices.length; k++) {
    const j = all.indices[k];
    const x = base[j * 3], y = base[j * 3 + 1], z = base[j * 3 + 2];
    const along = Math.min(1, Math.max(0, ((x - r0[0]) * ux + (y - r0[1]) * uy + (z - r0[2]) * uz) / L2));
    const keep = Math.min(1, keepAt(x, y, z) / tipKeep);
    const w = all.weights[k] * smoothstep(0, 1, along) * keep;
    if (w > 1e-4) { out.indices.push(j); out.weights.push(w); }
  }
  return { ...regions, regions: { ...R, length: out } };
}

function personalizeHump(base, regions) {
  const A = regions?.anchors, R = regions?.regions;
  if (!base || !A?.radix || !A?.supratip || !A?.tip || !R?.nose_midline || !R?.nose_all) return regions;
  const yr = A.radix[1], ys = A.supratip[1], yt = A.tip[1];
  if (!(yr > ys && ys > yt)) return regions;

  const mid = R.nose_midline.indices.map((j) => [base[j * 3 + 1], base[j * 3 + 2]]).sort((a, b) => a[0] - b[0]);
  const zAt = (y) => lerpTable(mid.map((p) => p[0]), mid.map((p) => p[1]), y);
  const zr = zAt(yr), zs = zAt(ys);

  // 1) Doğrunun önündeki fazlalık, 0,25 mm adımla; sonra Gauss ile yumuşatılır
  const N = Math.max(8, Math.ceil((yr - ys) / (0.25 * MM)));
  const dy = (yr - ys) / N;
  const yy = [], ex = [];
  for (let i = 0; i <= N; i++) {
    const y = ys + i * dy;
    yy.push(y);
    ex.push(Math.max(0, zAt(y) - (zs + ((zr - zs) * (y - ys)) / (yr - ys))));
  }
  const sig = HUMP_SMOOTH_MM * MM, K = Math.ceil((3 * sig) / dy);
  const taper = (y) => smoothstep(ys, ys + HUMP_TAPER_MM * MM, y) * smoothstep(yr, yr - HUMP_TAPER_MM * MM, y);
  const es = ex.map((_, i) => {
    let s = 0, ws = 0;
    for (let k = -K; k <= K; k++) {
      const j = i + k;
      if (j < 0 || j > N) continue;
      const w = Math.exp(-0.5 * ((k * dy) / sig) ** 2);
      s += w * ex[j]; ws += w;
    }
    return (s / ws) * taper(yy[i]);
  });
  let im = 0;
  for (let i = 1; i <= N; i++) if (es[i] > es[im]) im = i;
  const emax = es[im];                                   // şekil: yumuşatılmış profilin tepesi = 1
  const hmax = Math.max(...ex.map((e, i) => e * taper(yy[i])));   // miktar: ölçülen gerçek kemer yüksekliği
  if (hmax < HUMP_MIN_MM * MM) return regions;

  const yh = yy[im];
  const straight = (y) => (y <= ys || y >= yr ? 0 : lerpTable(yy, es, y) / emax);
  const bell = (y) => (y >= yh ? smoothstep(yr, yh, y) : 1 - smoothstep(yh, yt + 4 * MM, y));

  // 2) Köşe ağırlıkları: nose_all × yanal geçiş × boyuna profil
  const st = { indices: [], weights: [] }, dor = { indices: [], weights: [] };
  const all = R.nose_all, cx = A.tip[0];
  for (let k = 0; k < all.indices.length; k++) {
    const j = all.indices[k];
    const x = base[j * 3], y = base[j * 3 + 1];
    const lat = 1 - smoothstep(DORSUM_CORE_X * MM, DORSUM_EDGE_X * MM, Math.abs(x - cx));
    const w0 = all.weights[k] * lat;
    if (w0 <= 0) continue;
    const a = w0 * straight(y), b = w0 * bell(y);
    if (a > 1e-4) { st.indices.push(j); st.weights.push(a); }
    if (b > 1e-4) { dor.indices.push(j); dor.weights.push(b); }
  }
  // Kemerin tepesindeki orta çizgi köşesi (ölçek kuralının dayanağı)
  let best = R.nose_midline.indices[0], bd = Infinity;
  for (const j of R.nose_midline.indices) {
    const d = Math.abs(base[j * 3 + 1] - yh);
    if (d < bd) { bd = d; best = j; }
  }
  return {
    ...regions,
    hump_mm: hmax / MM,
    anchors: { ...A, dorsum_hump: [base[best * 3], base[best * 3 + 1], base[best * 3 + 2]] },
    regions: { ...R, dorsum: dor, dorsum_straighten: st },
  };
}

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
  // Kemer. − : önce kişinin kemeri düzleşir (personalize), kalan değer yumuşak çukurla iner. + : kemer artar
  const hump = values.dorsal_hump;
  const hmm = regions.hump_mm ?? 0;
  if (hump < 0 && hmm > 0 && R.dorsum_straighten) {
    const a = Math.min(-hump, hmm);
    shiftZ('dorsum_straighten', -a);
    shiftZ('dorsum', hump + a);
  } else {
    shiftZ('dorsum', hump);
  }
  shiftZ('supratip', values.supratip && -values.supratip);   // + : çukur derinleşir (geri)
  shiftZ(R.tip_move ? 'tip_move' : 'tip', values.tip_projection);   // + : uç öne çıkar (alt sırt yumuşakça takip eder)

  // Kolumella: + : aşağı iner, profilde daha çok görünür
  const col = values.columella_show;
  if (col && R.columella) {
    const d = col * MM;
    const reg = col < 0 && R.columella_up ? R.columella_up : R.columella;   // yukarı çekerken dar bölge
    for (let k = 0; k < reg.indices.length; k++) out[reg.indices[k] * 3 + 1] -= d * reg.weights[k];
  }

  // Kalkıklık: uç bölgesi subnasale çevresinde x ekseninde döner. + : uç yukarı kalkar.
  const rot = values.tip_rotation;
  if (rot && R.tip && A.subnasale) {
    const [, py, pz] = A.subnasale;
    const reg = R.tip_move ?? R.tip;   // uç çıkıklığıyla aynı: uç üstü ve alt sırt yumuşakça takip eder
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
