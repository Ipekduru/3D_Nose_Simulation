// Ekranları birbirine bağlar. Sahibi: C.
// Akış: 1) Fotoğraflar ekranı → model oluşunca 2) Düzenle ekranı (öncesi | sonrası + araç paneli) → 3) Dışa aktar.
import { reconstruct, getJSON } from './api.js';
import { createUpload } from './upload/upload.js';
import { createViewer, VIEWS, DIFF_MAX_MM, DIFF_STOPS } from './viewer/viewer.js';
import { TOOLS, applyTools, personalize } from './tools/tools.js';
import { state, setValue, undo, reset, setJob, onChange } from './state.js';
import { createCompare } from './compare/compare.js';
import { downloadEditsJSON, downloadGLB, downloadPafta } from './export/export.js';
import { icon } from './icons.js';

const $ = (id) => document.getElementById(id);
const narrow = () => window.matchMedia('(max-width: 700px)').matches;
const viewer = createViewer($('viewer'));
const compare = createCompare(viewer);
let basePositions = null;
let hasModel = false;

// ---------- Ekranlar ve adımlar ----------
function showScreen(name) {
  $('screen-upload').hidden = name !== 'upload';
  $('screen-editor').hidden = name !== 'editor';
  setStep(name === 'upload' ? 1 : Math.max(currentStep, 2));
}
let currentStep = 1;
function setStep(n) {
  currentStep = n;
  for (const b of $('steps').querySelectorAll('button')) {
    const step = Number(b.dataset.step);
    b.classList.toggle('done', step < n || (step === 1 && hasModel));
    b.disabled = step > 1 && !hasModel;
    if (step === n) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  }
}
$('steps').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled) return;
  const n = Number(b.dataset.step);
  if (n === 1) showScreen('upload');
  else { showScreen('editor'); setStep(n); if (n === 3) $('export').querySelector('button')?.focus(); }
});

// ---------- Fotoğraflar ----------
let timerId = null;
function startTimer() {
  const t0 = performance.now();
  $('progress').hidden = false;
  const tick = () => {
    const sec = ((performance.now() - t0) / 1000).toFixed(1).replace('.', ',');
    $('timer').textContent = `${sec} sn`;
    $('progress').querySelector('.progress-sub').textContent = `Geçen süre: ${sec} sn · genellikle 1 dakikadan kısa sürer`;
  };
  tick();
  timerId = setInterval(tick, 100);
}
function stopTimer() { clearInterval(timerId); $('progress').hidden = true; }

const upload = createUpload($('upload-panel'), async (files) => {
  $('status').textContent = 'Model oluşturuluyor…';
  upload.setBusy(true);
  startTimer();
  try {
    const job = await reconstruct(files);
    await showJob(job);
    $('status').textContent = `Model hazır: ${String(job.total_sec).replace('.', ',')} sn` + (job.warnings.length ? ' · ' + job.warnings.join(' ') : '');
  } catch (e) {
    $('status').textContent = e.status === 422
      ? 'Bazı fotoğraflar uygun değil. Kırmızı uyarılı olanları değiştir.'
      : 'Model oluşturulamadı. Lütfen tekrar dene.';
    if (e.status === 422) upload.showErrors(e.detail);
    console.error(e);
  } finally {
    stopTimer();
    upload.setBusy(false);
  }
});

async function showJob(job) {
  const regions = await getJSON(job.regions_url);
  await viewer.load(job.glb_url, regions.anchors);
  basePositions = viewer.getMesh()?.geometry.attributes.position.array.slice() ?? null;
  hasModel = true;
  const index = viewer.getMesh()?.geometry.index?.array ?? null;
  setJob(job, personalize(basePositions, regions, index));   // kemer ve uç kişiye göre, bölgeler yumuşatılmış
  showScreen('editor');
  jobId = job.job_id;
  cameras = await getJSON(job.cameras_url ?? `/api/files/${job.job_id}/cameras.json`).then((c) => c.views).catch(() => null);
  if (cameras && !Object.keys(cameras).length) cameras = null;
  $('compare-seg').querySelector('[data-mode="photo"]').hidden = !cameras;
  setCompare(narrow() ? 'curtain' : 'split');
  goView('front', 'right');
}

// ---------- Fotoğrafla: model fotoğrafın çekildiği açıdan, perdeyle fotoğrafın üstünde ----------
let jobId = null, cameras = null;
async function showPhotoView(id) {
  if (!cameras) return;
  const use = cameras[id] ? id : (cameras.front ? 'front' : Object.keys(cameras)[0]);
  await viewer.setPhotoView(cameras[use], `/api/files/${jobId}/${cameras[use].photo}`);
  $('photo-note').textContent = use === id ? '' : 'Bu açıdan fotoğraf yok; ön fotoğraf gösteriliyor.';
}

// ---------- Karşılaştırma: yan yana · perde · yalnız sonrası ----------
const COMPARE = [['split', 'Yan yana'], ['curtain', 'Perde'], ['single', 'Yalnız sonrası'], ['photo', 'Fotoğrafla']];
const stage = document.querySelector('.stage');
$('compare-seg').innerHTML = COMPARE.map(([id, l]) => `<button type="button" data-mode="${id}" aria-pressed="false">${l}</button>`).join('');
$('compare-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setCompare(b.dataset.mode); });

// ---------- Fark haritası (F16): sonrası modeli öncesine göre kaç mm oynadıysa o renkte ----------
$('diff-seg').innerHTML = '<button type="button" id="diff-toggle" aria-pressed="false" title="Sonrası modelini öncesine göre kaç mm değiştiyse o renkte gösterir">Fark haritası</button>';
$('diff-legend').innerHTML = `<b>Fark (mm)</b><span class="diff-bar" style="background:linear-gradient(90deg, ${DIFF_STOPS.map(([t, c]) => `${c} ${t * 100}%`).join(', ')})"></span>
  <span class="diff-ticks">${[0, 1, 2, 3, DIFF_MAX_MM].map((v) => `<span>${v === DIFF_MAX_MM ? `${v}+` : v}</span>`).join('')}</span>`;
$('diff-toggle').addEventListener('click', () => {
  const on = $('diff-toggle').getAttribute('aria-pressed') !== 'true';
  $('diff-toggle').setAttribute('aria-pressed', String(on));
  $('diff-legend').hidden = !on;
  viewer.setDiff(on);
});

let curtainX = 0.5;
function setCompare(m) {
  stage.dataset.mode = m;
  for (const b of $('compare-seg').children) b.setAttribute('aria-pressed', String(b.dataset.mode === m));
  const isPhoto = m === 'photo';
  if (m === 'split') compare.sideBySide();
  else if (m === 'curtain') compare.curtain(curtainX);
  else if (isPhoto) { viewer.setMode('photo'); viewer.setCurtain(curtainX); showPhotoView(toViewId(viewKind, viewSide)); }
  else compare.off();
  document.querySelector('.pill-before').textContent = isPhoto ? 'fotoğraf' : 'öncesi';
  document.querySelector('.pill-after').textContent = isPhoto ? 'model' : 'sonrası';
  $('photo-note').textContent = '';
  document.querySelector('.stage-hint').hidden = isPhoto;
  document.querySelector('.curtain-handle').hidden = m !== 'curtain' && !isPhoto;
  placeHandle();
}
function placeHandle() {
  const h = document.querySelector('.curtain-handle');
  h.style.left = `${curtainX * 100}%`;
  h.setAttribute('aria-valuenow', String(Math.round(curtainX * 100)));
}
{
  const h = document.querySelector('.curtain-handle');
  const move = (clientX) => {
    const r = $('viewer').getBoundingClientRect();
    curtainX = Math.min(0.95, Math.max(0.05, (clientX - r.left) / r.width));
    compare.setCurtain(curtainX);
    placeHandle();
  };
  h.addEventListener('pointerdown', (e) => { e.preventDefault(); h.setPointerCapture(e.pointerId); h.classList.add('dragging'); });
  h.addEventListener('pointermove', (e) => { if (h.hasPointerCapture(e.pointerId)) move(e.clientX); });
  h.addEventListener('pointerup', (e) => { h.releasePointerCapture(e.pointerId); h.classList.remove('dragging'); });
  h.addEventListener('keydown', (e) => {
    const d = { ArrowLeft: -0.05, ArrowRight: 0.05 }[e.key];
    if (!d) return;
    e.preventDefault();
    curtainX = Math.min(0.95, Math.max(0.05, curtainX + d));
    compare.setCurtain(curtainX);
    placeHandle();
  });
}

// ---------- Referans görünüm: Profil · Çapraz · Ön · Alt  +  Sağ / Sol ----------
const VIEW_KINDS = [['profile', 'Profil'], ['oblique', 'Çapraz'], ['front', 'Ön'], ['bottom', 'Alt']];
const toViewId = (kind, side) => ({ profile: `${side}90`, oblique: `${side}45`, front: 'front', bottom: 'bottom' }[kind]);
const fromViewId = (id) => (id === 'front' || id === 'bottom' ? [id, null]
  : [id.endsWith('90') ? 'profile' : 'oblique', id.startsWith('left') ? 'left' : 'right']);
let viewKind = 'front', viewSide = 'right';
$('view-seg').innerHTML = VIEW_KINDS.map(([k, l]) => `<button type="button" data-kind="${k}" aria-pressed="false">${l}</button>`).join('');
$('side-seg').innerHTML = '<button type="button" data-side="right" aria-pressed="true" title="Başın sağa döndüğü görünüm">Sağ</button><button type="button" data-side="left" aria-pressed="false" title="Başın sola döndüğü görünüm">Sol</button>';
$('view-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) goView(b.dataset.kind, viewSide); });
$('side-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b && !b.disabled) goView(viewKind, b.dataset.side); });
function goView(kindOrId, side = viewSide) {
  let kind = kindOrId;
  if (!VIEW_KINDS.some(([k]) => k === kindOrId)) [kind, side] = fromViewId(kindOrId);   // TOOLS.view gibi bir id geldi
  viewKind = kind; viewSide = side ?? viewSide;
  viewer.setView(toViewId(viewKind, viewSide));
  if (stage.dataset.mode === 'photo') showPhotoView(toViewId(viewKind, viewSide));
  for (const b of $('view-seg').children) b.setAttribute('aria-pressed', String(b.dataset.kind === viewKind));
  const sided = viewKind === 'profile' || viewKind === 'oblique';
  for (const b of $('side-seg').children) {
    b.disabled = !sided;
    b.setAttribute('aria-pressed', String(sided && b.dataset.side === viewSide));
  }
}

// ---------- Araçlar: Temel / Ek sekmeleri, iki sütunlu kartlar ----------
const decimals = (t) => (t.step < 1 ? 1 : 0);
function fmtVal(v, t) {
  const s = Math.abs(v).toFixed(decimals(t)).replace('.', ',');
  const sign = v > 0 ? '+' : v < 0 ? '−' : '';
  if (t.unit === '%') return `%${s}`;
  return t.unit === '°' ? `${sign}${s}°` : `${sign}${s} mm`;
}
const pct = (v, t) => ((v - t.min) / (t.max - t.min)) * 100;

const GROUPS = [['temel', 'Temel araçlar'], ['ek', 'Ek araçlar']];
$('tool-tabs').innerHTML = GROUPS.map(([g, l]) => `
  <button type="button" role="tab" id="tab-${g}" aria-controls="tools-${g}" aria-selected="${g === 'temel'}">
    ${l} <span class="count" data-count="${g}">${TOOLS.filter((t) => t.level === g).length}</span>
  </button>`).join('');
$('tool-tabs').addEventListener('click', (e) => { const b = e.target.closest('[role=tab]'); if (b) setTab(b.id.slice(4)); });
$('tool-tabs').addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  const next = $('tab-temel').getAttribute('aria-selected') === 'true' ? 'ek' : 'temel';
  setTab(next); $(`tab-${next}`).focus();
});
function setTab(g) {
  for (const [k] of GROUPS) {
    $(`tab-${k}`).setAttribute('aria-selected', String(k === g));
    $(`tab-${k}`).tabIndex = k === g ? 0 : -1;
    $(`tools-${k}`).hidden = k !== g;
  }
}
setTab('temel');

for (const t of TOOLS) {
  const div = document.createElement('div');
  div.className = 'tool';
  div.innerHTML = `
    <div class="tool-head">
      <label for="tool-${t.id}" class="tool-name">${t.short}</label>
      <button type="button" class="val" title="Bu aracı sıfırla" aria-label="${t.label}: sıfırla"></button>
    </div>
    <input id="tool-${t.id}" type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="0" aria-describedby="desc-${t.id}" />
    <p class="tool-desc" id="desc-${t.id}">${t.desc}</p>`;
  const input = div.querySelector('input');
  const focusTool = () => { goView(t.view); showRegion(t); };
  input.addEventListener('pointerdown', focusTool);                 // F7: araca göre kamera + bölge vurgusu
  input.addEventListener('keydown', (e) => { if (e.key.startsWith('Arrow') || e.key === 'Home' || e.key === 'End') focusTool(); });
  div.addEventListener('pointerenter', () => showRegion(t));
  div.addEventListener('pointerleave', () => showRegion(null));
  input.addEventListener('focus', () => showRegion(t));
  input.addEventListener('blur', () => showRegion(null));
  input.addEventListener('change', () => setValue(t.id, Number(input.value)));
  input.addEventListener('input', () => {   // sürüklerken anlık önizleme (geçmişe yazılmaz)
    paint(t, Number(input.value));
    redraw({ ...state.values, [t.id]: Number(input.value) });
  });
  div.querySelector('.val').addEventListener('click', () => setValue(t.id, 0));
  t.el = div;
  $(`tools-${t.level}`).appendChild(div);
  paint(t, 0);
}

function showRegion(t) {
  viewer.highlight(t && state.regions ? state.regions.regions[t.region] : null);
}

// Kaydırıcı: sıfırdan değere kadar olan kısım ana renkle dolar
function paint(t, v) {
  const input = t.el.querySelector('input');
  input.style.setProperty('--a', `${Math.max(pct(Math.min(0, v), t), 0)}%`);
  input.style.setProperty('--b', `${Math.min(pct(Math.max(0, v), t), 100)}%`);
  input.style.setProperty('--z', `${pct(0, t)}%`);
  input.setAttribute('aria-valuetext', fmtVal(v, t));
  const val = t.el.querySelector('.val');
  val.textContent = fmtVal(v, t);
  t.el.classList.toggle('changed', v !== 0);
}

// Değişiklik özeti + sekmelerde değişen araç sayısı
function renderSummary(values) {
  const changed = TOOLS.filter((t) => values[t.id] !== 0);
  for (const [g] of GROUPS) {
    const n = changed.filter((t) => t.level === g).length;
    const c = document.querySelector(`[data-count="${g}"]`);
    c.innerHTML = n ? `${n}<span class="cw"> değişti</span>` : String(TOOLS.filter((t) => t.level === g).length);
    c.classList.toggle('on', n > 0);
  }
  $('summary').innerHTML = changed.length
    ? `<b>${changed.length} değişiklik</b><ul>${changed.map((t) => `<li><span>${t.short}</span>${fmtVal(values[t.id], t)}</li>`).join('')}</ul>`
    : '<b>Henüz değişiklik yok.</b> Bir kaydırıcıyı oynat; araca dokununca etkilediği bölge modelde renklenir ve kamera en iyi açıya döner.';
}

// ---------- Geri al / sıfırla (F11) · Dışa aktar (F12) ----------
$('undo').innerHTML = `${icon('undo')}Geri al`;
$('reset').innerHTML = `${icon('reset')}Sıfırla`;
$('undo').addEventListener('click', undo);
$('reset').addEventListener('click', reset);
$('export').innerHTML = `
  <button type="button" id="dl-json">${icon('download')}Değişiklikler</button>
  <button type="button" id="dl-pafta" title="6 görünümün öncesi / sonrası, tek sayfada PNG">${icon('download')}Pafta (PNG)</button>
  <button type="button" id="dl-glb" class="primary-sm">${icon('download')}Model (GLB)</button>`;
$('dl-glb').addEventListener('click', () => { downloadGLB(state); setStep(3); });
$('dl-json').addEventListener('click', () => { downloadEditsJSON(state); setStep(3); });
$('dl-pafta').addEventListener('click', () => {
  const changes = TOOLS.filter((t) => state.values[t.id] !== 0).map((t) => `${t.label}: ${fmtVal(state.values[t.id], t)}`);
  const labels = Object.fromEntries(Object.entries(VIEWS).map(([k, v]) => [k, v.label]));
  downloadPafta(viewer, state, changes, labels);
  setStep(3);
});

onChange((s) => {
  for (const t of TOOLS) {
    t.el.querySelector('input').value = s.values[t.id];
    paint(t, s.values[t.id]);
  }
  $('undo').disabled = s.history.length === 0;
  $('reset').disabled = TOOLS.every((t) => s.values[t.id] === 0);
  renderSummary(s.values);
  redraw(s.values);
});

function redraw(values) {
  const mesh = viewer.getMesh();
  if (!mesh || !basePositions || !state.regions) return;
  mesh.geometry.attributes.position.array.set(applyTools(basePositions, state.regions, values));
  mesh.geometry.attributes.position.needsUpdate = true;
  viewer.refreshNormals();   // dikişte çizgi bırakmayan yumuşak normaller
}

// ---------- Başlangıç ----------
renderSummary(state.values);
$('undo').disabled = true;
$('reset').disabled = true;
setStep(1);

// Geliştirme kısayolu: http://localhost:5173/?job=template → outputs/template/ (scripts.build_regions --glb)
const devJob = new URLSearchParams(location.search).get('job');
if (devJob) {
  showJob({ job_id: devJob, mode: 'dev', glb_url: `/api/files/${devJob}/model.glb`, regions_url: `/api/files/${devJob}/regions.json`, warnings: [] })
    .then(() => { $('status').textContent = `Geliştirme modeli: ${devJob}`; })
    .catch((e) => { $('status').textContent = `outputs/${devJob}/ açılamadı`; console.error(e); });
}
