// Ekranları birbirine bağlar. Sahibi: C.
import { reconstruct, getJSON } from './api.js';
import { createUpload } from './upload/upload.js';
import { createViewer, VIEWS } from './viewer/viewer.js';
import { TOOLS, applyTools } from './tools/tools.js';
import { state, setValue, undo, reset, setJob, onChange } from './state.js';
import { createCompare } from './compare/compare.js';
import { downloadEditsJSON, downloadGLB } from './export/export.js';

const $ = (id) => document.getElementById(id);
const viewer = createViewer($('viewer'));
const compare = createCompare(viewer);
let basePositions = null;

// Görüntüleyici üstündeki katman: boş durum, ilerleme, hata (rapor 7.1, 7.4)
function overlay(kind, title = '', sub = '') {
  const o = $('overlay');
  o.hidden = kind === 'none';
  o.dataset.kind = kind;
  o.querySelector('.spinner').hidden = kind !== 'busy';
  o.querySelector('.bar').hidden = kind !== 'busy';
  o.querySelector('.overlay-title').textContent = title;
  o.querySelector('.overlay-sub').textContent = sub;
}

// Geçen süre (F18, rapor 7.1): başlıkta ve ilerleme katmanında
let timerId = null;
function startTimer() {
  const t0 = performance.now();
  const tick = () => {
    const sec = ((performance.now() - t0) / 1000).toFixed(1).replace('.', ',');
    $('timer').textContent = `${sec} sn`;
    overlay('busy', 'Model oluşturuluyor…', `Geçen süre: ${sec} sn · genellikle 1 dakikadan kısa sürer`);
  };
  tick();
  timerId = setInterval(tick, 100);
}
function stopTimer() { clearInterval(timerId); }

async function showJob(job) {
  const regions = await getJSON(job.regions_url);
  await viewer.load(job.glb_url, regions.anchors);
  basePositions = viewer.getMesh()?.geometry.attributes.position.array.slice() ?? null;
  setJob(job, regions);
}

// Geliştirme kısayolu: http://localhost:5173/?job=template → outputs/template/ (scripts.build_regions --glb)
const devJob = new URLSearchParams(location.search).get('job');
if (devJob) {
  showJob({ job_id: devJob, mode: 'dev', glb_url: `/api/files/${devJob}/model.glb`, regions_url: `/api/files/${devJob}/regions.json`, warnings: [] })
    .then(() => { overlay('none'); $('status').textContent = `Geliştirme modeli: ${devJob}`; })
    .catch((e) => { overlay('error', 'Geliştirme modeli açılamadı', `outputs/${devJob}/ bulunamadı.`); console.error(e); });
}

const upload = createUpload($('upload-panel'), async (files) => {
  $('status').textContent = 'Model oluşturuluyor…';
  upload.setBusy(true);
  startTimer();
  try {
    const job = await reconstruct(files);
    await showJob(job);
    overlay('none');
    $('status').textContent = `Hazır: ${String(job.total_sec).replace('.', ',')} sn` + (job.warnings.length ? ' · ' + job.warnings.join(' ') : '');
  } catch (e) {
    if (e.status === 422) {
      upload.showErrors(e.detail);
      overlay('error', 'Bazı fotoğraflar uygun değil', 'Kırmızı uyarısı olan fotoğrafları değiştirip tekrar deneyin.');
      $('status').textContent = 'Bazı fotoğraflar uygun değil.';
    } else {
      overlay('error', 'Model oluşturulamadı', 'Bir hata oluştu. Lütfen tekrar deneyin.');
      $('status').textContent = 'Bir hata oluştu, tekrar deneyin.';
    }
    console.error(e);
  } finally {
    stopTimer();
    upload.setBusy(false);
  }
});

// Standart görünümler (F10)
$('views').innerHTML = '<h2>Görünümler</h2>';
for (const [id, v] of Object.entries(VIEWS)) {
  const b = document.createElement('button');
  b.textContent = v.label;
  b.addEventListener('click', () => viewer.setView(id));
  $('views').appendChild(b);
}

// Araç paneli (F6, F7, F14): temel araçlar açık, ek araçlar katlanır bölümde
$('tools').innerHTML = `<h2>Burun araçları</h2><div class="tools-basic"></div>
  <details class="tools-extra"><summary>Ek araçlar (${TOOLS.filter((t) => t.level === 'ek').length})</summary><div></div></details>`;
const fmt = (v) => String(v).replace('.', ',');
for (const t of TOOLS) {
  const div = document.createElement('div');
  div.className = 'tool';
  div.innerHTML = `<label><span>${t.label}</span><b data-val>${fmtVal(0, t)}</b></label>
    <input type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="0" />`;
  const input = div.querySelector('input');
  input.addEventListener('pointerdown', () => viewer.setView(t.view)); // F7: araca göre kamera
  input.addEventListener('change', () => setValue(t.id, Number(input.value)));
  input.addEventListener('input', () => {  // sürüklerken anlık önizleme (geçmişe yazılmaz)
    div.querySelector('[data-val]').textContent = fmtVal(input.value, t);
    redraw({ ...state.values, [t.id]: Number(input.value) });
  });
  t.el = div;
  $('tools').querySelector(t.level === 'ek' ? '.tools-extra > div' : '.tools-basic').appendChild(div);
}
function fmtVal(v, t) { return t.unit === '%' ? `%${fmt(v)}` : `${fmt(v)} ${t.unit}`; }

// Geri al / sıfırla (F11) ve dışa aktarma (F12)
$('history').innerHTML = '<button id="undo">Geri al</button> <button id="reset">Sıfırla</button>';
$('undo').addEventListener('click', undo);
$('reset').addEventListener('click', reset);
$('export').innerHTML = '<h2>Dışa aktar</h2><button id="dl-glb">Model (GLB)</button> <button id="dl-json">Değişiklikler (JSON)</button>';
$('dl-glb').addEventListener('click', () => downloadGLB(state));
$('dl-json').addEventListener('click', () => downloadEditsJSON(state));

// Değer değişince: kaydırıcıları eşitle + modeli yeniden hesapla
onChange((s) => {
  for (const t of TOOLS) {
    const input = t.el.querySelector('input');
    input.value = s.values[t.id];
    t.el.querySelector('[data-val]').textContent = fmtVal(s.values[t.id], t);
  }
  redraw(s.values);
});

function redraw(values) {
  const mesh = viewer.getMesh();
  if (!mesh || !basePositions || !state.regions) return;
  mesh.geometry.attributes.position.array.set(applyTools(basePositions, state.regions, values));
  mesh.geometry.attributes.position.needsUpdate = true;
  mesh.geometry.computeVertexNormals();
}

void compare;
