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

// Geçen süre (F18, rapor 7.1)
let timerId = null;
function startTimer() {
  const t0 = performance.now();
  timerId = setInterval(() => { $('timer').textContent = `${((performance.now() - t0) / 1000).toFixed(1)} sn`; }, 100);
}
function stopTimer() { clearInterval(timerId); }

const upload = createUpload($('upload-panel'), async (files) => {
  $('status').textContent = 'Model oluşturuluyor…';
  startTimer();
  try {
    const job = await reconstruct(files);
    const regions = await getJSON(job.regions_url);
    await viewer.load(job.glb_url, regions.anchors);
    basePositions = viewer.getMesh()?.geometry.attributes.position.array.slice() ?? null;
    setJob(job, regions);
    $('status').textContent = `Hazır (${job.total_sec} sn, mod: ${job.mode})` + (job.warnings.length ? ' · ' + job.warnings.join(' ') : '');
  } catch (e) {
    if (e.status === 422) { upload.showErrors(e.detail); $('status').textContent = 'Bazı fotoğraflar uygun değil.'; }
    else $('status').textContent = 'Bir hata oluştu, tekrar deneyin.';
    console.error(e);
  } finally {
    stopTimer();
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

// Araç paneli (F6, F7)
$('tools').innerHTML = '<h2>Burun araçları</h2>';
for (const t of TOOLS) {
  const div = document.createElement('div');
  div.className = 'tool';
  div.innerHTML = `<label><span>${t.label}</span><b data-val>0 ${t.unit}</b></label>
    <input type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="0" />`;
  const input = div.querySelector('input');
  input.addEventListener('pointerdown', () => viewer.setView(t.view)); // F7: araca göre kamera
  input.addEventListener('change', () => setValue(t.id, Number(input.value)));
  input.addEventListener('input', () => { div.querySelector('[data-val]').textContent = `${input.value} ${t.unit}`; });
  t.el = div;
  $('tools').appendChild(div);
}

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
    t.el.querySelector('[data-val]').textContent = `${s.values[t.id]} ${t.unit}`;
  }
  const mesh = viewer.getMesh();
  if (!mesh || !basePositions || !s.regions) return;
  mesh.geometry.attributes.position.array.set(applyTools(basePositions, s.regions, s.values));
  mesh.geometry.attributes.position.needsUpdate = true;
  mesh.geometry.computeVertexNormals();
});

void compare;
