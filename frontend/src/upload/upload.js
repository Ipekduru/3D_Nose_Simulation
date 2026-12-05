// Yükleme ekranı (F1, F2; rapor 7.1 ve 7.4). Sahibi: C.
// - Üç zorunlu + üç isteğe bağlı alan, her birinde örnek poz çizimi ve önizleme
// - Tıklayarak ya da sürükleyerek seçme
// - Tarayıcıda hızlı kontrol (tür, boyut, video süresi) + arka uçta /api/check (yüz, bulanıklık, poz)
// - Uyarılar teknik olmayan Türkçe; eksik zorunlu fotoğraf varsa düğme kapalı
import { checkPhotos } from '../api.js';

// turn: başın döndüğü yön, derece (+ = kişinin sağı). CONTRACT §3.
export const SLOTS = [
  { name: 'front',   title: 'Ön',          hint: 'Yüzünüz kameraya dönük, nötr ifade.',       turn: 0,   required: true },
  { name: 'right45', title: 'Sağ çapraz',  hint: 'Başınızı sağa yaklaşık 45° çevirin.',       turn: 45,  required: true },
  { name: 'left45',  title: 'Sol çapraz',  hint: 'Başınızı sola yaklaşık 45° çevirin.',       turn: -45, required: true },
  { name: 'right90', title: 'Sağ profil',  hint: 'Başınızı tam sağa çevirin.',                turn: 90,  required: false },
  { name: 'left90',  title: 'Sol profil',  hint: 'Başınızı tam sola çevirin.',                turn: -90, required: false },
  { name: 'video',   title: 'Kısa video',  hint: '5–10 sn, başınızı sağdan sola yavaşça çevirin.', turn: null, required: false, video: true },
];

const MIN_SIDE_PX = 600;
const MAX_IMAGE_MB = 25;
const MAX_VIDEO_MB = 300;

export function createUpload(container, onSubmit) {
  const files = {};
  const clientMsg = {};   // { name: [{level, text}] }
  const serverMsg = {};
  let busy = false;

  container.innerHTML = `
    <h2>Fotoğraflar</h2>
    <p class="lead">Telefonla, iyi ve eşit ışıkta, gözlüksüz ve alnınız açık çekin. Yüzünüz kadrajın büyük kısmını kaplasın.</p>
    <div class="slots required-slots"></div>
    <details class="optional">
      <summary>İsteğe bağlı: profil fotoğrafları ve video (sonucu iyileştirir)</summary>
      <div class="slots optional-slots"></div>
    </details>
    <button class="primary" disabled>Modeli oluştur</button>
    <div class="submit-hint"></div>`;
  const btn = container.querySelector('button.primary');
  const submitHint = container.querySelector('.submit-hint');

  for (const s of SLOTS) {
    const el = document.createElement('div');
    el.className = 'slot' + (s.required ? ' required' : '');
    el.innerHTML = `
      <div class="slot-head"><b>${s.title}</b><span class="tag">${s.required ? 'Zorunlu' : 'İsteğe bağlı'}</span></div>
      <label class="drop" tabindex="0">
        <span class="pose">${s.video ? videoIcon() : poseSVG(s.turn)}</span>
        <span class="preview" hidden></span>
        <span class="drop-text">Seçmek için dokunun ya da buraya sürükleyin</span>
        <input type="file" accept="${s.video ? 'video/*' : 'image/jpeg,image/png,image/webp'}" hidden />
      </label>
      <div class="slot-hint">${s.hint}</div>
      <ul class="msgs"></ul>
      <button class="remove" hidden>Kaldır</button>`;
    container.querySelector(s.required ? '.required-slots' : '.optional-slots').appendChild(el);
    s.el = el;

    const input = el.querySelector('input');
    const drop = el.querySelector('.drop');
    input.addEventListener('change', () => input.files[0] && setFile(s, input.files[0]));
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => {
      e.preventDefault();
      drop.classList.remove('over');
      if (!busy && e.dataTransfer.files[0]) setFile(s, e.dataTransfer.files[0]);
    });
    drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
    el.querySelector('.remove').addEventListener('click', () => setFile(s, null));
  }

  btn.addEventListener('click', () => {
    if (busy || !requiredReady()) return;
    onSubmit({ ...files });
  });

  async function setFile(s, file) {
    const el = s.el;
    const prev = el.querySelector('.preview');
    if (prev.dataset.url) URL.revokeObjectURL(prev.dataset.url);
    prev.innerHTML = '';
    delete prev.dataset.url;
    delete serverMsg[s.name];
    el.querySelector('input').value = '';

    if (!file) {
      delete files[s.name];
      delete clientMsg[s.name];
      prev.hidden = true;
      el.querySelector('.pose').hidden = false;
      el.querySelector('.drop-text').hidden = false;
      el.querySelector('.remove').hidden = true;
      el.classList.remove('filled');
      return refresh(true);
    }

    files[s.name] = file;
    el.classList.add('filled');
    el.querySelector('.remove').hidden = false;
    el.querySelector('.pose').hidden = true;
    el.querySelector('.drop-text').hidden = true;
    const url = URL.createObjectURL(file);
    prev.dataset.url = url;
    prev.hidden = false;
    prev.innerHTML = s.video
      ? `<video src="${url}" muted playsinline preload="metadata"></video><span class="fname">${escapeHtml(file.name)}</span>`
      : `<img src="${url}" alt="${s.title} önizleme" />`;
    clientMsg[s.name] = await clientCheck(s, file, prev);
    refresh(true);
  }

  // Tarayıcıda hızlı kontroller (arka uca gitmeden)
  async function clientCheck(s, file, prev) {
    const out = [];
    const mb = file.size / 1e6;
    if (s.video) {
      if (!file.type.startsWith('video/')) return [{ level: 'error', text: 'Bu dosya bir video değil.' }];
      if (mb > MAX_VIDEO_MB) out.push({ level: 'error', text: `Video çok büyük (${mb.toFixed(0)} MB). Daha kısa çekin.` });
      const dur = await new Promise((res) => {
        const v = prev.querySelector('video');
        v.onloadedmetadata = () => res(v.duration);
        v.onerror = () => res(NaN);
      });
      if (!Number.isFinite(dur)) out.push({ level: 'warn', text: 'Video açılamadı; yine de gönderilebilir.' });
      else if (dur < 3) out.push({ level: 'warn', text: `Video çok kısa (${dur.toFixed(1)} sn). 5–10 sn önerilir.` });
      else if (dur > 15) out.push({ level: 'warn', text: `Video uzun (${dur.toFixed(0)} sn). 5–10 sn yeterli.` });
      return out;
    }
    if (/hei[cf]/i.test(file.type) || /\.hei[cf]$/i.test(file.name)) {
      return [{ level: 'error', text: 'HEIC fotoğraf açılamıyor. Telefonda JPG olarak kaydedip tekrar seçin.' }];
    }
    if (!file.type.startsWith('image/')) return [{ level: 'error', text: 'Bu dosya bir fotoğraf değil.' }];
    if (mb > MAX_IMAGE_MB) out.push({ level: 'error', text: `Fotoğraf çok büyük (${mb.toFixed(0)} MB).` });
    const img = prev.querySelector('img');
    await new Promise((res) => { if (img.complete) res(); else { img.onload = res; img.onerror = res; } });
    if (img.naturalWidth && Math.min(img.naturalWidth, img.naturalHeight) < MIN_SIDE_PX) {
      out.push({ level: 'warn', text: 'Fotoğrafın çözünürlüğü düşük; sonuç bulanık olabilir.' });
    }
    return out;
  }

  // Arka uç kontrolü: fotoğraf değişince, kısa bir beklemeden sonra
  let checkTimer = null;
  let checkSeq = 0;
  function scheduleServerCheck() {
    clearTimeout(checkTimer);
    const photos = Object.fromEntries(Object.entries(files).filter(([k]) => k !== 'video'));
    if (!Object.keys(photos).length) return;
    checkTimer = setTimeout(async () => {
      const seq = ++checkSeq;
      try {
        const res = await checkPhotos(photos);
        if (seq !== checkSeq) return; // daha yeni bir kontrol başladı
        for (const [name, p] of Object.entries(res.photos ?? {})) {
          if (!files[name]) continue; // boş alanlar için arka ucun "yüklenmedi" mesajı gösterilmez
          serverMsg[name] = (p.messages ?? []).map((text) => ({ level: p.ok ? 'warn' : 'error', text }));
        }
        refresh(false);
      } catch {
        // Kontrol çalışmazsa sessiz geç: asıl kontrol model üretilirken yine yapılır
      }
    }, 400);
  }

  function requiredReady() {
    return SLOTS.every((s) => !s.required || files[s.name]) && !hasErrors();
  }
  function hasErrors() {
    return SLOTS.some((s) => [...(clientMsg[s.name] ?? []), ...(serverMsg[s.name] ?? [])].some((m) => m.level === 'error'));
  }

  function refresh(recheck) {
    for (const s of SLOTS) {
      const msgs = [...(clientMsg[s.name] ?? []), ...(serverMsg[s.name] ?? [])];
      s.el.querySelector('.msgs').innerHTML = msgs.map((m) => `<li class="${m.level}">${escapeHtml(m.text)}</li>`).join('');
      s.el.classList.toggle('has-error', msgs.some((m) => m.level === 'error'));
    }
    const missing = SLOTS.filter((s) => s.required && !files[s.name]).map((s) => s.title);
    btn.disabled = busy || !requiredReady();
    submitHint.textContent = busy ? ''
      : missing.length ? `Eksik: ${missing.join(', ')}`
      : hasErrors() ? 'Kırmızı uyarısı olan fotoğrafları değiştirin.'
      : '';
    if (recheck) scheduleServerCheck();
  }

  /** Arka uçtan gelen 422 mesajlarını ilgili alanın altına yazar. */
  function showErrors(detail) {
    for (const [name, p] of Object.entries(detail?.photos ?? {})) {
      serverMsg[name] = (p.messages ?? []).map((text) => ({ level: p.ok ? 'warn' : 'error', text }));
    }
    refresh(false);
  }

  function setBusy(b) {
    busy = b;
    container.classList.toggle('busy', b);
    container.querySelectorAll('input, .remove').forEach((x) => { x.disabled = b; });
    btn.textContent = b ? 'Model oluşturuluyor…' : 'Modeli oluştur';
    refresh(false);
  }

  refresh(false);
  return { showErrors, setBusy };
}

// Örnek poz çizimi: önden bakış, baş `turn` derece dönük (+ = kişinin sağı → çizimde sola).
// Kafa üstten bakışta bir çember; çember üzerindeki her nokta ekranda x = 50 − 30·sin(açı) konumuna düşer.
export function poseSVG(turn) {
  const rad = (d) => (d * Math.PI) / 180;
  const sx = (deg) => 50 - 30 * Math.sin(rad(deg));     // çember üzerindeki açının ekran x'i
  const front = (deg) => Math.cos(rad(deg));             // > 0: kameraya dönük taraf
  const fx = sx(turn);                                   // yüz ortası
  const eyes = [turn - 32, turn + 32].filter((d) => front(d) > 0.15)
    .map((d) => `<ellipse cx="${sx(d).toFixed(1)}" cy="44" rx="${(3.4 * Math.max(front(d), 0.45)).toFixed(1)}" ry="2.4"/>`).join('');
  const s = Math.sin(rad(turn));
  const noseTip = fx - 9 * s;
  // Kulaklar: kişinin sağ kulağı turn+90, sol kulağı turn−90 açısında; görünenler yay olarak
  const ears = [turn + 90, turn - 90].filter((d) => front(d) > -0.35).map((d) => {
    const x = sx(d), dir = Math.sin(rad(d)) > 0 ? -1 : 1;  // yayın açık tarafı yüze bakar
    return `<path d="M${(x - dir * 1).toFixed(1)} 43 q${(dir * 6).toFixed(1)} 1 ${(dir * 5).toFixed(1)} 8 q-1 6 ${(-dir * 5).toFixed(1)} 7" fill="none"/>`;
  }).join('');
  const mw = 7 * Math.max(Math.cos(rad(turn)), 0.35) + 2;
  return `<svg viewBox="0 0 100 100" width="84" height="84" aria-hidden="true">
    <ellipse cx="50" cy="50" rx="30" ry="38" class="head"/>
    <g class="feat">${ears}${eyes}
      <path d="M${fx.toFixed(1)} 46 L${noseTip.toFixed(1)} 60 L${fx.toFixed(1)} 62" fill="none"/>
      <path d="M${(fx - mw).toFixed(1)} 72 Q${fx.toFixed(1)} 75 ${(fx + mw).toFixed(1)} 72" fill="none"/>
    </g></svg>`;
}

function videoIcon() {
  return `<svg viewBox="0 0 100 100" width="84" height="84" aria-hidden="true">
    <rect x="18" y="30" width="48" height="40" rx="6" class="head"/><path d="M66 44 L84 34 L84 66 L66 56 Z" class="head"/>
    <g class="feat"><path d="M30 80 Q42 88 54 80" fill="none"/><path d="M54 80 l-4 -4 M54 80 l-5 2" fill="none"/></g></svg>`;
}

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}
