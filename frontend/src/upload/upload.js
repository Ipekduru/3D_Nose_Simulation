// Yükleme ekranı (F1, F2; rapor 7.1 ve 7.4). Sahibi: C.
// - Fotoğraflar toplu seçilir (ya da sürüklenir); arka uç (/api/classify) her birinin açısını tahmin edip boş
//   açılara yerleştirir. Yanlış yerleşeni kullanıcı kartlar arasında sürükleyerek ya da açılır menüden değiştirir.
// - Her kart tek tek de doldurulabilir (Değiştir / kartın üstüne bırakma).
// - Tarayıcıda hızlı kontrol (tür, boyut, video süresi) + arka uçta /api/check (yüz, bulanıklık, poz)
// - Uyarılar teknik olmayan Türkçe; eksik zorunlu fotoğraf varsa düğme kapalı
import { checkPhotos, classifyPhotos } from '../api.js';

// turn: başın döndüğü yön, derece (+ = kişinin sağı). tilt: +1 baş geriye (alttan), −1 öne (üstten). CONTRACT §3.
export const SLOTS = [
  { name: 'front',   title: 'Ön',         deg: '0°',   hint: 'Yüzünüz kameraya dönük, nötr ifade.',          turn: 0,   required: true },
  { name: 'right45', title: 'Sağ çapraz', deg: '+45°', hint: 'Başınızı sağa yaklaşık 45° çevirin.',          turn: 45,  required: true },
  { name: 'left45',  title: 'Sol çapraz', deg: '−45°', hint: 'Başınızı sola yaklaşık 45° çevirin.',          turn: -45, required: true },
  { name: 'right90', title: 'Sağ profil', deg: '+90°', hint: 'Başınızı tam sağa çevirin.',                   turn: 90,  required: false },
  { name: 'left90',  title: 'Sol profil', deg: '−90°', hint: 'Başınızı tam sola çevirin.',                   turn: -90, required: false },
  { name: 'bottom',  title: 'Alttan',     deg: '',     hint: 'Başınızı geriye yatırın; burun delikleri görünsün.', turn: 0, tilt: 1,  required: false },
  { name: 'top',     title: 'Üstten',     deg: '',     hint: 'Başınızı öne eğin; kamera yukarıdan baksın.',  turn: 0,   tilt: -1, required: false },
  { name: 'video',   title: 'Kısa video', deg: '',     hint: '5–10 sn, başınızı sağdan sola yavaşça çevirin.', turn: null, required: false, video: true },
];
const PHOTO_SLOTS = SLOTS.filter((s) => !s.video);
const byName = Object.fromEntries(SLOTS.map((s) => [s.name, s]));

const MIN_SIDE_PX = 600;
const MAX_IMAGE_MB = 25;
const MAX_VIDEO_MB = 300;
const DRAG_TYPE = 'application/x-burun-view';

export function createUpload(container, onSubmit) {
  const files = {};       // { açı: File }
  const clientMsg = {};   // { açı: [{level, text}] }
  const serverMsg = {};
  const serverInfo = {};  // { açı: {face: bool} } son kontrolden
  const urls = new Map(); // File → nesne URL'si (yer değişince önizleme yeniden yüklenmesin)
  let busy = false;
  let placing = false;
  let checking = false;
  let notice = '';

  container.innerHTML = `
    <div class="bulk" tabindex="0">
      <div class="bulk-text">
        <b class="bulk-title"></b>
        <span class="bulk-sub"></span>
      </div>
      <button type="button" class="bulk-btn">Birden fazla fotoğraf seç</button>
      <input type="file" multiple accept="image/jpeg,image/png,image/webp,video/*" hidden />
    </div>
    <div class="slots photo-slots"></div>
    <div class="submit-bar">
      <div class="tips"><b>Çekim önerileri</b>
        <span>İyi ve eşit ışık · nötr ifade · alın açık, gözlük yok · yüz kadrajın büyük bölümünü kaplasın ·
        telefon göz hizasında ve her fotoğrafta aynı uzaklıkta.</span></div>
      <div class="submit-col">
        <button class="primary" disabled>3D modeli oluştur</button>
        <div class="submit-hint"></div>
      </div>
    </div>`;
  const btn = container.querySelector('button.primary');
  const submitHint = container.querySelector('.submit-hint');
  const bulk = container.querySelector('.bulk');
  const bulkInput = bulk.querySelector('input');

  bulk.querySelector('.bulk-btn').addEventListener('click', () => !busy && bulkInput.click());
  bulkInput.addEventListener('change', () => { const l = [...bulkInput.files]; bulkInput.value = ''; addFiles(l); });
  bulk.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); bulk.classList.add('over'); } });
  bulk.addEventListener('dragleave', () => bulk.classList.remove('over'));
  bulk.addEventListener('drop', (e) => {
    e.preventDefault();
    bulk.classList.remove('over');
    if (!busy) addFiles([...e.dataTransfer.files]);
  });

  for (const s of SLOTS) {
    const el = document.createElement('div');
    el.className = 'slot' + (s.required ? ' required' : '') + (s.video ? ' video-slot' : '');
    el.dataset.view = s.name;
    el.innerHTML = `
      <div class="slot-head">
        <div><b>${s.title}</b>${s.deg ? ` <span class="deg">${s.deg}</span>` : ''}
          <div><span class="tag">${s.required ? 'Zorunlu' : 'İsteğe bağlı'}</span></div></div>
        <span class="pose pose-sm">${s.video ? videoIcon() : poseSVG(s.turn, s.tilt ?? 0)}</span>
      </div>
      <label class="drop" tabindex="0" aria-label="${s.title} ${s.video ? 'videosu' : 'fotoğrafı'} seç">
        <span class="pose">${s.video ? videoIcon() : poseSVG(s.turn, s.tilt ?? 0)}</span>
        <span class="preview" hidden></span>
        <span class="drop-text">Seçmek için dokunun ya da buraya sürükleyin</span>
        <input type="file" accept="${s.video ? 'video/*' : 'image/jpeg,image/png,image/webp'}" hidden />
      </label>
      <div class="slot-hint">${s.hint}</div>
      <div class="status" hidden></div>
      <ul class="msgs"></ul>
      <div class="slot-actions" hidden>
        <button type="button" class="change">Değiştir</button>
        <button type="button" class="remove">Kaldır</button>
        ${s.video ? '' : `<select aria-label="${s.title} fotoğrafının açısı">${PHOTO_SLOTS.map((o) =>
          `<option value="${o.name}"${o.name === s.name ? ' selected' : ''}>${o.title}${o.deg ? ` (${o.deg})` : ''}</option>`).join('')}</select>`}
      </div>`;
    container.querySelector('.photo-slots').appendChild(el);
    s.el = el;

    const input = el.querySelector('input');
    const drop = el.querySelector('.drop');
    input.addEventListener('change', () => input.files[0] && setFile(s.name, input.files[0]));
    el.querySelector('.change').addEventListener('click', () => !busy && input.click());
    el.querySelector('.remove').addEventListener('click', () => !busy && setFile(s.name, null));
    el.querySelector('select')?.addEventListener('change', (e) => {
      const to = e.target.value;
      e.target.value = s.name;
      if (!busy) swap(s.name, to);
    });
    drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });

    // Sürükle-bırak: kartın fotoğrafı başka karta → yer değişir; dosya(lar) karta → o açıya (çoksa toplu)
    drop.addEventListener('dragstart', (e) => {
      if (!files[s.name] || busy) return e.preventDefault();
      e.dataTransfer.setData(DRAG_TYPE, s.name);
      e.dataTransfer.effectAllowed = 'move';
      el.classList.add('dragging');
    });
    drop.addEventListener('dragend', () => el.classList.remove('dragging'));
    el.addEventListener('dragover', (e) => {
      const fromCard = e.dataTransfer.types.includes(DRAG_TYPE);
      if (busy || !(fromCard || hasFiles(e))) return;
      if (fromCard && s.video) return;   // fotoğraf video alanına konmaz
      e.preventDefault();
      el.classList.add('over');
    });
    el.addEventListener('dragleave', (e) => { if (!el.contains(e.relatedTarget)) el.classList.remove('over'); });
    el.addEventListener('drop', (e) => {
      e.preventDefault();
      el.classList.remove('over');
      if (busy) return;
      const from = e.dataTransfer.getData(DRAG_TYPE);
      if (from) return from !== s.name && swap(from, s.name);
      const list = [...e.dataTransfer.files];
      if (list.length === 1) setFile(s.name, list[0]);
      else if (list.length > 1) addFiles(list);
    });
  }

  btn.addEventListener('click', () => {
    if (busy || !requiredReady()) return;
    onSubmit({ ...files });
  });

  function hasFiles(e) { return e.dataTransfer?.types?.includes('Files'); }

  // Toplu ekleme: video → video alanı; fotoğraflar arka uçta açıları tahmin edilip boş açılara konur.
  async function addFiles(list) {
    if (!list.length || busy) return;
    const videos = list.filter((f) => f.type.startsWith('video/'));
    let photos = list.filter((f) => !f.type.startsWith('video/'));
    if (videos.length) await setFile('video', videos[0], false);
    const bad = photos.filter((f) => isHeic(f) || !f.type.startsWith('image/'));
    photos = photos.filter((f) => !bad.includes(f));
    const free = PHOTO_SLOTS.map((s) => s.name).filter((n) => !files[n]);
    const msgs = [];
    if (bad.length) msgs.push(`${bad.length} dosya açılamadı (HEIC ya da fotoğraf değil); JPG olarak seçin.`);
    if (photos.length) {
      placing = true;
      refresh(false);
      let views;
      try {
        views = free.length ? (await classifyPhotos(photos, free)).views : photos.map(() => null);
      } catch {
        views = photos.map((_, i) => free[i] ?? null);   // tahmin çalışmazsa sırayla; kullanıcı düzeltir
      }
      placing = false;
      const left = photos.filter((_, i) => !views[i]).length;
      if (left) msgs.push(`${left} fotoğraf yerleştirilemedi: tüm açılar dolu. Önce bir fotoğrafı kaldırın.`);
      await Promise.all(photos.map((f, i) => views[i] && setFile(views[i], f, false)));
    }
    notice = msgs.join(' ');
    refresh(true);
  }

  // İki açının fotoğraflarını değiştirir (biri boşsa taşır)
  function swap(a, b) {
    if (a === b || byName[a].video || byName[b].video) return;
    for (const st of [files, clientMsg]) {
      const t = st[a];
      if (st[b] === undefined) delete st[a]; else st[a] = st[b];
      if (t === undefined) delete st[b]; else st[b] = t;
    }
    delete serverMsg[a]; delete serverMsg[b]; delete serverInfo[a]; delete serverInfo[b];
    render(a); render(b);
    refresh(true);
  }

  async function setFile(name, file, recheck = true) {
    delete serverMsg[name];
    delete serverInfo[name];
    byName[name].el.querySelector('input').value = '';
    if (!file) {
      delete files[name];
      delete clientMsg[name];
    } else {
      files[name] = file;
      clientMsg[name] = [];
    }
    render(name);
    if (file) clientMsg[name] = await clientCheck(byName[name], file);
    if (files[name] === file) render(name);
    if (recheck) refresh(true);
  }

  function urlOf(file) {
    if (!urls.has(file)) urls.set(file, URL.createObjectURL(file));
    return urls.get(file);
  }

  function render(name) {
    const s = byName[name];
    const el = s.el;
    const file = files[name];
    const prev = el.querySelector('.preview');
    el.classList.toggle('filled', !!file);
    el.querySelector('.pose:not(.pose-sm)').hidden = !!file;
    el.querySelector('.drop-text').hidden = !!file;
    el.querySelector('.slot-hint').hidden = !!file;
    el.querySelector('.slot-actions').hidden = !file;
    el.querySelector('.drop').draggable = !!file && !s.video;
    prev.hidden = !file;
    if (!file) { prev.innerHTML = ''; delete prev.dataset.src; return; }
    const url = urlOf(file);
    if (prev.dataset.src === url) return;
    prev.dataset.src = url;
    prev.innerHTML = s.video
      ? `<video src="${url}" muted playsinline preload="metadata"></video><span class="fname">${escapeHtml(file.name)}</span>`
      : `<img src="${url}" alt="${s.title} önizleme" draggable="false" />`;
  }

  // Tarayıcıda hızlı kontroller (arka uca gitmeden)
  async function clientCheck(s, file) {
    const out = [];
    const mb = file.size / 1e6;
    const url = urlOf(file);
    if (s.video) {
      if (!file.type.startsWith('video/')) return [{ level: 'error', text: 'Bu dosya bir video değil.' }];
      if (mb > MAX_VIDEO_MB) out.push({ level: 'error', text: `Video çok büyük (${mb.toFixed(0)} MB). Daha kısa çekin.` });
      const dur = await new Promise((res) => {
        const v = document.createElement('video');
        v.preload = 'metadata';
        v.onloadedmetadata = () => res(v.duration);
        v.onerror = () => res(NaN);
        v.src = url;
      });
      if (!Number.isFinite(dur)) out.push({ level: 'warn', text: 'Video açılamadı; yine de gönderilebilir.' });
      else if (dur < 3) out.push({ level: 'warn', text: `Video çok kısa (${dur.toFixed(1)} sn). 5–10 sn önerilir.` });
      else if (dur > 15) out.push({ level: 'warn', text: `Video uzun (${dur.toFixed(0)} sn). 5–10 sn yeterli.` });
      return out;
    }
    if (isHeic(file)) return [{ level: 'error', text: 'HEIC fotoğraf açılamıyor. Telefonda JPG olarak kaydedip tekrar seçin.' }];
    if (!file.type.startsWith('image/')) return [{ level: 'error', text: 'Bu dosya bir fotoğraf değil.' }];
    if (mb > MAX_IMAGE_MB) out.push({ level: 'error', text: `Fotoğraf çok büyük (${mb.toFixed(0)} MB).` });
    const img = new Image();
    await new Promise((res) => { img.onload = res; img.onerror = res; img.src = url; });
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
    checking = true;
    checkTimer = setTimeout(async () => {
      const seq = ++checkSeq;
      try {
        const res = await checkPhotos(photos);
        if (seq !== checkSeq) return; // daha yeni bir kontrol başladı
        for (const [name, p] of Object.entries(res.photos ?? {})) {
          if (!files[name]) continue; // boş alanlar için arka ucun "yüklenmedi" mesajı gösterilmez
          if (files[name] !== photos[name]) continue; // kontrol sürerken yer değişti
          serverMsg[name] = (p.messages ?? []).map((text) => ({ level: p.ok ? 'warn' : 'error', text }));
          serverInfo[name] = { face: p.yaw_deg != null };
        }
      } catch {
        // Kontrol çalışmazsa sessiz geç: asıl kontrol model üretilirken yine yapılır
      }
      if (seq === checkSeq) { checking = false; refresh(false); }
    }, 400);
  }

  function requiredReady() {
    return SLOTS.every((s) => !s.required || files[s.name]) && !hasErrors() && !placing;
  }
  function hasErrors() {
    return SLOTS.some((s) => [...(clientMsg[s.name] ?? []), ...(serverMsg[s.name] ?? [])].some((m) => m.level === 'error'));
  }

  function statusText(name) {
    const s = byName[name];
    if (s.video) return 'Video eklendi';
    const info = serverInfo[name];
    if (!info) return checking ? 'Kontrol ediliyor…' : '';
    if (info.face) return 'Uygun · yüz bulundu';
    return name.endsWith('90') ? 'Uygun · profil fotoğrafı' : 'Uygun';
  }

  function refresh(recheck) {
    for (const s of SLOTS) {
      const msgs = [...(clientMsg[s.name] ?? []), ...(serverMsg[s.name] ?? [])];
      s.el.querySelector('.msgs').innerHTML = msgs.map((m) => `<li class="${m.level}">${escapeHtml(m.text)}</li>`).join('');
      s.el.classList.toggle('has-error', msgs.some((m) => m.level === 'error'));
      const st = s.el.querySelector('.status');
      const txt = files[s.name] && !msgs.length ? statusText(s.name) : '';
      st.hidden = !txt;
      st.textContent = txt;
      st.classList.toggle('pending', txt === 'Kontrol ediliyor…');
    }
    const n = PHOTO_SLOTS.filter((s) => files[s.name]).length;
    const hasVideo = !!files.video;
    container.querySelector('.bulk-title').textContent = placing ? 'Açılar belirleniyor…'
      : n ? `${n} fotoğraf yüklendi${hasVideo ? ' + video' : ''}` : 'Fotoğrafları yükleyin';
    container.querySelector('.bulk-sub').textContent = notice || (n
      ? 'Fotoğrafları kartlar arasında sürükleyerek ya da açılır menüden açısını değiştirebilirsiniz.'
      : 'Hepsini birden seçin ya da buraya bırakın; açılara biz yerleştiririz. Yanlış olanı sonra düzeltebilirsiniz.');
    bulk.classList.toggle('has-notice', !!notice);
    const missing = SLOTS.filter((s) => s.required && !files[s.name]).map((s) => s.title);
    btn.disabled = busy || !requiredReady();
    btn.textContent = busy ? 'Model oluşturuluyor…' : n ? `3D modeli oluştur (${n} fotoğraf)` : '3D modeli oluştur';
    submitHint.textContent = busy || placing ? ''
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
    container.querySelectorAll('input, button:not(.primary), select').forEach((x) => { x.disabled = b; });
    refresh(false);
  }

  refresh(false);
  return { showErrors, setBusy };
}

function isHeic(file) {
  return /hei[cf]/i.test(file.type) || /\.hei[cf]$/i.test(file.name);
}

// Örnek poz çizimi: önden bakış, baş `turn` derece dönük (+ = kişinin sağı → çizimde sola).
// Kafa üstten bakışta bir çember; çember üzerindeki her nokta ekranda x = 50 − 30·sin(açı) konumuna düşer.
export function poseSVG(turn, tilt = 0) {   // tilt: +1 baş geriye (alttan), −1 öne (üstten)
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
  const dy = -12 * tilt;                                 // baş geriye: yüz yukarı kayar, burun altı görünür
  const nostrils = tilt > 0 ? `<ellipse cx="${(fx - 3).toFixed(1)}" cy="61" rx="1.6" ry="1.1"/><ellipse cx="${(fx + 3).toFixed(1)}" cy="61" rx="1.6" ry="1.1"/>` : '';
  return `<svg viewBox="0 0 100 100" width="84" height="84" aria-hidden="true">
    <ellipse cx="50" cy="50" rx="30" ry="38" class="head"/>
    <g class="feat" transform="translate(0 ${dy})">${ears}${eyes}${nostrils}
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
