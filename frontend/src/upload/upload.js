// Yükleme ekranı (F1, F2, rapor 7.1). Sahibi: C.
// TODO(C): her alana örnek poz çizimi; seçilen fotoğrafın küçük önizlemesi.
const SLOTS = [
  { name: 'front', label: 'Ön (yüz kameraya dönük)', required: true, accept: 'image/*' },
  { name: 'right45', label: 'Sağ çapraz: başınızı sağa ~45° çevirin', required: true, accept: 'image/*' },
  { name: 'left45', label: 'Sol çapraz: başınızı sola ~45° çevirin', required: true, accept: 'image/*' },
  { name: 'right90', label: 'Sağ profil: başınızı tam sağa çevirin (isteğe bağlı)', required: false, accept: 'image/*' },
  { name: 'left90', label: 'Sol profil: başınızı tam sola çevirin (isteğe bağlı)', required: false, accept: 'image/*' },
  { name: 'video', label: 'Kısa video, 5–10 sn (isteğe bağlı)', required: false, accept: 'video/*' },
];

export function createUpload(container, onSubmit) {
  const files = {};
  container.innerHTML = '<h2>Fotoğraflar</h2>';
  for (const s of SLOTS) {
    const div = document.createElement('div');
    div.className = 'slot' + (s.required ? ' required' : '');
    div.innerHTML = `<div>${s.label}</div><input type="file" accept="${s.accept}" /><div class="msg"></div>`;
    div.querySelector('input').addEventListener('change', (e) => { files[s.name] = e.target.files[0]; });
    container.appendChild(div);
    s.el = div;
  }
  const btn = document.createElement('button');
  btn.textContent = 'Modeli oluştur';
  btn.addEventListener('click', () => {
    let ok = true;
    for (const s of SLOTS) {
      const msg = s.el.querySelector('.msg');
      msg.textContent = s.required && !files[s.name] ? 'Bu fotoğraf gerekli.' : '';
      if (msg.textContent) ok = false;
    }
    if (ok) onSubmit(files);
  });
  container.appendChild(btn);

  /** Arka uçtan gelen 422 mesajlarını ilgili alanın altına yazar. */
  function showErrors(detail) {
    for (const s of SLOTS) {
      const p = detail?.photos?.[s.name];
      s.el.querySelector('.msg').textContent = p && !p.ok ? p.messages.join(' ') : '';
    }
  }
  return { showErrors };
}
