// Dışa aktarma (F12): düzenlenmemiş GLB + değişiklik JSON'u (CONTRACT §8). Sahibi: D.
export function downloadEditsJSON(state) {
  const values = Object.fromEntries(Object.entries(state.values).filter(([, v]) => v !== 0));
  const data = {
    version: 1,
    job_id: state.job?.job_id ?? null,
    exported_at: new Date().toISOString(),
    units: { length: 'mm', angle: 'deg' },
    values,
    history: state.history,
  };
  download(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), `degisiklikler-${data.job_id}.json`);
}

export function downloadGLB(state) {
  if (!state.job) return;
  const a = document.createElement('a');
  a.href = state.job.glb_url;
  a.download = `model-${state.job.job_id}.glb`;
  a.click();
}

// Pafta (F17): 6 standart görünümün öncesi / sonrası tek sayfada PNG. Üst satır öncesi, alt satır sonrası;
// her iki satır aynı sabit kamerayla çizilir (rapor 6.1). Altta uygulanan değişikliklerin listesi.
const PAFTA_VIEWS = ['front', 'right45', 'right90', 'left45', 'left90', 'bottom'];
export function downloadPafta(viewer, state, changes, labels) {
  const S = 420, PAD = 24, HEAD = 92, ROWL = 110, COLH = 40;
  const lines = changes.length ? changes : ['Değişiklik yok'];
  const FOOT = 56 + Math.ceil(lines.length / 3) * 28;
  const W = ROWL + PAFTA_VIEWS.length * (S + PAD) + PAD;
  const H = HEAD + COLH + 2 * (S + PAD) + FOOT;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d');
  g.fillStyle = '#ffffff'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#1e2726';
  g.font = '600 30px system-ui, sans-serif';
  g.fillText('Burun simülasyonu: öncesi / sonrası', PAD, 46);
  g.font = '18px system-ui, sans-serif';
  g.fillStyle = '#55615f';
  g.fillText(`${state.job?.job_id ?? ''} · ${new Date().toLocaleString('tr-TR')}`, PAD, 76);

  g.textAlign = 'center';
  g.font = '600 20px system-ui, sans-serif';
  g.fillStyle = '#1e2726';
  PAFTA_VIEWS.forEach((v, i) => g.fillText(labels[v], ROWL + i * (S + PAD) + S / 2, HEAD + 26));
  g.textAlign = 'left';

  [['before', 'Öncesi'], ['after', 'Sonrası']].forEach(([show, name], r) => {
    const y = HEAD + COLH + r * (S + PAD);
    g.font = '600 22px system-ui, sans-serif';
    g.fillStyle = '#1e2726';
    g.fillText(name, PAD, y + S / 2 + 8);
    PAFTA_VIEWS.forEach((v, i) => viewer.snapshot(v, show, g, ROWL + i * (S + PAD), y, S));
  });

  const fy = HEAD + COLH + 2 * (S + PAD) + 8;
  g.font = '600 20px system-ui, sans-serif';
  g.fillStyle = '#1e2726';
  g.fillText('Uygulanan değişiklikler', PAD, fy + 20);
  g.font = '18px system-ui, sans-serif';
  const colW = (W - 2 * PAD) / 3;
  lines.forEach((t, k) => g.fillText(t, PAD + (k % 3) * colW, fy + 52 + Math.floor(k / 3) * 28));

  c.toBlob((b) => download(b, `pafta-${state.job?.job_id ?? 'model'}.png`), 'image/png');
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
