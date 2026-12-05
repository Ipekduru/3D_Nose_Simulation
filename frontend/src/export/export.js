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

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
