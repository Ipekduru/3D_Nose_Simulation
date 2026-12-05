// Araç değerleri + geri al / sıfırla (F11) + değişiklik geçmişi (CONTRACT §8)
import { TOOLS } from './tools/tools.js';

const listeners = new Set();
export const state = {
  job: null,        // /api/reconstruct cevabı
  regions: null,    // regions.json
  values: Object.fromEntries(TOOLS.map((t) => [t.id, 0])),
  history: [],      // {tool, from, to, t}
};

export function onChange(fn) { listeners.add(fn); }
function emit() { listeners.forEach((fn) => fn(state)); }

export function setValue(tool, to) {
  const from = state.values[tool];
  if (from === to) return;
  state.values[tool] = to;
  state.history.push({ tool, from, to, t: new Date().toISOString() });
  emit();
}

export function undo() {
  const last = state.history.pop();
  if (!last) return;
  state.values[last.tool] = last.from;
  emit();
}

export function reset() {
  for (const t of TOOLS) state.values[t.id] = 0;
  state.history = [];
  emit();
}

export function setJob(job, regions) {
  state.job = job;
  state.regions = regions;
  reset();
}
