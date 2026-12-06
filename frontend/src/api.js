// Arka uç çağrıları (CONTRACT §5)
export async function reconstruct(files) {
  const form = new FormData();
  for (const [name, file] of Object.entries(files)) if (file) form.append(name, file);
  const res = await fetch('/api/reconstruct', { method: 'POST', body: form });
  const body = await res.json();
  if (!res.ok) throw Object.assign(new Error('reconstruct failed'), { status: res.status, detail: body.detail });
  return body;
}

export async function checkPhotos(files) {
  const form = new FormData();
  for (const [name, file] of Object.entries(files)) if (file) form.append(name, file);
  const res = await fetch('/api/check', { method: 'POST', body: form });
  if (!res.ok) throw new Error(`check: ${res.status}`);
  return res.json();
}

/** Toplu fotoğrafların açısını tahmin ettirir. free: boş açı adları. Dönüş {views: [ad|null, ...]} (sırayla). */
export async function classifyPhotos(photos, free) {
  const form = new FormData();
  for (const f of photos) form.append('photos', f);
  form.append('free', free.join(','));
  const res = await fetch('/api/classify', { method: 'POST', body: form });
  if (!res.ok) throw new Error(`classify: ${res.status}`);
  return res.json();
}

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}
