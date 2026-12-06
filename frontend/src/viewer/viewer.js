// Three.js görüntüleyici: GLB yükleme, döndürme/yakınlaştırma (F5), 6 standart görünüm (F10),
// öncesi/sonrası aynı kamerayla (F8 yan yana, F9 perde), araç bölgesi vurgusu. Sahibi: C.
// Öncesi: yüklenen modelin geometrisi kopyalanmış ikizi (hiç değişmez). Sonrası: araçların değiştirdiği model.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// CONTRACT §3: (azimut, yükseklik) derece. Azimut +Y etrafında, +Z'den +X'e pozitif.
export const VIEWS = {
  front:   { label: 'Ön',          az: 0,   el: 0 },
  right45: { label: 'Sağ çapraz',  az: 45,  el: 0 },   // baş sağa dönük, sol yanak görünür
  right90: { label: 'Sağ profil',  az: 90,  el: 0 },
  left45:  { label: 'Sol çapraz',  az: -45, el: 0 },   // baş sola dönük, sağ yanak görünür
  left90:  { label: 'Sol profil',  az: -90, el: 0 },
  bottom:  { label: 'Alt',         az: 0,   el: -65 },
};
const DISTANCE = 0.45; // metre

// Fark haritası renk skalası: 0 → açık sarı, DIFF_MAX_MM ve üstü → koyu kırmızı (lejant main.js'te aynı duraklar).
export const DIFF_MAX_MM = 4;
export const DIFF_STOPS = [[0, '#fde68a'], [0.35, '#f59e0b'], [0.7, '#dc2626'], [1, '#7f1d1d']];
const DIFF_RGB = DIFF_STOPS.map(([t, h]) => [t, new THREE.Color(h).convertSRGBToLinear()]);
function diffColor(t, out) {
  t = Math.min(1, Math.max(0, t));
  let k = 1;
  while (k < DIFF_RGB.length - 1 && t > DIFF_RGB[k][0]) k++;
  const [t0, a] = DIFF_RGB[k - 1], [t1, b] = DIFF_RGB[k];
  const u = (t - t0) / (t1 - t0 || 1);
  out[0] = a.r + (b.r - a.r) * u; out[1] = a.g + (b.g - a.g) * u; out[2] = a.b + (b.b - a.b) * u;
}

/**
 * Yumuşak köşe normalleri. GLB'de normal yok → GLTFLoader düz gölgeleme açar, her üçgen ayrı bir yüzey
 * gibi görünür (köşeli, "pikselli" görüntü). Doku için UV dikişlerinde köşeler kopyalandığından
 * computeVertexNormals dikişte çizgi bırakır; burada aynı konumdaki köşeler tek köşe sayılır.
 */
function smoothNormals(geom) {
  const pos = geom.attributes.position;
  const n = pos.count, p = pos.array;
  let weld = geom.userData.weld;
  if (!weld) {   // köşe → birleşik köşe (araçlar dikiş kopyalarını aynı oynattığı için bir kez yeterli)
    const map = new Map();
    weld = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const k = `${Math.round(p[i * 3] * 1e6)},${Math.round(p[i * 3 + 1] * 1e6)},${Math.round(p[i * 3 + 2] * 1e6)}`;
      let w = map.get(k);
      if (w === undefined) { w = map.size; map.set(k, w); }
      weld[i] = w;
    }
    geom.userData.weld = weld;
    geom.userData.weldCount = map.size;
  }
  const acc = new Float32Array(geom.userData.weldCount * 3);
  const idx = geom.index ? geom.index.array : null;
  const tri = idx ? idx.length / 3 : n / 3;
  for (let t = 0; t < tri; t++) {
    const a = idx ? idx[t * 3] : t * 3, b = idx ? idx[t * 3 + 1] : t * 3 + 1, c = idx ? idx[t * 3 + 2] : t * 3 + 2;
    const ux = p[b * 3] - p[a * 3], uy = p[b * 3 + 1] - p[a * 3 + 1], uz = p[b * 3 + 2] - p[a * 3 + 2];
    const vx = p[c * 3] - p[a * 3], vy = p[c * 3 + 1] - p[a * 3 + 1], vz = p[c * 3 + 2] - p[a * 3 + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;   // alanla ağırlıklı
    for (const v of [a, b, c]) {
      const w = weld[v] * 3;
      acc[w] += nx; acc[w + 1] += ny; acc[w + 2] += nz;
    }
  }
  let nrm = geom.attributes.normal;
  if (!nrm || nrm.count !== n) {
    nrm = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    geom.setAttribute('normal', nrm);
  }
  for (let i = 0; i < n; i++) {
    const w = weld[i] * 3;
    const l = Math.hypot(acc[w], acc[w + 1], acc[w + 2]) || 1;
    nrm.array[i * 3] = acc[w] / l; nrm.array[i * 3 + 1] = acc[w + 1] / l; nrm.array[i * 3 + 2] = acc[w + 2] / l;
  }
  nrm.needsUpdate = true;
}

export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1e2726);   // CSS --viewer (koyu)
  // Doku fotoğraftaki ışığı zaten taşıyor: sahne ışığı yüzün önünü dokunun kendi rengine yakın göstermeli,
  // yalnız şekil değişikliği okunacak kadar gölge eklemeli (eski 2.0 / 1.0 yüzü ~%60–70 parlaklıkta gösteriyordu).
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 3.0));
  const key = new THREE.DirectionalLight(0xffffff, 1.2);
  key.position.set(0.3, 0.5, 1);
  scene.add(key);

  const camera = new THREE.PerspectiveCamera(25, 1, 0.01, 10);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  let model = null;    // sonrası
  let before = null;   // öncesi
  let overlay = null;  // bölge vurgusu (sonrası mesh'inin çocuğu, aynı position dizisini paylaşır)
  let diff = null;     // fark haritası (F16): sonrası mesh'inin çocuğu, köşe renkleri öncesine göre mm farkı
  let diffOn = false;
  let target = new THREE.Vector3();
  let mode = 'split';  // 'split' yan yana · 'curtain' perde · 'single' yalnız sonrası · 'photo' fotoğrafla
  let curtain = 0.5;   // perde konumu (0–1, soldan)

  function resize() {
    const { clientWidth: w, clientHeight: h } = container;
    renderer.setSize(w, h);
  }
  new ResizeObserver(resize).observe(container);
  resize();

  function setView(id) {
    const v = VIEWS[id];
    const az = THREE.MathUtils.degToRad(v.az);
    const el = THREE.MathUtils.degToRad(v.el);
    const dir = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    camera.position.copy(target).addScaledVector(dir, DISTANCE);
    camera.up.set(0, 1, 0);
    controls.target.copy(target);
    controls.update();
  }

  async function load(url, anchors = {}) {
    const gltf = await new GLTFLoader().loadAsync(url);
    if (model) scene.remove(model);
    model = gltf.scene;
    // glTF'te metalik değer verilmezse 1 sayılır; ortam haritası olmadan model kararır → deri gibi mat yap
    const aniso = renderer.capabilities.getMaxAnisotropy();
    model.traverse((o) => {
      if (!o.isMesh) return;
      smoothNormals(o.geometry);
      for (const m of [].concat(o.material)) {
        if ('metalness' in m) m.metalness = 0;
        if ('roughness' in m) m.roughness = 0.75;
        m.flatShading = false;                       // GLTFLoader normalsiz modelde açıyor
        if (m.map) { m.map.anisotropy = aniso; m.map.needsUpdate = true; }   // yandan bakınca doku keskin kalır
        m.needsUpdate = true;
      }
    });
    scene.add(model);
    if (before) scene.remove(before);
    before = model.clone(true);
    before.traverse((o) => { if (o.isMesh) { o.geometry = o.geometry.clone(); o.geometry.userData = {}; } });
    scene.add(before);
    overlay = null;
    diff = null;
    target = anchors.tip ? new THREE.Vector3(...anchors.tip) : new THREE.Box3().setFromObject(model).getCenter(new THREE.Vector3());
    setView('front');
    if (diffOn) updateDiff();
    return model;
  }

  /** İlk mesh'in position dizisini döndürür (araçlar bunu değiştirir). */
  function getMesh() {
    let mesh = null;
    model?.traverse((o) => { if (!mesh && o.isMesh) mesh = o; });
    return mesh;
  }

  /** Bir bölgeyi sonrası modelinde ana renkle boyar (ağırlık = saydamlık); null → kapat. */
  function highlight(region) {
    const mesh = getMesh();
    if (!mesh) return;
    if (!overlay) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', mesh.geometry.attributes.position);
      if (mesh.geometry.index) g.setIndex(mesh.geometry.index);
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(mesh.geometry.attributes.position.count * 4), 4));
      overlay = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
        vertexColors: true, transparent: true, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
      }));
      overlay.renderOrder = 1;
      mesh.add(overlay);
    }
    const col = overlay.geometry.attributes.color;
    col.array.fill(0);
    if (region) {
      for (let k = 0; k < region.indices.length; k++) {
        const i = region.indices[k] * 4;
        col.array[i] = 0x77 / 255; col.array[i + 1] = 0xdd / 255; col.array[i + 2] = 0xe7 / 255;   // --primary
        col.array[i + 3] = 0.9 * region.weights[k];
      }
    }
    col.needsUpdate = true;
    overlay.visible = !!region && !diffOn;
  }

  // ---------- Fark haritası (F16): her köşenin öncesine göre yer değiştirmesi (mm) → renk ----------
  // Ölçek sabit (DIFF_MAX_MM): aynı renk her zaman aynı mm demektir. Değişmeyen yer boyanmaz (doku görünür).
  function beforeMesh() {
    let m = null;
    before?.traverse((o) => { if (!m && o.isMesh) m = o; });
    return m;
  }
  function updateDiff() {
    const mesh = getMesh(), base = beforeMesh();
    if (!mesh || !base) return;
    if (!diff) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', mesh.geometry.attributes.position);
      if (mesh.geometry.index) g.setIndex(mesh.geometry.index);
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(mesh.geometry.attributes.position.count * 4), 4));
      diff = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
        vertexColors: true, transparent: true, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
      }));
      diff.renderOrder = 2;
      mesh.add(diff);
    }
    const p = mesh.geometry.attributes.position.array, q = base.geometry.attributes.position.array;
    const col = diff.geometry.attributes.color, c = col.array, rgb = [0, 0, 0];
    for (let i = 0, n = p.length / 3; i < n; i++) {
      const mm = Math.hypot(p[i * 3] - q[i * 3], p[i * 3 + 1] - q[i * 3 + 1], p[i * 3 + 2] - q[i * 3 + 2]) * 1000;
      diffColor(mm / DIFF_MAX_MM, rgb);
      c[i * 4] = rgb[0]; c[i * 4 + 1] = rgb[1]; c[i * 4 + 2] = rgb[2];
      c[i * 4 + 3] = 0.9 * THREE.MathUtils.smoothstep(mm, 0.05, 0.5);   // < 0,05 mm boyanmaz
    }
    col.needsUpdate = true;
    diff.visible = diffOn;
  }
  function setDiff(on) {
    diffOn = on;
    if (on) updateDiff(); else if (diff) diff.visible = false;
    if (overlay) overlay.visible = !on && overlay.visible;   // bölge vurgusu fark haritasını örtmesin
  }

  /** Araçlar köşeleri değiştirdikten sonra gölgelemeyi günceller. */
  function refreshNormals() { const m = getMesh(); if (m) smoothNormals(m.geometry); if (diffOn) updateDiff(); }

  // ---------- Fotoğrafla: model, fotoğrafın oturtulmuş kamerasından; perdenin solu fotoğraf, sağı model ----------
  // Kamera arka uçtan (cameras.json, core/photo_cams.py): aynı açı, uzaklık ve odak → fark gerçek şekil farkıdır.
  const photoCam = new THREE.PerspectiveCamera(25, 1, 0.01, 10);
  const photoScene = new THREE.Scene();
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ toneMapped: false }));
  quad.position.z = -1;
  photoScene.add(quad);
  photoScene.background = new THREE.Color(0x1e2726);
  const texCache = new Map();
  let photo = null;   // { w, h, box: [x0, y0, x1, y1] modelin fotoğraftaki kutusu (px) }

  async function setPhotoView(cam, url) {
    let tex = texCache.get(url);
    if (!tex) {
      tex = await new THREE.TextureLoader().loadAsync(url);
      tex.colorSpace = THREE.SRGBColorSpace;
      texCache.set(url, tex);
    }
    quad.material.map = tex;
    quad.material.needsUpdate = true;
    photoCam.clearViewOffset();
    photoCam.fov = cam.fov;
    photoCam.aspect = cam.w / cam.h;
    photoCam.position.set(...cam.position);
    photoCam.up.set(...cam.up);
    photoCam.lookAt(new THREE.Vector3(...cam.target));
    photoCam.updateProjectionMatrix();
    photoCam.updateMatrixWorld();
    // Kırpma: modelin fotoğraftaki kutusu (yüz küçük kalmasın)
    const mesh = getMesh();
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    if (mesh) {
      mesh.updateMatrixWorld();
      const pos = mesh.geometry.attributes.position, v = new THREE.Vector3();
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld).project(photoCam);
        const x = (v.x + 1) / 2 * cam.w, y = (1 - v.y) / 2 * cam.h;
        box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y);
        box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y);
      }
    }
    photo = { w: cam.w, h: cam.h, box: Number.isFinite(box[0]) ? box : [0, 0, cam.w, cam.h] };
  }

  /** Kap oranında, modeli kenar payıyla saran ve fotoğrafın içinde kalan kırpma (px). */
  function photoCrop(aspect) {
    const [x0, y0, x1, y1] = photo.box;
    let ch = (y1 - y0) * 1.08, cw = ch * aspect;
    if (cw < (x1 - x0) * 1.08) { cw = (x1 - x0) * 1.08; ch = cw / aspect; }
    const k = Math.min(1, photo.w / cw, photo.h / ch);
    cw *= k; ch *= k;
    const cx = Math.min(Math.max((x0 + x1) / 2 - cw / 2, 0), photo.w - cw);
    const cy = Math.min(Math.max((y0 + y1) / 2 - ch / 2, 0), photo.h - ch);
    return [cx, cy, cw, ch];
  }

  function drawPhoto(w, h) {
    const [x, y, cw, ch] = photoCrop(w / h);
    photoCam.setViewOffset(photo.w, photo.h, x, y, cw, ch);
    const tex = quad.material.map;
    tex.repeat.set(cw / photo.w, ch / photo.h);
    tex.offset.set(x / photo.w, 1 - (y + ch) / photo.h);
    const sx = Math.round(w * curtain);
    renderer.setViewport(0, 0, w, h);
    renderer.setScissor(0, 0, sx, h);
    renderer.render(photoScene, quadCam);
    if (model) model.visible = true;
    if (before) before.visible = false;
    renderer.setScissor(sx, 0, w - sx, h);
    renderer.render(scene, photoCam);
  }

  function setMode(m) { mode = m; controls.enabled = m !== 'photo'; }
  function setCurtain(x) { curtain = Math.min(0.95, Math.max(0.05, x)); }

  function draw(x, y, w, h, show) {
    if (model) model.visible = show === 'after';
    if (before) before.visible = show === 'before';
    renderer.setViewport(x, y, w, h);
    renderer.setScissor(x, y, w, h);
    renderer.render(scene, camera);
  }

  renderer.setAnimationLoop(() => {
    controls.update();
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setScissorTest(true);
    const m = model && before ? mode : 'single';
    if (m === 'photo') {
      if (photo && quad.material.map) drawPhoto(w, h);
    } else if (m === 'split') {
      const half = Math.floor(w / 2);
      camera.aspect = half / h;
      camera.updateProjectionMatrix();
      draw(0, 0, half, h, 'before');
      draw(half, 0, w - half, h, 'after');
    } else {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (m === 'curtain') {
        const x = Math.round(w * curtain);
        renderer.setViewport(0, 0, w, h);
        for (const [sx, sw, show] of [[0, x, 'before'], [x, w - x, 'after']]) {
          if (model) model.visible = show === 'after';
          if (before) before.visible = show === 'before';
          renderer.setScissor(sx, 0, sw, h);
          renderer.render(scene, camera);
        }
      } else {
        draw(0, 0, w, h, 'after');
      }
    }
  });

  // ---------- Pafta (F17): sabit görünüm kamerasıyla tek kare ----------
  // Ana tuvale anlık çizip 2B tuvale kopyalar (preserveDrawingBuffer açık). Aynı görev içinde eski boyuta
  // döndüğü için ekranda titreme olmaz; bir sonraki karede döngü normal çizimi yapar.
  const snapCam = new THREE.PerspectiveCamera(25, 1, 0.01, 10);
  function snapshot(viewId, show, ctx, x, y, size) {
    const v = VIEWS[viewId];
    const az = THREE.MathUtils.degToRad(v.az), el = THREE.MathUtils.degToRad(v.el);
    const dir = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    snapCam.position.copy(target).addScaledVector(dir, DISTANCE);
    snapCam.up.set(0, 1, 0);
    snapCam.lookAt(target);
    snapCam.updateProjectionMatrix();
    const vis = [model?.visible, before?.visible, overlay?.visible, diff?.visible];
    if (model) model.visible = show === 'after';
    if (before) before.visible = show === 'before';
    if (overlay) overlay.visible = false;   // araç vurgusu ve fark haritası paftaya girmez
    if (diff) diff.visible = false;
    const pr = renderer.getPixelRatio(), sz = renderer.getSize(new THREE.Vector2());
    renderer.setPixelRatio(1);
    renderer.setSize(size, size, false);
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, size, size);
    renderer.render(scene, snapCam);
    ctx.drawImage(renderer.domElement, 0, 0, size, size, x, y, size, size);
    renderer.setPixelRatio(pr);
    renderer.setSize(sz.x, sz.y, false);
    if (model) model.visible = vis[0];
    if (before) before.visible = vis[1];
    if (overlay) overlay.visible = vis[2];
    if (diff) diff.visible = vis[3];
  }

  return { renderer, scene, camera, controls, load, setView, getMesh, highlight, setMode, setCurtain, refreshNormals, setPhotoView, snapshot, setDiff };
}
