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

export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe9edec);   // CSS --viewer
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
  let target = new THREE.Vector3();
  let mode = 'split';  // 'split' yan yana · 'curtain' perde · 'single' yalnız sonrası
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
    model.traverse((o) => {
      if (!o.isMesh) return;
      for (const m of [].concat(o.material)) {
        if ('metalness' in m) m.metalness = 0;
        if ('roughness' in m) m.roughness = 0.75;
      }
    });
    scene.add(model);
    if (before) scene.remove(before);
    before = model.clone(true);
    before.traverse((o) => { if (o.isMesh) o.geometry = o.geometry.clone(); });
    scene.add(before);
    overlay = null;
    target = anchors.tip ? new THREE.Vector3(...anchors.tip) : new THREE.Box3().setFromObject(model).getCenter(new THREE.Vector3());
    setView('front');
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
    overlay.visible = !!region;
  }

  function setMode(m) { mode = m; }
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
    if (m === 'split') {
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

  return { renderer, scene, camera, controls, load, setView, getMesh, highlight, setMode, setCurtain };
}
