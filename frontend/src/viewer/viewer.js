// Three.js görüntüleyici: GLB yükleme, döndürme/yakınlaştırma (F5), 6 standart görünüm (F10). Sahibi: C.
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
  scene.background = new THREE.Color(0xe9e9e6);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x888888, 2.0));
  const key = new THREE.DirectionalLight(0xffffff, 1.0);
  key.position.set(0.3, 0.5, 1);
  scene.add(key);

  const camera = new THREE.PerspectiveCamera(25, 1, 0.01, 10);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  let model = null;
  let target = new THREE.Vector3();

  function resize() {
    const { clientWidth: w, clientHeight: h } = container;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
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

  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });

  return { renderer, scene, camera, controls, load, setView, getMesh };
}
