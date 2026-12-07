// The live views: MuJoCo's WebAssembly build places the scene from a recorded qpos row, three.js draws it.
// A scene is the kinematic twin (twin.mjb: bodies, joints, geom frames, cameras) plus scene.json (what each
// visible geom looks like). This is a WebGL drawing of the simulator's state, not the simulator's own render:
// the images the model saw are the recorded frames, shown next to it.
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls.js";
import loadMujoco from "./vendor/mujoco/mujoco.js";

// MuJoCo lights and shades colours as given and writes them out without gamma; so does this view.
THREE.ColorManagement.enabled = false;

let mujocoModule = null;
export async function loadEngine() {
  if (!mujocoModule) mujocoModule = await loadMujoco();
  return mujocoModule;
}

async function fetchBytes(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const TYPED = { float32: Float32Array, int8: Int8Array, uint32: Uint32Array };

function meshGeometry(raw, layout) {
  const view = (key) => {
    const l = layout[key];
    return new TYPED[l.dtype](raw.buffer, raw.byteOffset + l.offset, l.count);
  };
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(view("position"), 3));
  g.setAttribute("normal", new THREE.BufferAttribute(view("normal"), 3, true));
  if (layout.uv) g.setAttribute("uv", new THREE.BufferAttribute(view("uv"), 2));
  g.setIndex(new THREE.BufferAttribute(view("index"), 1));
  return g;
}

function primitiveGeometry(geom) {
  const [a, b, c] = geom.size;
  switch (geom.type) {
    case "plane": return new THREE.PlaneGeometry(2 * (a || 5), 2 * (b || 5));
    case "sphere": return new THREE.SphereGeometry(a, 24, 16);
    case "ellipsoid": return new THREE.SphereGeometry(1, 24, 16).scale(a, b, c);
    case "capsule": return new THREE.CapsuleGeometry(a, 2 * b, 8, 16).rotateX(Math.PI / 2);
    case "cylinder": return new THREE.CylinderGeometry(a, a, 2 * b, 24).rotateX(Math.PI / 2);
    case "box": return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    default: return null;
  }
}

function material(geom, scene, textures) {
  const m = geom.material !== undefined ? scene.materials[String(geom.material)] : null;
  const rgba = m ? m.rgba : geom.rgba;
  const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
  const params = {
    color,
    transparent: rgba[3] < 1,
    opacity: rgba[3],
    specular: new THREE.Color(1, 1, 1).multiplyScalar(m ? m.specular * 0.5 : 0.25),
    shininess: m ? Math.max(1, m.shininess * 128) : 30,
    emissive: color.clone().multiplyScalar(m ? m.emission : 0),
  };
  if (m && m.texture) {
    const tex = textures.get(m.texture);
    if (geom.type === "plane" || geom.type === "box") {
      const t = tex.clone();
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      const [rx, ry] = m.texrepeat;
      t.repeat.set(m.texuniform && geom.type === "plane" ? rx * geom.size[0] : rx, m.texuniform && geom.type === "plane" ? ry * geom.size[1] : ry);
      t.needsUpdate = true;
      params.map = t;
    } else {
      params.map = tex;
    }
  }
  return new THREE.MeshPhongMaterial(params);
}

// One loaded scene: the twin in MuJoCo, one three.js object per visible geom.
export class Scene {
  static async load(base, assetsBase, progress) {
    const mj = await loadEngine();
    const spec = await (await fetch(`${base}/scene.json`)).json();
    const files = [`${base}/${spec.twin}`,
      ...Object.values(spec.meshes).map((m) => `${assetsBase}/${m.file}`),
      ...new Set(Object.values(spec.materials).filter((m) => m.texture).map((m) => `${assetsBase}/${m.texture}`))];
    let done = 0, bytes = 0;
    const tick = (n) => { bytes += n; progress({ done, total: files.length, bytes }); };
    const fileDone = () => { done += 1; progress({ done, total: files.length, bytes }); };
    const twinBytes = await fetchBytes(files[0], tick); fileDone();
    const vfs = new mj.MjVFS();
    vfs.addBuffer("twin.mjb", twinBytes);
    const model = mj.MjModel.from_binary_path("twin.mjb", vfs);
    vfs.delete();
    const data = new mj.MjData(model);
    const meshes = new Map();
    const textures = new Map();
    const loader = new THREE.TextureLoader();
    await Promise.all([
      ...Object.entries(spec.meshes).map(async ([id, m]) => {
        const raw = await gunzip(await fetchBytes(`${assetsBase}/${m.file}`, tick));
        meshes.set(id, meshGeometry(raw, m.layout));
        fileDone();
      }),
      ...[...new Set(Object.values(spec.materials).filter((m) => m.texture).map((m) => m.texture))].map(async (file) => {
        const blob = new Blob([await fetchBytes(`${assetsBase}/${file}`, tick)]);
        const tex = await loader.loadAsync(URL.createObjectURL(blob));
        tex.colorSpace = THREE.NoColorSpace;
        tex.flipY = false;  // MuJoCo stores texture row 0 at v = 0
        textures.set(file, tex);
        fileDone();
      }),
    ]);
    return new Scene(mj, spec, model, data, meshes, textures, bytes);
  }

  constructor(mj, spec, model, data, meshes, textures, bytes) {
    Object.assign(this, { mj, spec, model, data, bytes });
    this.root = new THREE.Group();
    this.objects = [];
    for (const geom of spec.geoms) {
      const shape = geom.type === "mesh" ? meshes.get(String(geom.mesh)) : primitiveGeometry(geom);
      if (!shape) continue;
      const obj = new THREE.Mesh(shape, material(geom, spec, textures));
      obj.matrixAutoUpdate = false;
      obj.castShadow = geom.type !== "plane";
      obj.receiveShadow = true;
      this.root.add(obj);
      this.objects.push([geom.id, obj]);
    }
  }

  // Set the twin's qpos to one recorded row, run mj_forward, move every drawn geom. Returns mj_forward's ms.
  setQpos(row) {
    const t0 = performance.now();
    this.data.qpos.set(row);
    this.mj.mj_forward(this.model, this.data);
    const ms = performance.now() - t0;
    const xpos = this.data.geom_xpos, xmat = this.data.geom_xmat;
    const m4 = new THREE.Matrix4();
    for (const [id, obj] of this.objects) {
      const p = 3 * id, r = 9 * id;
      m4.set(xmat[r], xmat[r + 1], xmat[r + 2], xpos[p],
        xmat[r + 3], xmat[r + 4], xmat[r + 5], xpos[p + 1],
        xmat[r + 6], xmat[r + 7], xmat[r + 8], xpos[p + 2],
        0, 0, 0, 1);
      obj.matrix.copy(m4);
      obj.matrixWorldNeedsUpdate = true;
    }
    return ms;
  }

  // World pose of a model camera (MuJoCo and three.js cameras both look down -z with y up).
  cameraMatrix(camId) {
    const p = this.data.cam_xpos, r = this.data.cam_xmat, i = 3 * camId, j = 9 * camId;
    return new THREE.Matrix4().set(r[j], r[j + 1], r[j + 2], p[i],
      r[j + 3], r[j + 4], r[j + 5], p[i + 1],
      r[j + 6], r[j + 7], r[j + 8], p[i + 2],
      0, 0, 0, 1);
  }

  dispose() {
    this.data.delete();
    this.model.delete();
  }
}

// One WebGL canvas under the whole viewport. Each view that shows a WebGL drawing names an element and a
// camera; draw() renders every visible one into that element's rectangle (a free orbit camera, or a model
// camera letterboxed to its 4:3 image).
export class GLViews {
  constructor(canvas, viewport) {
    this.canvas = canvas;
    this.viewport = viewport;
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (e) {
      // No WebGL here: recorded frames, text, plots and the timeline still work; drawn views say why not.
      this.failed = e.message || String(e);
      this.targets = [];
      return;
    }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;  // one shadow pass per state, shared by every view
    this.three = new THREE.Scene();
    this.background = new THREE.Color(0x1b1f24);
    this.ambient = new THREE.AmbientLight(0xffffff, 1);
    this.sun = new THREE.DirectionalLight(0xffffff, 1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.1, far: 4 });
    this.sun.shadow.bias = -0.0005;
    this.three.add(this.ambient, this.sun, this.sun.target);
    this.free = new THREE.PerspectiveCamera(45, 4 / 3, 0.01, 50);
    this.free.up.set(0, 0, 1);
    this.fixed = new THREE.PerspectiveCamera(45, 4 / 3, 0.01, 50);
    this.fixed.matrixAutoUpdate = false;
    this.targets = [];  // {el, camera: "free" | model camera name}
    this.controls = null;
    this.pending = false;
    new ResizeObserver(() => this.request()).observe(viewport);
  }

  // The free camera orbits with pointer input on ``el`` (the 3D view's body).
  attachControls(el) {
    if (this.failed) return;
    this.controls = new OrbitControls(this.free, el);
    this.controls.addEventListener("change", () => this.request());
  }

  setScene(scene) {
    if (this.failed) { this.scene = scene; return; }
    if (this.scene) this.three.remove(this.scene.root);
    this.scene = scene;
    this.three.add(scene.root);
    const l = scene.spec.light;
    this.ambient.intensity = (l.headlight_ambient[0] + l.ambient[0]) * Math.PI;
    this.sun.color.setRGB(l.diffuse[0], l.diffuse[1], l.diffuse[2]);
    this.sun.intensity = Math.PI;
    this.sun.position.set(...l.pos);
    this.sun.target.position.set(l.pos[0] + l.dir[0], l.pos[1] + l.dir[1], l.pos[2] + l.dir[2]);
  }

  // The free camera behind and above the model's top camera, looking where it looks.
  frameFrom(name) {
    if (this.failed) return;
    const cam = this.scene && this.scene.spec.cameras.find((c) => c.name === name);
    if (!cam || !this.controls) return;
    const m = this.scene.cameraMatrix(cam.id);
    const pos = new THREE.Vector3().setFromMatrixPosition(m);
    const forward = new THREE.Vector3(-m.elements[8], -m.elements[9], -m.elements[10]);
    this.controls.target.copy(pos).addScaledVector(forward, 0.9);
    this.free.position.copy(pos).addScaledVector(forward, -0.35);
    this.controls.update();
  }

  modelCamera(name, aspect) {
    const cam = this.scene.spec.cameras.find((c) => c.name === name);
    if (!cam) return null;
    const out = this.fixed;
    out.fov = cam.fovy; out.aspect = aspect; out.updateProjectionMatrix();
    out.matrix.copy(this.scene.cameraMatrix(cam.id));
    out.matrixWorld.copy(out.matrix);
    out.matrixWorldInverse.copy(out.matrix).invert();
    return out;
  }

  request() {
    if (this.pending || this.failed) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.draw(); });
  }

  draw() {
    const r = this.renderer;
    const vp = this.viewport.getBoundingClientRect();
    const w = Math.max(1, Math.round(vp.width)), h = Math.max(1, Math.round(vp.height));
    const size = r.getSize(new THREE.Vector2());
    if (size.x !== w || size.y !== h) r.setSize(w, h, false);
    r.setScissorTest(false);
    r.clear();
    if (!this.scene) return 0;
    const t0 = performance.now();
    r.shadowMap.needsUpdate = true;
    r.setScissorTest(true);
    const maxed = this.viewport.querySelector(".view.max");
    for (const t of this.targets) {
      if (!t.enabled || (maxed && !maxed.contains(t.el))) continue;
      const b = t.el.getBoundingClientRect();
      if (b.width < 2 || b.height < 2) continue;
      let x = b.left - vp.left, y = b.top - vp.top, bw = b.width, bh = b.height;
      let camera;
      if (t.camera === "free") {
        camera = this.free;
        camera.aspect = bw / bh; camera.updateProjectionMatrix();
      } else {
        const fit = Math.min(bw / 640, bh / 480);  // letterbox to the model camera's 4:3 image
        const fw = 640 * fit, fh = 480 * fit;
        x += (bw - fw) / 2; y += (bh - fh) / 2; bw = fw; bh = fh;
        camera = this.modelCamera(t.camera, 4 / 3);
        if (!camera) continue;
      }
      const yy = h - y - bh;
      r.setViewport(x, yy, bw, bh); r.setScissor(x, yy, bw, bh);
      r.setClearColor(this.background, 1); r.clear();
      r.render(this.three, camera);
    }
    r.setScissorTest(false);
    r.setClearColor(0x000000, 0);
    return performance.now() - t0;
  }
}

// A recorded state timeline: times[n] then qpos[n][nq], float32, gzipped.
export async function loadTimeline(url, nq, progress) {
  const raw = await gunzip(await fetchBytes(url, (n) => progress(n)));
  const all = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  const n = all.length / (nq + 1);
  if (!Number.isInteger(n)) throw new Error(`timeline size ${all.length} is not a multiple of nq+1=${nq + 1}`);
  return { n, nq, times: all.subarray(0, n), row: (i) => all.subarray(n + i * nq, n + (i + 1) * nq) };
}

// A state timeline that grows as a live session runs cells (same interface as loadTimeline's).
export class GrowingTimeline {
  constructor(nq) {
    this.nq = nq;
    this.n = 0;
    this.buffer = { times: new Float32Array(1024), qpos: new Float32Array(1024 * nq) };
  }
  get times() { return this.buffer.times.subarray(0, this.n); }
  row(i) { return this.buffer.qpos.subarray(i * this.nq, (i + 1) * this.nq); }
  // times: seconds; qpos: base64 of little-endian float32 rows
  append(times, qposB64) {
    const raw = Uint8Array.from(atob(qposB64), (c) => c.charCodeAt(0));
    const rows = new Float32Array(raw.buffer, 0, raw.byteLength / 4);
    const need = this.n + times.length;
    if (need > this.buffer.times.length) {
      const cap = Math.max(need, this.buffer.times.length * 2);
      const t = new Float32Array(cap); t.set(this.buffer.times.subarray(0, this.n));
      const q = new Float32Array(cap * this.nq); q.set(this.buffer.qpos.subarray(0, this.n * this.nq));
      this.buffer = { times: t, qpos: q };
    }
    this.buffer.times.set(times, this.n);
    this.buffer.qpos.set(rows, this.n * this.nq);
    this.n = need;
  }
}
