// Shared helpers for every chapter: palette, materials, geometry, flow particles, formatting.
// Chapters import from here so the whole world reads as one system.
import * as THREE from 'three';

// ---------------------------------------------------------------------------------------------
// Colour. Categorical slots validated on the dark surface #0e131c (dataviz validator: all six
// checks pass; worst adjacent CVD dE 8.4). Text never wears these colours: labels stay in ink.
// ---------------------------------------------------------------------------------------------
export const INK = { ink: '#f0efec', ink2: '#c3c2b7', muted: '#898781', grid: '#2c2c2a', axis: '#383835', bg: '#0e131c' };
export const SLOTS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#0ca30c', '#9085e9', '#e66767'];

export const FAMILY_ORDER = ['claude', 'gemini', 'glm', 'gpt', 'kimi', 'qwen'];
export const FAMILY_COLORS = Object.fromEntries(FAMILY_ORDER.map((f, i) => [f, SLOTS[i]]));
export const FAMILY_NAMES = { claude: 'Claude', gemini: 'Gemini', glm: 'GLM', gpt: 'GPT', kimi: 'Kimi', qwen: 'Qwen' };

// The five base members of V18, in blend order. Colours are their own categorical set
// (members and families never share one view's legend).
export const MEMBERS = [
  { key: 'svm', short: 'SVM', name: 'TF-IDF + stylometry SVM', color: SLOTS[0] },
  { key: 'q14', short: 'Qwen3-14B', name: 'Qwen3-14B LoRA', color: SLOTS[1] },
  { key: 'mbert', short: 'ModernBERT', name: 'ModernBERT-large', color: SLOTS[2] },
  { key: 'q8', short: 'Q-Emb-8B', name: 'Qwen3-Embedding-8B expert', color: SLOTS[3] },
  { key: 'wemm4', short: 'WeMM-4B', name: 'WeMM-Embedding-4B expert', color: SLOTS[4] },
];
export const MEMBER_BY_KEY = Object.fromEntries(MEMBERS.map((m) => [m.key, m]));
export const GLM_COLOR = SLOTS[6]; // violet: the GLM-5.3 likelihood stage
export const BLEND_COLOR = '#f0efec'; // the blend itself is drawn in ink white

// Sequential ramp (one hue, blue) for magnitudes, dark (near zero) -> light (high) on the dark scene.
export const SEQ = ['#104281', '#184f95', '#1c5cab', '#256abf', '#2a78d6', '#3987e5', '#5598e7', '#6da7ec', '#86b6ef', '#9ec5f4', '#b7d3f6', '#cde2fb'];
export function seqColor(t) {
  const x = Math.min(1, Math.max(0, t)) * (SEQ.length - 1);
  const i = Math.floor(x);
  const a = new THREE.Color(SEQ[i]);
  const b = new THREE.Color(SEQ[Math.min(SEQ.length - 1, i + 1)]);
  return a.lerp(b, x - i);
}

export const color = (hex) => new THREE.Color(hex);

// ---------------------------------------------------------------------------------------------
// Materials and geometry
// ---------------------------------------------------------------------------------------------
// Lit material with a little self-light so colours stay readable in the dark scene.
// glow > 0.6 starts to catch the bloom pass; keep big surfaces below that.
export function mat(hex, { glow = 0.25, opacity = 1, roughness = 0.55, metalness = 0.1, side = THREE.FrontSide } = {}) {
  const c = new THREE.Color(hex);
  return new THREE.MeshStandardMaterial({
    color: c, emissive: c, emissiveIntensity: glow, roughness, metalness,
    transparent: opacity < 1, opacity, depthWrite: opacity >= 1, side,
  });
}
// Unlit, for lines, glows and data marks that must keep their exact colour.
export function flat(hex, { opacity = 1, additive = false } = {}) {
  return new THREE.MeshBasicMaterial({
    color: new THREE.Color(hex), transparent: opacity < 1 || additive, opacity,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending, depthWrite: !(opacity < 1 || additive),
  });
}

// A box whose base sits at y = 0 (so scale.y grows it upward). Shared geometry: do not dispose.
export const UNIT_BOX = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
export const UNIT_BOX_CENTRED = new THREE.BoxGeometry(1, 1, 1);
export function bar(w, h, d, hex, opts) {
  const m = new THREE.Mesh(UNIT_BOX, mat(hex, opts));
  m.scale.set(w, Math.max(h, 1e-3), d);
  return m;
}
// Rounded slab (a layer, a card, a chip). Base at y = 0.
export function slab(w, h, d, hex, { radius = 0.12, ...opts } = {}) {
  const shape = new THREE.Shape();
  const r = Math.min(radius, w / 2, d / 2);
  shape.moveTo(-w / 2 + r, -d / 2);
  shape.lineTo(w / 2 - r, -d / 2); shape.quadraticCurveTo(w / 2, -d / 2, w / 2, -d / 2 + r);
  shape.lineTo(w / 2, d / 2 - r); shape.quadraticCurveTo(w / 2, d / 2, w / 2 - r, d / 2);
  shape.lineTo(-w / 2 + r, d / 2); shape.quadraticCurveTo(-w / 2, d / 2, -w / 2, d / 2 - r);
  shape.lineTo(-w / 2, -d / 2 + r); shape.quadraticCurveTo(-w / 2, -d / 2, -w / 2 + r, -d / 2);
  const g = new THREE.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false, curveSegments: 4 });
  g.rotateX(-Math.PI / 2); // extrude along +y
  return new THREE.Mesh(g, mat(hex, opts));
}

// Thin line through points (array of Vector3 or [x,y,z]).
export function line(points, hex = INK.muted, { opacity = 0.6, dashed = false } = {}) {
  const pts = points.map((p) => (p.isVector3 ? p : new THREE.Vector3(...p)));
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  const m = dashed
    ? new THREE.LineDashedMaterial({ color: hex, transparent: true, opacity, dashSize: 0.6, gapSize: 0.4 })
    : new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity });
  const l = new THREE.Line(g, m);
  if (dashed) l.computeLineDistances();
  return l;
}

// Tube along a smooth curve; returns { mesh, curve }.
export function tube(points, radius = 0.15, hex = INK.ink2, { opacity = 0.35, glow = 0.4, segments = 64 } = {}) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => (p.isVector3 ? p : new THREE.Vector3(...p))));
  const g = new THREE.TubeGeometry(curve, segments, radius, 8, false);
  const mesh = new THREE.Mesh(g, mat(hex, { glow, opacity }));
  return { mesh, curve };
}

// Soft round glow sprite (additive). size in world units.
let _glowTex = null;
export function glowTexture() {
  if (_glowTex) return _glowTex;
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, 'rgba(255,255,255,1)');
  grd.addColorStop(0.25, 'rgba(255,255,255,0.55)');
  grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  _glowTex = new THREE.CanvasTexture(c);
  _glowTex.colorSpace = THREE.SRGBColorSpace;
  return _glowTex;
}
export function glow(hex, size = 2, opacity = 0.8) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({
    map: glowTexture(), color: new THREE.Color(hex), transparent: true, opacity,
    blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  s.scale.set(size, size, 1);
  return s;
}

// Particles that travel along a curve (THREE.Curve, e.g. from tube()). Call .update(t) each frame.
// speed: curve lengths per second. jitter: random radial offset in world units.
export function flow(curve, { count = 40, hex = INK.ink, size = 0.35, speed = 0.12, jitter = 0.15, opacity = 0.9, seed = 1 } = {}) {
  const rand = mulberry32(seed);
  const pos = new Float32Array(count * 3);
  const offs = Array.from({ length: count }, () => ({ u: rand(), j: new THREE.Vector3((rand() - 0.5) * 2 * jitter, (rand() - 0.5) * 2 * jitter, (rand() - 0.5) * 2 * jitter) }));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const m = new THREE.PointsMaterial({
    map: glowTexture(), color: new THREE.Color(hex), size, sizeAttenuation: true, transparent: true, opacity,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const points = new THREE.Points(geo, m);
  points.frustumCulled = false;
  const p = new THREE.Vector3();
  points.userData.update = (t) => {
    for (let i = 0; i < count; i++) {
      const u = (offs[i].u + t * speed) % 1;
      curve.getPointAt(u, p).add(offs[i].j);
      pos[i * 3] = p.x; pos[i * 3 + 1] = p.y; pos[i * 3 + 2] = p.z;
    }
    geo.attributes.position.needsUpdate = true;
  };
  points.userData.update(0);
  return points;
}

// Text drawn into a texture on a plane, for text that must live *in* the scene (floor
// lettering, engraved titles). Prefer ctx.label() for anything a reader must read.
export function textPlane(text, { size = 1, hex = INK.ink2, weight = 600, font = 'system-ui, sans-serif' } = {}) {
  const c = document.createElement('canvas');
  const g = c.getContext('2d');
  const px = 64;
  g.font = `${weight} ${px}px ${font}`;
  const w = Math.ceil(g.measureText(text).width) + 16;
  c.width = w; c.height = px * 1.4;
  g.font = `${weight} ${px}px ${font}`;
  g.fillStyle = hex; g.textBaseline = 'middle';
  g.fillText(text, 8, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const aspect = c.width / c.height;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(size * aspect, size), new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
  return mesh;
}

// ---------------------------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------------------------
export const ease = {
  linear: (t) => t,
  inOutCubic: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  outCubic: (t) => 1 - Math.pow(1 - t, 3),
  outBack: (t) => { const c1 = 1.4, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); },
};
export const lerp = (a, b, t) => a + (b - a) * t;
export const clamp01 = (t) => Math.min(1, Math.max(0, t));
// Smoothly approach a target each frame (frame-rate independent). rate ~ 4-10.
export const damp = (current, target, rate, dt) => lerp(current, target, 1 - Math.exp(-rate * dt));

// Deterministic random numbers, so scenes look the same on every load.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------------------------
// Formatting and panel HTML
// ---------------------------------------------------------------------------------------------
export const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? '–' : Number(x).toFixed(d));
export const pct = (x, d = 0) => (x == null ? '–' : `${(100 * x).toFixed(d)}%`);
export const signed = (x, d = 3) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`;
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// Accessible data table (the alternative to every chart). rows: arrays of cells (strings/numbers).
export function table(caption, headers, rows) {
  const th = headers.map((h) => `<th scope="col">${esc(h)}</th>`).join('');
  const body = rows.map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th scope="row">${esc(c)}</th>` : `<td>${esc(c)}</td>`)).join('')}</tr>`).join('');
  return `<table><caption>${esc(caption)}</caption><thead><tr>${th}</tr></thead><tbody>${body}</tbody></table>`;
}
// Legend list: items [{label, color}]
export function legend(items) {
  return `<ul class="legend">${items.map((i) => `<li><i style="background:${i.color}"></i>${esc(i.label)}</li>`).join('')}</ul>`;
}
// Tooltip body helper: title + rows of [name, value]
export function tip(title, rows = []) {
  return `<strong>${esc(title)}</strong>${rows.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join('')}`;
}

// Family of a label, e.g. 'gpt-5.6-luna' -> 'gpt', 'qwen3.8-max' -> 'qwen'.
export const familyOf = (label) => label.split('-')[0].replace(/[0-9.]+$/, '');
