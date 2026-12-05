// App shell: one three.js world, nine chapters laid out along the x axis. Each chapter is a module in
// ./chapters/<id>.js whose default export has build(ctx) (see ./chapters/README.md for the contract).
// The shell owns the renderer, the camera flights between chapters, hover/click picking, the 3D
// labels, the description panel, keyboard and URL-hash navigation.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import * as kit from './kit.js';

// id, nav title (a chapter module may refine its title; the nav keeps this short one)
export const CHAPTERS = [
  ['intro', 'Who wrote it?'],
  ['members', 'Five judges'],
  ['skyline', 'Who catches whom'],
  ['blend', 'The blend'],
  ['glm', 'The GLM gate'],
  ['verdict', 'The verdict'],
  ['validation', 'Measuring it'],
  ['hardware', 'Two T4s, nine hours'],
  ['journey', '0.537 → 0.705'],
];
const SPACING = 150; // world units between chapter origins along x

const params = new URLSearchParams(location.search);
const DEBUG = params.has('debug');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const data = window.NTL3D;

const debug = (window.__ntl3d = { ready: false, errors: [], chapter: null, chapters: CHAPTERS.map((c) => c[0]), built: {} });
const report = (where, err) => {
  console.error(`[ntl3d] ${where}:`, err);
  debug.errors.push(`${where}: ${err && err.stack ? err.stack.split('\n').slice(0, 3).join(' | ') : err}`);
};
window.addEventListener('error', (e) => {
  // OrbitControls' setPointerCapture fails for synthetic (scripted) pointer events: not an app error
  if (/setPointerCapture/.test(String(e.message))) return;
  report('window', e.error || e.message);
});
window.addEventListener('unhandledrejection', (e) => report('promise', e.reason));

// ---------------------------------------------------------------------------------------------
// Renderer, scene, camera
// ---------------------------------------------------------------------------------------------
const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(kit.INK.bg);
scene.fog = new THREE.FogExp2(kit.INK.bg, 0.0055);

const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(0, 30, 80);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(innerWidth, innerHeight);
labelRenderer.domElement.className = 'labels';
document.getElementById('stage').appendChild(labelRenderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 6;
controls.maxDistance = 190;
controls.maxPolarAngle = Math.PI * 0.495;
controls.screenSpacePanning = true;

const useBloom = params.get('bloom') !== '0';
let composer = null;
if (useBloom) {
  composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.55, 0.55, 0.82));
  composer.addPass(new OutputPass());
}

// lights shared by every chapter
scene.add(new THREE.HemisphereLight(0xc8d8ff, 0x1a1a19, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(60, 120, 80);
scene.add(sun);
scene.add(new THREE.AmbientLight(0xffffff, 0.15));

// floor: a faint grid under the whole path, plus a dust of distant points for depth
{
  const len = SPACING * (CHAPTERS.length + 1);
  const grid = new THREE.GridHelper(len * 1.4, Math.round(len / 5), kit.INK.axis, kit.INK.grid);
  grid.position.set((SPACING * (CHAPTERS.length - 1)) / 2, -0.02, 0);
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  grid.material.depthWrite = false;
  scene.add(grid);
  const rand = kit.mulberry32(7);
  const n = 1800;
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = -200 + rand() * (len + 400);
    pos[i * 3 + 1] = 20 + rand() * 260;
    pos[i * 3 + 2] = -420 + rand() * 840;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const dust = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8aa0c8, size: 0.9, sizeAttenuation: true, transparent: true, opacity: 0.45, depthWrite: false }));
  scene.add(dust);
}

// ---------------------------------------------------------------------------------------------
// Chapters
// ---------------------------------------------------------------------------------------------
const chapters = []; // { id, title, index, origin, group, labels, pickables, api, error }
let active = -1;
let leaving = -1;
let userMoved = false; // the reader orbited/zoomed since arriving: a resize keeps their camera
let refitPending = false; // a resize happened mid-flight: re-fit the view when it lands
let mounting = false; // a chapter's mount() is running (details it restores do not scroll the panel)
let flight = null; // { from: {pos,target}, to: {pos,target}, t0, dur }

const panel = {
  root: document.getElementById('panel'),
  kicker: document.getElementById('p-kicker'),
  title: document.getElementById('p-title'),
  lede: document.getElementById('p-lede'),
  stats: document.getElementById('p-stats'),
  body: document.getElementById('p-body'),
  detail: document.getElementById('p-detail'),
  tableWrap: document.getElementById('p-table-wrap'),
  table: document.getElementById('p-table'),
  count: document.getElementById('p-count'),
};

function makeCtx(ch) {
  const ctx = {
    THREE, kit, data, id: ch.id, index: ch.index, origin: ch.origin.clone(), reducedMotion, debug: DEBUG,
    // A 3D label (DOM, always crisp). html is trusted markup; cls adds .lbl modifiers ('small', 'big', 'box', 'title', 'muted', 'num').
    label(html, { cls = '', at = null } = {}) {
      const wrap = document.createElement('div');
      wrap.className = `lbl-wrap ch-${ch.id}`;
      const inner = document.createElement('div');
      inner.className = `lbl ${cls}`.trim();
      inner.innerHTML = html;
      wrap.appendChild(inner);
      const obj = new CSS2DObject(wrap);
      obj.center.set(0.5, 0.5);
      if (at) obj.position.set(...at);
      obj.userData.inner = inner;
      ch.labels.push(obj);
      if (ch.index === active) wrap.classList.add('on');
      return obj;
    },
    // Register an object for hover tooltips / clicks. tip(hit) and onClick(hit) receive the
    // raycast intersection (hit.object, hit.instanceId, hit.point, hit.index for Points).
    pickable(object, { tip = null, onClick = null, onHover = null } = {}) {
      object.userData.pick = { tip, onClick, onHover };
      ch.pickables.push(object);
      return object;
    },
    // Show (html) or clear (null) the detail block under the panel body.
    setDetail(html) {
      if (ch.index !== active) return;
      const lost = panel.detail.contains(document.activeElement);
      panel.detail.hidden = !html;
      panel.detail.innerHTML = html || '';
      if (lost) panel.root.focus({ preventScroll: true }); // the focused control was replaced
      // a clicked detail lands under a long body: bring it into view (not when restored by mount,
      // so a reader arriving at the chapter starts at the top of its text)
      if (html && !mounting) panel.detail.scrollIntoView({ block: 'nearest', behavior: reducedMotion ? 'auto' : 'smooth' });
    },
    refreshPanel() { if (ch.index === active) renderPanel(ch); },
    // Fly the camera to a view relative to this chapter's origin. The shell re-reads `view` on a
    // resize, so a chapter that flies elsewhere should keep `view` pointing at where it flew.
    flyTo(view, dur = 1.4) { if (ch.index === active) fly(worldView(ch, view), reducedMotion ? 0 : dur); },
    // Stop the current camera flight where it is and hand the camera back to the reader.
    cancelFlight() {
      if (ch.index !== active || !flight) return;
      flight = null;
      land();
    },
    announce,
  };
  return ctx;
}

function worldView(ch, view) {
  const o = ch.origin;
  return {
    pos: new THREE.Vector3(...view.position).add(o),
    target: new THREE.Vector3(...view.target).add(o),
  };
}

async function buildAll() {
  const nav = document.getElementById('chapters');
  CHAPTERS.forEach(([id, title], index) => {
    const ch = { id, title, index, origin: new THREE.Vector3(index * SPACING, 0, 0), group: new THREE.Group(), labels: [], pickables: [], api: null, error: null };
    ch.group.name = `chapter:${id}`;
    ch.group.position.copy(ch.origin);
    scene.add(ch.group);
    chapters.push(ch);
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = `<span class="num" aria-hidden="true">${index + 1}</span>${kit.esc(title)}`;
    b.setAttribute('aria-label', `Chapter ${index + 1}: ${title}`);
    b.addEventListener('click', () => go(index));
    ch.navButton = b;
    li.appendChild(b);
    nav.appendChild(li);
  });

  await Promise.all(chapters.map(async (ch) => {
    try {
      // ?debug loads chapter modules fresh, so an edit shows on the next reload
      const mod = await import(`./chapters/${ch.id}.js${DEBUG ? `?t=${Date.now()}` : ''}`);
      const def = mod.default;
      const api = await def.build(makeCtx(ch));
      if (!api || !api.group || !api.view) throw new Error('build(ctx) must return { group, view, panel }');
      ch.api = api;
      ch.kicker = def.kicker || '';
      ch.fullTitle = def.title || ch.title;
      ch.group.add(api.group);
      for (const l of ch.labels) if (!l.parent) ch.group.add(l); // labels the chapter forgot to attach
      api.update?.(0, 0);
      debug.built[ch.id] = true;
    } catch (err) {
      ch.error = err;
      debug.built[ch.id] = false;
      report(`chapter ${ch.id}`, err);
      // placeholder so the path has no hole
      const ph = kit.bar(6, 6, 6, '#d03b3b', { glow: 0.2, opacity: 0.4 });
      ph.position.set(-3, 0, -3);
      ch.group.add(ph);
    }
  }));
}

function renderPanel(ch) {
  const n = CHAPTERS.length;
  // a focused panel control is about to be replaced: remember to keep focus inside the panel
  const had = panel.root !== document.activeElement && panel.root.contains(document.activeElement) ? document.activeElement : null;
  panel.count.textContent = `${ch.index + 1} / ${n}`;
  panel.detail.hidden = true;
  panel.detail.innerHTML = '';
  if (ch.error || !ch.api) {
    panel.kicker.textContent = `Chapter ${ch.index + 1}`;
    panel.title.textContent = ch.title;
    panel.lede.innerHTML = `<div class="err-card">This chapter failed to build: <code>${kit.esc(ch.error ? ch.error.message : 'still loading')}</code></div>`;
    panel.stats.innerHTML = '';
    panel.body.innerHTML = '';
    panel.tableWrap.hidden = true;
    return;
  }
  const p = typeof ch.api.panel === 'function' ? ch.api.panel() : ch.api.panel || {};
  panel.kicker.textContent = `Chapter ${ch.index + 1}${ch.kicker ? ' · ' + ch.kicker : ''}`;
  panel.title.textContent = ch.fullTitle;
  panel.lede.innerHTML = p.lede || '';
  panel.stats.innerHTML = (p.stats || []).map((s) => `<div><dt>${kit.esc(s.label)}</dt><dd>${kit.esc(s.value)}${s.note ? `<small>${kit.esc(s.note)}</small>` : ''}</dd></div>`).join('');
  panel.body.innerHTML = p.body || '';
  const wasOpen = panel.tableWrap.open;
  panel.tableWrap.hidden = !p.table;
  panel.table.innerHTML = p.table || '';
  panel.tableWrap.open = wasOpen && !!p.table;
  mounting = true;
  try { ch.api.mount?.(panel.root); } catch (err) { report(`chapter ${ch.id} mount`, err); } finally { mounting = false; }
  if (had && !had.isConnected) panel.root.focus({ preventScroll: true });
  frameView(); // the narrow layout's view offset depends on this panel's height
}

function go(index, { instant = false } = {}) {
  index = Math.max(0, Math.min(chapters.length - 1, index));
  if (index === active && !instant) return;
  const prev = chapters[active];
  const next = chapters[index];
  setHovered(null); // un-highlight the hovered mark while its chapter is still the active one
  if (prev) {
    try { prev.api?.exit?.(); } catch (err) { report(`chapter ${prev.id} exit`, err); }
    for (const l of prev.labels) l.element.classList.remove('on');
    prev.navButton.removeAttribute('aria-current');
    leaving = active;
  }
  active = index;
  userMoved = false;
  refitPending = false;
  debug.chapter = next.id;
  next.navButton.setAttribute('aria-current', 'step');
  // the narrow layout scrolls the chapter row sideways: keep the current chapter in sight
  next.navButton.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'auto' });
  for (const l of next.labels) l.element.classList.add('on');
  updateVisibility();
  panel.root.scrollTop = 0; // a new chapter starts at the top of its text
  renderPanel(next);
  // the pager: a button that becomes disabled would drop keyboard focus; hand it to the other one
  const pb = document.getElementById('prev');
  const nb = document.getElementById('next');
  const f = document.activeElement;
  pb.disabled = index === 0;
  nb.disabled = index === chapters.length - 1;
  if (f === nb && nb.disabled) pb.focus(); else if (f === pb && pb.disabled) nb.focus();
  hideTip();
  const dur = instant || reducedMotion ? 0 : 1.8;
  if (next.api) {
    // enter(): reset to the start state; arrive(): start entrance animations once the camera lands
    try { next.api.enter?.(); } catch (err) { report(`chapter ${next.id} enter`, err); }
    fly(worldView(next, next.api.view), dur);
    if (flight) flight.arrive = next.index; else arrive(next);
  } else {
    fly(worldView(next, { position: [0, 22, 60], target: [0, 4, 0] }), dur);
  }
  history.replaceState(null, '', `#${next.id}`);
  announce(`Chapter ${index + 1} of ${chapters.length}: ${next.fullTitle || next.title}`);
}

function updateVisibility() {
  // draw the active chapter and its neighbours; the fog hides anything further anyway
  for (const ch of chapters) ch.group.visible = Math.abs(ch.index - active) <= 1 || ch.index === leaving;
}

function fly(to, dur) {
  if (dur <= 0) {
    camera.position.copy(to.pos);
    controls.target.copy(to.target);
    controls.update();
    flight = null;
    land();
    return;
  }
  flight = { from: { pos: camera.position.clone(), target: controls.target.clone() }, to, t0: performance.now() / 1000, dur };
  controls.enabled = false;
}

// After any flight ends (landed, instant or cancelled): give the camera back, stop drawing the
// chapter just left, and apply a resize that happened mid-flight.
function land() {
  controls.enabled = true;
  if (leaving >= 0) { leaving = -1; updateVisibility(); }
  if (refitPending) {
    refitPending = false;
    const c = chapters[active];
    if (c?.api && !userMoved) fly(worldView(c, c.api.view), 0);
  }
}

function arrive(ch) {
  try { ch.api?.arrive?.(); } catch (err) { report(`chapter ${ch.id} arrive`, err); }
}

function announce(msg) {
  const el = document.getElementById('announce');
  el.textContent = '';
  setTimeout(() => { el.textContent = msg; }, 60);
}

// ---------------------------------------------------------------------------------------------
// Picking and tooltips
// ---------------------------------------------------------------------------------------------
const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 0.6;
raycaster.params.Line.threshold = 0.3;
const pointer = new THREE.Vector2();
const tipEl = document.getElementById('tooltip');
let pointerPx = { x: 0, y: 0 };
let pointerDirty = false;
let hovered = null; // { object, hit }
let downAt = null;

renderer.domElement.addEventListener('pointermove', (e) => {
  pointerPx = { x: e.clientX, y: e.clientY };
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  pointerDirty = true;
});
renderer.domElement.addEventListener('pointerleave', () => { setHovered(null); hideTip(); });
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = { x: e.clientX, y: e.clientY }; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 5) return;
  downAt = null;
  // pick where the click happened (a tap or a click without a prior move has no fresh pointermove)
  pointerPx = { x: e.clientX, y: e.clientY };
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  const h = pick();
  if (h?.object.userData.pick?.onClick) {
    try { h.object.userData.pick.onClick(h.hit); } catch (err) { report('click', err); }
  }
});

function pick() {
  const ch = chapters[active];
  if (!ch || !ch.pickables.length || flight) return null;
  raycaster.setFromCamera(pointer, camera);
  const visible = ch.pickables.filter((o) => isShown(o));
  const hits = raycaster.intersectObjects(visible, true);
  for (const hit of hits) {
    let o = hit.object;
    while (o && !o.userData.pick) o = o.parent;
    if (o) return { object: o, hit };
  }
  return null;
}
function isShown(o) {
  for (let p = o; p; p = p.parent) if (!p.visible) return false;
  return true;
}
function setHovered(h) {
  const prev = hovered;
  const same = prev && h && prev.object === h.object && prev.hit.instanceId === h.hit.instanceId && prev.hit.index === h.hit.index;
  if (same) { hovered = h; return; }
  if (prev?.object.userData.pick?.onHover) { try { prev.object.userData.pick.onHover(null); } catch (err) { report('hover', err); } }
  hovered = h;
  if (h?.object.userData.pick?.onHover) { try { h.object.userData.pick.onHover(h.hit); } catch (err) { report('hover', err); } }
  renderer.domElement.style.cursor = h?.object.userData.pick?.onClick ? 'pointer' : h ? 'help' : '';
}
function updatePicking() {
  if (!pointerDirty) return;
  pointerDirty = false;
  const h = pick();
  setHovered(h);
  const tipFn = h?.object.userData.pick?.tip;
  let html = null;
  if (tipFn) { try { html = typeof tipFn === 'function' ? tipFn(h.hit) : tipFn; } catch (err) { report('tip', err); } }
  if (!html) return hideTip();
  tipEl.innerHTML = html;
  tipEl.hidden = false;
  const r = tipEl.getBoundingClientRect();
  let x = pointerPx.x + 16;
  let y = pointerPx.y + 16;
  if (x + r.width > innerWidth - 8) x = pointerPx.x - r.width - 16;
  if (y + r.height > innerHeight - 8) y = pointerPx.y - r.height - 16;
  tipEl.style.left = `${x}px`;
  tipEl.style.top = `${y}px`;
}
function hideTip() { tipEl.hidden = true; }

// ---------------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------------
document.getElementById('prev').addEventListener('click', () => go(active - 1));
document.getElementById('next').addEventListener('click', () => go(active + 1));
window.addEventListener('keydown', (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const t = e.target;
  if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
  // inside the scrollable description panel, leave the scroll keys to the browser
  if (['PageUp', 'PageDown', 'Home', 'End'].includes(e.key) && t instanceof Element && t.closest('#panel')
    && panel.root.scrollHeight > panel.root.clientHeight) return;
  if (e.key === 'ArrowRight' || e.key === 'PageDown') { go(active + 1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { go(active - 1); e.preventDefault(); }
  else if (e.key === 'Home') { go(0); e.preventDefault(); }
  else if (e.key === 'End') { go(chapters.length - 1); e.preventDefault(); }
  else if (/^[1-9]$/.test(e.key) && Number(e.key) <= chapters.length) { go(Number(e.key) - 1); }
});
// the skip link moves focus to the panel without replacing the chapter in the URL
document.querySelector('.skip').addEventListener('click', (e) => { e.preventDefault(); panel.root.focus(); });
window.addEventListener('hashchange', () => {
  const i = CHAPTERS.findIndex((c) => c[0] === location.hash.slice(1));
  if (i >= 0 && i !== active) go(i);
});
// Centre the 3D view in the space right of the panel (wide screens) or above it (narrow ones).
function frameView() {
  camera.aspect = innerWidth / innerHeight;
  const r = panel.root.getBoundingClientRect();
  const wide = innerWidth > 820;
  const dx = wide ? -Math.round(r.right / 2) : 0;
  const dy = wide ? 0 : Math.round((innerHeight - r.top) / 2);
  if (dx || dy) camera.setViewOffset(innerWidth, innerHeight, dx, dy, innerWidth, innerHeight);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', () => {
  frameView();
  renderer.setSize(innerWidth, innerHeight);
  labelRenderer.setSize(innerWidth, innerHeight);
  composer?.setSize(innerWidth, innerHeight);
  // chapters may frame themselves for the window size (a `view` getter): re-read it, unless the
  // reader has moved the camera since arriving
  const ch = chapters[active];
  if (flight) refitPending = true;
  else if (ch?.api && !userMoved) fly(worldView(ch, ch.api.view), 0);
});
frameView();
controls.addEventListener('start', () => { hideTip(); userMoved = true; });

// ---------------------------------------------------------------------------------------------
// Loop
// ---------------------------------------------------------------------------------------------
const clock = new THREE.Clock();
let elapsed = 0;
function frame() {
  const dt = Math.min(0.05, clock.getDelta());
  elapsed += dt;
  if (flight) {
    const u = kit.clamp01((performance.now() / 1000 - flight.t0) / flight.dur);
    const k = kit.ease.inOutCubic(u);
    // arc upward mid-flight so long hops read as travel along the path
    const lift = Math.sin(Math.PI * k) * Math.min(40, flight.from.pos.distanceTo(flight.to.pos) * 0.15);
    camera.position.lerpVectors(flight.from.pos, flight.to.pos, k).add(new THREE.Vector3(0, lift, 0));
    controls.target.lerpVectors(flight.from.target, flight.to.target, k);
    if (u >= 1) {
      const a = flight.arrive;
      flight = null;
      land();
      if (a === active) arrive(chapters[a]); // only if the reader has not moved on mid-flight
    }
  }
  controls.update();
  for (const ch of chapters) {
    if (!ch.api?.update || !ch.group.visible) continue;
    if (ch.index !== active && ch.index !== leaving) continue;
    try { ch.api.update(elapsed, dt, ch.index === active); } catch (err) { report(`chapter ${ch.id} update`, err); ch.api.update = null; }
  }
  // in animated scenes the hovered mark changes under a still pointer: refresh its tooltip twice a second
  if (hovered && !tipEl.hidden && Math.floor(elapsed * 2) !== Math.floor((elapsed - dt) * 2)) pointerDirty = true;
  updatePicking();
  if (composer) composer.render(); else renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------------------------
(async () => {
  if (!data) {
    const f = document.getElementById('fatal');
    f.hidden = false;
    f.textContent = 'data.js is missing. Build it with: uv run python gui3d/build_data.py';
    return;
  }
  await buildAll();
  const fromHash = CHAPTERS.findIndex((c) => c[0] === location.hash.slice(1));
  const fromParam = CHAPTERS.findIndex((c) => c[0] === params.get('chapter'));
  go(fromHash >= 0 ? fromHash : fromParam >= 0 ? fromParam : 0, { instant: true });
  debug.ready = true;
  debug.go = (id) => go(CHAPTERS.findIndex((c) => c[0] === id));
  debug.scene = scene;
  debug.camera = camera;
  debug.chapterObjects = chapters;
  requestAnimationFrame(frame);
})();
