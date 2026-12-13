// Chapter 9: the journey. The 18 public-leaderboard scores (data.lb_history, copied from the README
// results table) climb a curved staircase: one step per scored submission, its height the public
// balanced accuracy on a 0.50-0.72 scale, its tread coloured by the V18 member that step brought in.
// The three steps that fell below the best so far (the last is V19, 0.701) are hatched and carry a
// down marker; V18 (0.705), the best, is lit. On arrival a light climbs the stairs and the camera
// follows it up (skipped under reduced motion).
// Numbers: data.js (lb_history, v18, v18_scores, glm_stage, v19_candidate), README.md (the OOF
// numbers quoted in its results table and GLM notes), AGENTS.md (group tricks, find_base),
// reports/phase2_modernbert_eval.json, reports/v19_docsvc_eval.json.
import * as THREE from 'three';
import { GLM_COLOR, INK, MEMBER_BY_KEY, clamp01, esc, flat, fmt, glow, legend, line, mat, signed, slab, table, tip } from '../kit.js';

// height scale: the floor is 0.50 (not zero) and the back wall tops out at 0.72
const S0 = 0.5;
const S1 = 0.72;
const H = 30;
const ys = (s) => ((s - S0) / (S1 - S0)) * H;
const GRID = [0.55, 0.6, 0.65, 0.7];

// the staircase runs left to right along a gentle arc around a centre in front of it, so every step
// sits at about the same distance from the reader and its label has room; the middle bows back
const CX = 0;
const CZ = 66;
const R = 80; // radius of the step centres
const W = 7; // tread width (radial)
const L = 4.0; // tread length (along the stairs)
const CAP = 0.6; // tread thickness: its top is the score
const TH0 = 240; // degrees: where the stairs start (left) ...
const TH1 = 300; // ... and end (right; the last step is V19)
const RW = R + W / 2 + 1.8; // radius of the back wall
const STONE = '#2a3446'; // neutral structure, never data

// What each step brought in. Colour = the V18 member that joined at that step (the same colours as
// chapters 2-4); steps whose additions V18 later dropped stay neutral.
const ERA = {
  svm: { label: 'SVM joins (with a 4B LoRA)', short: 'SVM', color: MEMBER_BY_KEY.svm.color, glow: 0.3 },
  old: { label: 'LoRAs V18 later dropped (Qwen3-4B, 8B, Mistral-7B)', short: 'LoRAs V18 dropped', color: INK.ink2, glow: 0.16 },
  q14: { label: 'Qwen3-14B LoRA', short: 'Qwen3-14B', color: MEMBER_BY_KEY.q14.color, glow: 0.3 },
  glm: { label: 'GLM-5.3 likelihood member', short: 'GLM-5.3', color: GLM_COLOR, glow: 0.3 },
  q8: { label: 'prompt groups + Q-Emb-8B expert', short: 'groups + Q-Emb-8B', color: MEMBER_BY_KEY.q8.color, glow: 0.3 },
  tweak: { label: 'below the best so far (hatched)', short: 'below the best', color: INK.muted, glow: 0.18 },
  wemm4: { label: 'calibration + WeMM-4B expert', short: 'calibration + WeMM-4B', color: MEMBER_BY_KEY.wemm4.color, glow: 0.3 },
  mbert: { label: 'ModernBERT (V18)', short: 'ModernBERT', color: MEMBER_BY_KEY.mbert.color, glow: 0.3 },
};

// Per submission, keyed by data.lb_history[i].step: what changed (README results table and notes)
// and the out-of-fold score the README quotes for it, if any.
const META = {
  'SVM + LoRA 4B': { era: 'svm', oof: null, what: 'The TF-IDF + stylometry LinearSVC and one Qwen3-4B LoRA classifier: the first scored submission.' },
  '+ LoRA 8B': { era: 'old', oof: null, what: 'Adds a Qwen3-8B LoRA classifier.' },
  '+ 4B LoRA on a 96k pool sample': { era: 'old', oof: null, what: 'Adds a 4B LoRA trained on a 96k sample of the Open Pool.' },
  '+ 8B LoRA on an 88k pool sample': { era: 'old', oof: null, what: 'Adds an 8B LoRA trained on an 88k pool sample: four LoRA members.' },
  '+ 5-fold 4B LoRA (186k)': { era: 'old', oof: null, what: 'Adds a 5-fold 4B LoRA trained on a 186k pool sample: one adapter on all of train.csv plus one per prompt-grouped fold, averaged.' },
  'SVM + 5-fold 4B + 5-fold 8B': { era: 'old', oof: null, what: 'Keeps only the SVM and the two 5-fold LoRAs (4B on 186k pool passages, 8B on 152k).' },
  '+ 5-fold Mistral-7B LoRA': { era: 'old', oof: null, what: 'Adds a 5-fold Mistral-7B LoRA (136k pool passages), trained in bf16 on a Colab A100.' },
  '+ 5-fold Qwen3-14B LoRA': { era: 'q14', oof: 0.6531, what: 'Adds a 5-fold Qwen3-14B LoRA (193k pool passages). Its 24-layer trunk, 16.2 GiB in fp16, is split over the two T4s.' },
  '+ GLM-5.3 likelihood member (20%)': { era: 'glm', oof: 0.6831, what: 'glm-5.3 and glm-5.3-flash are open-weight, so the 20% of passages the blend finds most GLM-like are scored under their real weights (José Padilla’s ntl-segrun). Out of fold the blend rises from 0.6531 to 0.6831; glm-5.3 recall 0.30 → 0.61, glm-5.3-flash 0.44 → 0.65.' },
  'GLM scored after a user-turn prefix': { era: 'glm', oof: 0.6916, what: 'Both GLM models first see a user turn: a request for one paragraph of about as many words, under “Reasoning Effort: Low” (prvsiyan’s idea, from José Padilla’s notebook).' },
  '+ prompt groups, Qwen3-Emb-8B expert, one model per passage': { era: 'q8', oof: 0.8495, what: 'Adds TF-IDF prompt groups, CHEN Han’s Qwen3-Embedding-8B expert, and gives each passage in a group a different model.' },
  'without one model per passage': { era: 'q8', oof: 0.7391, what: 'The same without one model per passage within each group.' },
  'without centring within groups': { era: 'q8', oof: 0.7217, what: 'The same without centring the blend within each group.' },
  're-weighted on test-like validation': { era: 'tweak', oof: null, what: 'The same, re-weighted on a test-like validation: LoRA weights ×0.3, Sinkhorn 0.15, GLM weight 3.' },
  '8B LoRA on its own base': { era: 'tweak', oof: null, what: 'The same with the 8B LoRA on its own base: since v8 a too-loose input pattern had loaded Qwen3-Embedding-8B in its place.' },
  'Tier 1: calibrated 5 members + PB-115 3-way RBF-SVC': { era: 'wemm4', oof: 0.7491, what: 'Nested-CV temperature calibration of five members (SVM, 14B, Mistral-7B, Q-Emb-8B and WeMM-4B on both T4s; the 4B and 8B LoRAs dropped) and a 3-way RBF-SVC on lumibee’s 115 PB-115 features (C 1.0, cover 30%, weight 1.5, no Sinkhorn). Submitted as V16. Plain OOF 0.7305; mean test-like 0.7378 with clean GLM features (0.7382 with the drifted features chapter 7 compares against).' },
  'V18: ModernBERT-large replaces Mistral-7B + hybrid GLM head': { era: 'mbert', oof: 0.7517, what: null }, // built from data below
  'V19: + DocSVC-07nov + dense Qwen3-Emb-8B prompt groups': { era: 'tweak', oof: null, what: null }, // built from data below
};

// hatching for the steps below the best so far (a canvas texture, tileable at 45 degrees)
function hatchTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#ffffff';
  g.fillRect(0, 0, 64, 64);
  g.strokeStyle = '#3a3a38';
  g.lineWidth = 7;
  for (let k = -64; k <= 128; k += 64 / 3) { g.beginPath(); g.moveTo(k, -2); g.lineTo(k + 66, 64); g.stroke(); }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(0.45, 0.45);
  tex.anisotropy = 4;
  return tex;
}

export default {
  kicker: 'The journey',
  title: '0.537 → 0.705, one submission at a time',
  build(ctx) {
    const { data } = ctx;
    const RM = ctx.reducedMotion;
    const group = new THREE.Group();
    const hist = data.lb_history;
    const N = hist.length;
    const NS = N;
    const r3 = (x) => Math.round(x * 1000) / 1000;

    // ------------------------------------------------------------------ the numbers
    const steps = [];
    let best = -Infinity;
    hist.forEach((h, i) => {
      const meta = META[h.step] || { era: 'old', oof: null, what: null };
      const prev = i ? hist[i - 1].lb : null;
      const delta = i ? r3(h.lb - prev) : null;
      const bestBefore = best;
      const regress = i > 0 && h.lb < bestBefore;
      best = Math.max(best, h.lb);
      steps.push({ i, name: h.step, lb: h.lb, prev, delta, bestBefore, best, regress, newBest: i === 0 || h.lb > bestBefore, era: meta.era, oof: meta.oof, what: meta.what || h.step });
    });
    const iV18 = hist.findIndex((h) => h.step.startsWith('V18'));
    const v18 = steps[iV18];
    const iV19 = hist.findIndex((h) => h.step.startsWith('V19'));
    const v19c = data.v19_candidate;
    {
      const vs = data.v18_scores;
      const mb = vs.modernbert;
      const gs = data.glm_stage;
      v18.what = `Mistral-7B out; a 5-fold ModernBERT-large in (weight ${data.v18.mbert.weight}, T ${fmt(mb.temperature_T, 4)}, ${fmt(mb.oof_balanced_accuracy, 4)} OOF on its own, about ${mb.runtime_inference_min} min to run, about 40 min faster than Mistral-7B), and the hybrid GLM head (${gs.glm_weight} × 3-way RBF-SVC + ${gs.glm_w18} × 18-class LR). Full OOF ${fmt(vs.full_oof, 4)}, mean drifted test-like ${fmt(vs.testlike_mean, 4)}.`;
      if (iV19 >= 0) steps[iV19].what = `Adds a prefit 4-view document SVC (DocSVC-07nov, from lightningv08’s inference assets) at weight ${fmt(v19c.docsvc_w, 2)} and dense Qwen3-Embedding-8B prompt groups (similarity ${fmt(v19c.group_sim, 2)}); V18 had run with TF-IDF prompt groups. DocSVC at weights 0.08 and 0.12 raised mean drifted test-like by 0.0007 and 0.0009, but the public score fell ${fmt(r3(v18.lb - steps[iV19].lb))} below V18.`;
    }
    const nRegress = steps.filter((s) => s.regress).length;
    const jumps = steps.slice(1).slice().sort((a, b) => b.delta - a.delta);
    const big = jumps[0];

    // ------------------------------------------------------------------ layout helpers
    const dth = THREE.MathUtils.degToRad((TH1 - TH0) / NS);
    const th0 = THREE.MathUtils.degToRad(TH0);
    const thetaOf = (i) => th0 + (i + 0.5) * dth;
    const at = (theta, r, y, out = new THREE.Vector3()) => out.set(CX + r * Math.cos(theta), y, CZ + r * Math.sin(theta));
    const faceY = (theta) => Math.atan2(Math.cos(theta), Math.sin(theta)); // rotation.y: local z -> radial

    // ------------------------------------------------------------------ floor and back wall
    {
      const a0 = th0 - dth * 0.4;
      const a1 = th0 + NS * dth + dth * 0.4;
      const floor = new THREE.Mesh(new THREE.RingGeometry(R - W / 2 - 13, RW + 1.2, 96, 1, -a1, a1 - a0), flat('#121a27', { opacity: 0.85 }));
      floor.rotation.x = -Math.PI / 2; // ring angle -theta lands at (cos theta, sin theta) around (CX, CZ)
      floor.position.set(CX, 0.01, CZ);
      group.add(floor);
    }
    const wallA0 = th0 - dth * 0.3;
    const wallA1 = th0 + NS * dth + dth * 0.3;
    {
      const segs = 120;
      const pos = [];
      const idx = [];
      for (let k = 0; k <= segs; k++) {
        const a = wallA0 + (wallA1 - wallA0) * (k / segs);
        const x = CX + RW * Math.cos(a);
        const z = CZ + RW * Math.sin(a);
        pos.push(x, 0, z, x, H, z);
        if (k < segs) { const q = k * 2; idx.push(q, q + 2, q + 1, q + 1, q + 2, q + 3); }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      const wm = flat('#172031', { opacity: 0.62 });
      wm.side = THREE.DoubleSide;
      const wall = new THREE.Mesh(g, wm);
      group.add(wall);
      ctx.pickable(wall, { tip: () => tip('Score scale', [['floor', '0.50 (not zero)'], ['lines', GRID.map((s) => s.toFixed(2)).join(', ')], ['top of the wall', '0.72']]) });
      // gridlines on the wall's inner face, labelled at both ends
      for (const s of [...GRID, S1]) {
        const pts = [];
        for (let k = 0; k <= 80; k++) pts.push(at(wallA0 + (wallA1 - wallA0) * (k / 80), RW - 0.08, ys(s)));
        group.add(line(pts, s === S1 ? INK.axis : INK.muted, { opacity: s === 0.7 ? 0.75 : 0.45 }));
        if (s === S1) continue;
        for (const [a, off] of [[wallA0, -1.2], [wallA1, 1.2]]) {
          const l = ctx.label(s.toFixed(2), { cls: 'small num' });
          at(a + off / RW, RW, ys(s), l.position);
          group.add(l);
        }
      }
      const fl = ctx.label('0.50 · floor', { cls: 'small muted' });
      at(wallA0 - 1.2 / RW, RW, 0.6, fl.position);
      group.add(fl);
    }

    // ------------------------------------------------------------------ the steps
    const hatch = hatchTexture();
    const tops = []; // tread-top centres (the climber's path)
    const treads = [];
    const scoreLabels = [];
    steps.forEach((s) => {
      const th = thetaOf(s.i);
      const h = ys(s.lb);
      const era = ERA[s.regress ? 'tweak' : s.era] || ERA.old;
      const g = new THREE.Group();
      at(th, R, 0, g.position);
      g.rotation.y = faceY(th);
      const col = slab(L, h - CAP, W, STONE, { glow: 0.16, radius: 0.25 });
      const cap = slab(L + 0.2, CAP, W + 0.2, era.color, { glow: era.glow, radius: 0.3 });
      cap.position.y = h - CAP;
      if (s.regress) {
        cap.material.map = hatch;
        cap.material.emissiveMap = hatch;
        cap.material.needsUpdate = true;
        // a small down marker over the outer half of the tread
        const cone = new THREE.Mesh(new THREE.ConeGeometry(0.55, 1.2, 18), mat(INK.ink2, { glow: 0.35 }));
        cone.rotation.x = Math.PI;
        cone.position.set(0, h + 1.0, -W / 2 + 1.0); // front edge
        g.add(cone);
      }
      if (s.i === iV18) cap.material.emissiveIntensity = 0.55;
      g.add(col, cap);
      group.add(g);
      tops.push(at(th, R, h + 0.6));
      const base = cap.material.emissiveIntensity;
      treads.push({ cap, base, flash: 0 });
      ctx.pickable(g, {
        tip: () => stepTip(s),
        onClick: () => select(s.i),
        onHover: (hit) => { hoverIdx = hit ? s.i : -1; paint(s.i); },
      });
      if (s.i === iV18) {
        const t = ctx.label(`V18 · ${fmt(s.lb)}`, { cls: 'title' });
        at(th, R, h + 4.4, t.position);
        group.add(t);
        scoreLabels.push(t);
      } else {
        const l = ctx.label(fmt(s.lb), { cls: 'num' });
        at(th, R, h + (s.regress ? 3.0 : 1.5), l.position);
        group.add(l);
        scoreLabels.push(l);
      }
    });

    // the score path along the tread tops, and the best so far over the steps that fell below it
    group.add(line(tops.map((p) => [p.x, p.y - 0.55, p.z]), INK.ink, { opacity: 0.35 }));
    {
      let a = -1;
      for (let i = 1; i <= N; i++) {
        const r = i < N && steps[i].regress;
        if (r && a < 0) a = i;
        if (!r && a >= 0) {
          const y = ys(steps[a].bestBefore) + 0.06;
          const pts = [];
          const t0 = thetaOf(a - 1);
          const t1 = thetaOf(i - 1) + dth * 0.45;
          for (let k = 0; k <= 24; k++) pts.push(at(t0 + (t1 - t0) * (k / 24), R - W / 2 - 0.4, y));
          group.add(line(pts, INK.ink, { opacity: 0.8, dashed: true }));
          const bl = ctx.label(`best so far ${fmt(steps[a].bestBefore)}`, { cls: 'small muted' });
          at((t0 + t1) / 2, R - W / 2 - 3.2, y - 1.2, bl.position);
          group.add(bl);
          a = -1;
        }
      }
    }

    // V18's light
    const halo = glow(INK.ink, 9, 0.3);
    at(thetaOf(iV18), R, ys(v18.lb) + 0.8, halo.position);
    group.add(halo);

    // eras, written on the floor inside the curve (staggered so neighbours do not collide)
    {
      const runs = [];
      steps.forEach((s) => {
        const key = s.regress ? 'tweak' : s.era;
        const last = runs[runs.length - 1];
        if (last && last.key === key) last.b = s.i; else runs.push({ key, a: s.i, b: s.i });
      });
      runs.forEach((run, k) => {
        const e = ERA[run.key];
        const th = (thetaOf(run.a) + thetaOf(run.b)) / 2;
        const l = ctx.label(`<span class="dot" style="background:${e.color}"></span>${esc(e.short)}`, { cls: 'small' });
        at(th, R - W / 2 - (k % 2 ? 10.5 : 4.0), 0.3, l.position);
        group.add(l);
      });
    }

    // selection outline and the climber
    const selBox = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L + 0.8, CAP + 0.5, W + 0.8)), new THREE.LineBasicMaterial({ color: INK.ink, transparent: true, opacity: 0.95 }));
    selBox.visible = false;
    group.add(selBox);
    const climber = glow(INK.ink, 2.6, 0.95);
    climber.position.copy(tops[N - 1]);
    group.add(climber);
    const restY = tops[N - 1].y + 0.6;

    // ------------------------------------------------------------------ tooltips and details
    const delta = (s) => (s.i === 0 ? 'start' : `${signed(s.delta)} from ${fmt(s.prev)}`);
    const vsBest = (s) => (s.i === 0 ? 'the first score' : s.regress ? `${signed(r3(s.lb - s.bestBefore))} below ${fmt(s.bestBefore)}` : s.newBest ? 'new best' : `ties ${fmt(s.bestBefore)}`);
    function rows(s) {
      const out = [['public LB', fmt(s.lb)], ['change', delta(s)], ['best so far', vsBest(s)]];
      if (s.oof != null) out.push(['OOF (README)', fmt(s.oof, 4)]);
      out.push(['tread colour', ERA[s.regress ? 'tweak' : s.era].label]);
      return out;
    }
    function stepTip(s) {
      return `${tip(`Step ${s.i + 1} of ${N} · ${s.name}`, rows(s))}<div style="margin-top:4px;max-width:340px;white-space:normal">${esc(s.what)}</div>`;
    }
    function stepDetail(s) {
      return `<h3>Step ${s.i + 1} · ${esc(s.name)}</h3><p>${esc(s.what)}</p>${table(`Step ${s.i + 1}`, ['', 'value'], rows(s))}`;
    }

    // ------------------------------------------------------------------ state
    let sel = -1;
    let hoverIdx = -1;
    let labelMode = 'score';
    let panelEl = null;
    let climb = null; // { t, k }
    const tmpV = new THREE.Vector3();

    function paint(i) {
      const tr = treads[i];
      const lit = i === sel || i === hoverIdx;
      tr.cap.material.emissiveIntensity = (lit ? 0.75 : tr.base) + 0.5 * tr.flash;
    }
    function select(i) {
      sel = i;
      const s = steps[i];
      const th = thetaOf(i);
      at(th, R, ys(s.lb) - CAP / 2, selBox.position);
      selBox.rotation.y = faceY(th);
      selBox.visible = true;
      treads.forEach((_, k) => paint(k));
      ctx.setDetail(stepDetail(s));
      ctx.announce(`Step ${i + 1}: ${s.name}, public ${fmt(s.lb)}, ${delta(s)}`);
    }
    function setLabels(mode) {
      labelMode = mode;
      steps.forEach((s) => {
        if (s.i === iV18) {
          scoreLabels[s.i].userData.inner.textContent = mode === 'score' ? `V18 · ${fmt(s.lb)}` : `V18 · ${signed(s.delta)}`;
        } else {
          scoreLabels[s.i].userData.inner.textContent = mode === 'score' ? fmt(s.lb) : s.i === 0 ? `${fmt(s.lb)} start` : signed(s.delta);
        }
      });
      syncButtons();
    }

    // ------------------------------------------------------------------ the climb
    // views: the bottom of the stairs, the middle, the top, then the whole staircase
    const v = (p, t) => ({ position: [p.x, p.y, p.z], target: [t.x, t.y, t.z] });
    // far enough back that both wall-label columns stay clear of the panel at 1280 x 720 too
    const FULL = { position: [-1, 41, 95], target: [-1, 14, -8] };
    const K0 = v(at(thetaOf(0), R - 34, 13), at(thetaOf(3), R, 8));
    const K1 = v(at(thetaOf(4), R - 32, 23), at(thetaOf(7), R, 14));
    const K2 = v(at(thetaOf(11), R - 32, 35), at(thetaOf(14), R, 23));
    const KEYS = [{ at: 2.0, view: K1, dur: 2.6 }, { at: 4.8, view: K2, dur: 2.6 }, { at: 7.6, view: FULL, dur: 2.4 }];
    const C_T0 = 1.3;
    const C_T1 = 7.8;
    const C_END = 10.1;
    let revealed = N;

    function hideForClimb() {
      revealed = 0;
      scoreLabels.forEach((l) => { l.visible = false; });
      treads.forEach((tr) => { tr.flash = 0; tr.cap.material.emissiveIntensity = tr.base * 0.35; });
    }
    function revealTo(k) {
      while (revealed <= k && revealed < N) {
        scoreLabels[revealed].visible = true;
        treads[revealed].flash = 1;
        revealed++;
      }
    }
    function startClimb(fromEnter) {
      if (RM) return;
      climb = { t: 0, k: 0 };
      hideForClimb();
      climber.position.copy(tops[0]);
      api.view = K0; // on enter the shell flies here first; api.view follows each climb flight
      if (!fromEnter) ctx.flyTo(K0, 1.6);
      syncButtons();
    }
    function finishClimb() {
      climb = null;
      api.view = FULL;
      revealTo(N - 1);
      climber.position.copy(tops[N - 1]);
      syncButtons();
    }
    function placeClimber(c) {
      const i = Math.min(N - 2, Math.floor(c));
      const f = c - i;
      climber.position.lerpVectors(tops[i], tops[i + 1], f);
      climber.position.y += 1.3 * Math.sin(Math.PI * f);
    }
    // a click or scroll on the scene hands the camera back to the reader: stop the climb and the
    // flight in progress. Capture phase, so this runs before OrbitControls and the same gesture moves
    // the camera.
    const cancel = (e) => { if (climb && e.target && e.target.id === 'scene') { finishClimb(); ctx.cancelFlight(); } };
    window.addEventListener('pointerdown', cancel, { capture: true });
    window.addEventListener('wheel', cancel, { capture: true, passive: true });

    function syncButtons() {
      if (!panelEl) return;
      const cb = panelEl.querySelector('#jr-climb');
      if (cb) cb.textContent = climb ? 'Skip the climb' : 'Replay the climb';
      panelEl.querySelectorAll('[data-jr-labels]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.jrLabels === labelMode)));
    }

    // ------------------------------------------------------------------ panel
    const legendItems = Object.keys(ERA).map((k) => ({ label: ERA[k].label, color: ERA[k].color }));
    const f3 = (i) => fmt(steps[i].lb);
    const d3 = (i) => signed(steps[i].delta);
    const regs = steps.filter((s) => s.regress);
    const tableRows = steps.map((s) => [String(s.i + 1), s.name, fmt(s.lb), s.i ? signed(s.delta) : 'start', s.i === 0 ? '–' : s.regress ? `no (${fmt(s.bestBefore)})` : s.newBest ? 'new best' : 'tie', s.oof != null ? fmt(s.oof, 4) : '–']);
    const vs = data.v18_scores;
    const andList = (xs) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
    const v19 = iV19 >= 0 ? steps[iV19] : null;

    const panel = {
      lede: `<p>The public score climbed from ${f3(0)} to a best of ${f3(iV18)} (V18) over ${N} scored submissions${v19 ? `; the last, V19, scored ${fmt(v19.lb)}` : ''}. Each step is one of them, as high as its public balanced accuracy; the colour of its tread is what it brought in.</p>`,
      stats: [
        { label: 'first score', value: f3(0), note: steps[0].name },
        { label: 'best (V18)', value: f3(iV18), note: 'public balanced accuracy' },
        { label: 'submissions', value: String(N), note: `${nRegress} below the best so far` },
        { label: 'biggest jump', value: signed(big.delta), note: big.name },
      ],
      body: `
        ${legend(legendItems)}
        <div class="btn-row">${RM ? '' : '<button type="button" class="panel-btn" id="jr-climb">Replay the climb</button>'}<button type="button" class="panel-btn" id="jr-full">Full view</button></div>
        <div class="btn-row" role="group" aria-label="Step labels"><button type="button" class="panel-btn" data-jr-labels="score" aria-pressed="true">Scores</button><button type="button" class="panel-btn" data-jr-labels="delta" aria-pressed="false">Change per step</button></div>
        <p>Hover a step for what changed; click it to pin the details below. Heights start at <strong>0.50, not zero</strong>, so changes of a few thousandths stay visible; the lines on the back wall mark ${GRID.map((s) => s.toFixed(2)).join(', ')}.</p>
        <h3>The big jumps</h3>
        <p><strong>LoRAs on the Open Pool, then 5-fold.</strong> A 4B LoRA on a 96k pool sample (${d3(2)}), the first 5-fold 4B LoRA (${d3(4)}) and keeping only the 5-fold 4B and 8B (${d3(5)}) took the score from ${f3(1)} to ${f3(5)}.</p>
        <p><strong>The 14B.</strong> A 5-fold Qwen3-14B LoRA, split over both T4s: ${f3(6)} → ${f3(7)} (${d3(7)}).</p>
        <p><strong>The GLM likelihood member</strong>${big.i === 8 ? ', the biggest single step' : ''}: scoring the most GLM-like passages under GLM-5.3's own weights, ${f3(7)} → ${f3(8)} (${d3(8)}); a user-turn prefix added ${d3(9)}.</p>
        <p><strong>Prompt groups and CHEN Han's expert.</strong> Added together with two group tricks on the blend, they gained only ${d3(10)}; switching the tricks off gave ${d3(11)} and ${d3(12)}, ${f3(9)} → ${f3(12)} in all.</p>
        <p><strong>Calibration.</strong> Temperature-calibrated weights, the 4B and 8B LoRAs dropped, CHEN Han's WeMM-4B expert on both cards and the PB-115 GLM head: ${f3(14)} → ${f3(15)} (${d3(15)}).</p>
        <p><strong>ModernBERT.</strong> Replacing Mistral-7B with ModernBERT-large and the hybrid GLM head: ${d3(16)}, and about 40 min less run time.</p>
        <h3>The steps down, and the lesson</h3>
        <p>${['No', 'One', 'Two', 'Three'][regs.length] || regs.length} submission${regs.length === 1 ? '' : 's'} scored below the best so far (hatched, with a down marker): ${andList(regs.map((s) => `${esc(s.name)} (${fmt(s.lb)}, ${signed(r3(s.lb - s.bestBefore))})`))}. The 8B-base step fixed a real bug: for four versions the 8B LoRA had loaded Qwen3-Embedding-8B as its base. V19, the last, is below.</p>
        <p>The larger lesson sits just before the first two. The two group tricks on the blend, centring within a prompt group and giving each passage in a group a different model, <em>raised</em> the out-of-fold score (${fmt(steps[12].oof, 4)} → ${fmt(steps[11].oof, 4)} → ${fmt(steps[10].oof, 4)}) and lost on the public board (−0.006 and −0.021). The hidden test is built differently from <code>train.csv</code>, so a gain from a prompt-group idea is not trusted until <code>modeling/testlike.py</code>, which simulates that test, agrees. V18 was checked there: mean drifted test-like ${fmt(vs.testlike_mean, 4)} against V16's (the Tier 1 submission's) ${fmt(vs.v16_mean, 4)}.</p>
        <h3>V19, the last step</h3>
        <p>V19 adds a prefit document SVC (DocSVC-07nov, from lightningv08's inference assets) at weight ${fmt(v19c.docsvc_w, 2)} and dense Qwen3-Embedding-8B prompt groups (similarity ${fmt(v19c.group_sim, 2)}). V18 ran with TF-IDF prompt groups (its dense-grouping cell fell back to them), so V19 is the first submission with dense groups. On test-like validation DocSVC at weights 0.08 and 0.12 added 0.0007 and 0.0009 to V18's mean drifted score; the public board gave ${v19 ? fmt(v19.lb) : '–'}, ${v19 ? signed(r3(v19.lb - v18.lb)) : '–'} against V18, so V18 remains the best.</p>
        <p>The table's OOF column quotes the README as given. Those rows were measured differently (before or after the GLM stage, with or without the group tricks, plain or with TF-IDF groups), so they are not comparable with each other.</p>
        <p class="src">Sources: data.js <code>lb_history</code> (the README results table), the OOF numbers quoted in that table and in the README's GLM notes, AGENTS.md (the group tricks' −0.006 and −0.021; <code>find_base</code>), reports/phase2_modernbert_eval.json (V18 and V16 test-like scores), reports/v19_docsvc_eval.json (the V19 configuration and its test-like scores).</p>`,
      table: table('Public leaderboard, submission by submission', ['#', 'Submission', 'Public LB', 'Change', 'New best?', 'OOF (README)'], tableRows),
    };

    const api = {
      group,
      view: FULL,
      panel,
      mount(el) {
        panelEl = el;
        const cb = el.querySelector('#jr-climb');
        if (cb) cb.addEventListener('click', () => { if (climb) { finishClimb(); ctx.flyTo(FULL, 1.4); } else startClimb(false); });
        el.querySelector('#jr-full')?.addEventListener('click', () => { if (climb) finishClimb(); ctx.flyTo(FULL, 1.4); });
        el.querySelectorAll('[data-jr-labels]').forEach((b) => b.addEventListener('click', () => setLabels(b.dataset.jrLabels)));
        syncButtons();
      },
      enter() {
        if (!RM) startClimb(true);
      },
      exit() {
        if (climb) finishClimb();
        api.view = FULL;
        ctx.setDetail(null);
        // the pinned detail goes with the reader, so the outline and the lit tread go too
        sel = -1;
        selBox.visible = false;
        treads.forEach((tr, k) => { tr.flash = 0; paint(k); });
      },
      update(t, dt, active) {
        if (!active) return;
        if (climb) {
          climb.t += dt;
          const ct = climb.t;
          while (climb.k < KEYS.length && ct >= KEYS[climb.k].at) { api.view = KEYS[climb.k].view; ctx.flyTo(api.view, KEYS[climb.k].dur); climb.k++; }
          const c = clamp01((ct - C_T0) / (C_T1 - C_T0)) * (N - 1);
          placeClimber(c);
          revealTo(Math.floor(c + 0.05));
          if (ct >= C_END) finishClimb();
        }
        // treads flash as the light reaches them, then settle
        for (let i = 0; i < N; i++) {
          const tr = treads[i];
          if (tr.flash > 0) { tr.flash = Math.max(0, tr.flash - dt * 1.4); paint(i); }
        }
        if (RM) return;
        halo.material.opacity = 0.26 + 0.08 * Math.sin(t * 1.4);
        if (!climb) {
          tmpV.copy(tops[N - 1]);
          climber.position.set(tmpV.x, restY + 0.25 * Math.sin(t * 2.0), tmpV.z);
        }
      },
    };
    return api;
  },
};
