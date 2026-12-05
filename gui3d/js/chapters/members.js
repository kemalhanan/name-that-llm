// Chapter 2: the five judges. V18's five base members stand on plinths along a shallow arc, each
// drawn as a machine that mirrors its architecture. The glass gauge beside each machine holds its
// standalone out-of-fold balanced accuracy (an ink ring marks the base blend, five small ticks its
// folds); the ring on the floor is its blend weight (a full turn = 1.0). Click a machine for a
// close-up and its details. Numbers: data.js (members, v18, base_blend, svm_report, v18_scores),
// reports/pool2000_w1_cv_metrics.json and the README; architecture from features.py,
// modeling/train.py, lora.py, kaggle_lora_train.py, modernbert.py, native_q8.py and native_wemm4.py.
import * as THREE from 'three';
import { INK, MEMBERS, UNIT_BOX, UNIT_BOX_CENTRED, damp, esc, flat, flow, fmt, glow, legend, mat, mulberry32, signed, slab, table, tip, tube } from '../kit.js';

const GAUGE_H = 12; // gauge height for balanced accuracy 1.0
const PLINTH_R = 5.6;
const PLINTH_H = 1;
const ARC_R = 70; // machines sit on a circle of this radius, centred in front of the arc
const ARC_Z = 64;
const ARC_STEP = 0.228; // radians between machines

// The 29 columns of features.style_features.
const STYLE_FEATURES = [
  ['em_dash', 'rate'], ['spaced_em_dash', 'rate'], ['unspaced_em_dash', 'rate'], ['en_dash', 'rate'],
  ['semicolon', 'rate'], ['colon', 'rate'], ['comma', 'rate'], ['question', 'rate'], ['exclaim', 'rate'],
  ['parens', 'rate'], ['curly_quote', 'rate'], ['straight_quote', 'rate'], ['curly_apos', 'rate'],
  ['straight_apos', 'rate'], ['curly_dquote', 'rate'], ['straight_dquote', 'rate'], ['digits', 'rate'],
  ['has_em_dash', 'flag'], ['has_spaced_em_dash', 'flag'], ['has_unspaced_em_dash', 'flag'], ['has_curly', 'flag'],
  ['has_curly_apos', 'flag'], ['has_straight_apos', 'flag'], ['has_curly_dquote', 'flag'], ['has_straight_dquote', 'flag'],
  ['log_words', 'length'], ['words_per_sentence', 'length'], ['avg_word_len', 'length'], ['type_token', 'length'],
];
const STYLE_KIND = {
  rate: 'count per 100 words',
  flag: '1 if present, else 0',
  length: 'length or lexical diversity',
};

// Framing that follows the window. Slide the camera along its line of sight (from 0.85x to 1.9x the
// base distance) to the closest spot where every anchor fits the free screen area (right of the
// panel and below the chapter bar on wide screens, above the panel on narrow ones), then shift the
// camera and its target sideways and up or down so the anchors sit centred in that area. It mimics
// the shell's camera (fov 45, view offset by half the panel). An anchor is [x, y, z, left, right, up,
// down]: a point in chapter space plus the pixels a DOM label at it reaches out on each side.
const fitCam = new THREE.PerspectiveCamera(45, 1, 0.1, 2000);
const fitP = new THREE.Vector3();
const fitT = new THREE.Vector3();
const fitR = new THREE.Vector3();
const fitU = new THREE.Vector3();
function fitView(position, target, anchors, { min = 0.85, max = 1.9 } = {}) {
  const W = innerWidth;
  const Hpx = innerHeight;
  const panel = document.getElementById('panel');
  const pr = panel ? panel.getBoundingClientRect() : { right: 0, top: Hpx };
  const wide = W > 820;
  fitCam.aspect = W / Hpx;
  const dx = wide ? -Math.round(pr.right / 2) : 0;
  const dy = wide ? 0 : Math.round((Hpx - pr.top) / 2);
  if (dx || dy) fitCam.setViewOffset(W, Hpx, dx, dy, W, Hpx);
  else fitCam.clearViewOffset();
  fitCam.updateProjectionMatrix();
  const x0 = wide ? pr.right + 12 : 8;
  const x1 = W - 24;
  const y0 = wide ? 84 : 150;
  const y1 = wide ? Hpx - 30 : pr.top - 8;
  const t0 = new THREE.Vector3(...target);
  const dir = new THREE.Vector3(...position).sub(t0);
  const d0 = dir.length();
  dir.normalize();
  const measure = (d) => {
    fitCam.position.copy(fitT).addScaledVector(dir, d);
    fitCam.lookAt(fitT);
    fitCam.updateMatrixWorld();
    const e = { l: Infinity, r: -Infinity, u: Infinity, b: -Infinity };
    for (const a of anchors) {
      fitP.set(a[0], a[1], a[2]).project(fitCam);
      const sx = ((fitP.x + 1) / 2) * W;
      const sy = ((1 - fitP.y) / 2) * Hpx;
      e.l = Math.min(e.l, sx - a[3]); e.r = Math.max(e.r, sx + a[4]);
      e.u = Math.min(e.u, sy - a[5]); e.b = Math.max(e.b, sy + a[6]);
    }
    return e;
  };
  let d = d0 * min;
  let e;
  for (;;) {
    fitT.copy(t0);
    e = measure(d);
    if ((e.r - e.l <= x1 - x0 && e.b - e.u <= y1 - y0) || d >= d0 * max) break;
    d = Math.min(d * 1.02, d0 * max);
  }
  // centre: px per world unit at the target's depth turns the pixel offsets into a slide
  const k = Hpx / (2 * Math.tan(Math.PI / 8) * d);
  fitR.setFromMatrixColumn(fitCam.matrixWorld, 0);
  fitU.setFromMatrixColumn(fitCam.matrixWorld, 1);
  fitT.addScaledVector(fitR, -((x0 + x1) / 2 - (e.l + e.r) / 2) / k);
  fitT.addScaledVector(fitU, ((y0 + y1) / 2 - (e.u + e.b) / 2) / k);
  return { position: fitT.clone().addScaledVector(dir, d).toArray(), target: fitT.toArray() };
}

// What each judge reads and how it was built (prose for the detail block and the table).
const DETAILS = {
  svm: {
    reads: 'TF-IDF character 1-5-grams and word 1-2-grams, plus 29 punctuation and style features',
    short: 'char + word n-grams, style',
    train: 'train.csv plus a class-balanced, style-matched sample of the Open Pool: 2,000 passages per model, 36,000 rows.',
    arch: 'A LinearSVC (C = 0.5, balanced class weights) on three feature blocks: character n-grams (char_wb, up to 300,000), word n-grams, and the style block (standardised, block weight 0.2). It learns one separating hyperplane per model, one-vs-rest.',
    note: (d) => `Alone it gets the family right ${fmt(d.svm_report.family_accuracy, 4)} of the time, but when the family is right it names the right model only ${fmt(d.svm_report.within_family_accuracy, 4)} of the time: punctuation separates families, vocabulary separates siblings.`,
    src: 'reports/pool2000_w1_cv_metrics.json, features.py, modeling/train.py',
  },
  q14: {
    reads: 'mean hidden states at 8 depths of a 24-layer Qwen3-14B-Base trunk',
    short: 'decoder states, 8 depths',
    train: 'Stage 1: 1 epoch on 193k Open Pool passages. Stage 2: 2 epochs on train.csv, once per prompt-grouped fold and once on all of it: six adapters, averaged at test time.',
    arch: 'Qwen3-14B-Base cut to its first 24 decoder layers (final norm off). Every linear layer (q, k, v, o, gate, up, down) gets a LoRA adapter, r = 16, alpha = 32. The head reads the mean hidden state (first token left out) after layers 2, 4, 6, 8, 12, 16, 20 and 24, a LayerNorm each, concatenated, one linear layer to 18 classes.',
    note: () => 'The 24-layer trunk is 16.2 GiB in fp16, more than one T4 holds: embeddings and layers 0-9 run on GPU 0, layers 10-23 on GPU 1, in one process (the seam in the tower; chapter 8).',
    src: 'README, lora.py, kaggle_lora_train.py',
  },
  mbert: {
    reads: 'masked mean states at depths 7, 14, 21, 28 of a bidirectional encoder',
    short: 'encoder states, 4 depths',
    train: 'Stage 1: 2 epochs on the Open Pool v17 sample (up to 14,000 passages per model) plus Mark Barney\'s 1k matched passages (repeated twice). Stage 2: 3 epochs on train.csv in each of the five prompt-grouped folds. Up to 512 tokens.',
    arch: 'ModernBERT-large: a 28-layer bidirectional encoder (hidden size 1024), so every token sees the words on both sides of it. Masked mean pooling after layers 7, 14, 21 and 28, a LayerNorm each, dropout 0.1, one linear layer to 18 classes.',
    note: (d) => `It replaced Mistral-7B in V18, about 40 min faster; inference takes about ${d.v18_scores.modernbert.runtime_inference_min} min.`,
    src: 'reports/phase2_modernbert_eval.json, data/interim/modernbert_v17/meta.json (s1_epochs 2, s2_epochs 3), modernbert.py, kaggle_modernbert_train.py',
  },
  q8: {
    reads: 'last-token states at 8 depths of Qwen3-Embedding-8B, through a plain and a group-centred head',
    short: 'embedding, plain + centred',
    train: 'CHEN Han\'s (concyclics) five fold states and calibration, through lightningv08\'s inference assets. They are run here, not retrained.',
    arch: 'Qwen3-Embedding-8B (36 layers) with rank-16 LoRA on q, k, v, o, gate, up and down. Last-token states after layers 3, 6, 9, 12, 18, 24, 30 and 36, a LayerNorm each, feed two linear heads: a plain one, and a centred one that reads each passage relative to the mean of its prompt group.',
    note: () => 'Calibration mixes the two heads per fold. The centred share is at most 0.5 and applies only to passages whose group has 2 to 18 members. In V18 the groups are TF-IDF groups: capped_agglo on TF-IDF cosine similarity, at most 18 a group, similarity ≥ 0.15 (V18\'s dense Qwen3-Embedding-8B grouping step fell back to these; V19 is the first version with dense groups, at 0.70). They feed only these centred heads; the blend itself is not centred.',
    src: 'native_q8.py, native_member.py (prompt_groups), AGENTS.md',
  },
  wemm4: {
    reads: 'last-token states at 8 depths of WeMM-Embedding-4B, plain and centred heads like the Qwen3-Embedding-8B expert',
    short: 'embedding, plain + centred',
    train: 'CHEN Han\'s five fold states and calibration, through lightningv08\'s inference assets.',
    arch: 'WeMM-Embedding-4B, a Qwen3.5 hybrid with linear attention (32 layers). Last-token states after layers 3, 6, 8, 11, 16, 22, 27 and 32, the same plain and centred heads, the same calibration.',
    note: () => 'Folds 0, 1 and 2 run on cuda:0 while folds 3 and 4 run on cuda:1, in parallel: about 10.1 min a fold (effective) per 4k passages, and 24 of 24 probe passages match the reference run.',
    src: 'README, native_wemm4.py',
  },
};

export default {
  kicker: 'The judges',
  title: 'Five judges read every passage',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const blendBA = data.base_blend.plain.ba;
    const M = MEMBERS.map((m, i) => {
      const v = data.v18[m.key];
      const a = (i - 2) * ARC_STEP;
      return {
        ...m, i, a,
        ba: data.members[m.key].ba,
        folds: data.members[m.key].fold_ba,
        w: v.weight,
        T: v.temp,
        scale: v.scale,
        pos: new THREE.Vector3(Math.sin(a) * ARC_R, 0, ARC_Z - Math.cos(a) * ARC_R),
        face: new THREE.Vector3(-Math.sin(a), 0, Math.cos(a)), // towards the arc's centre (the viewer)
        parts: null, labels: [], close: [], anchors: [], closeAnchors: [],
      };
    });
    const termText = (m) => (m.key === 'svm' ? `${m.w} × log_softmax(${m.scale} × scores)` : `${m.w} × log_softmax(z / ${m.T})`);
    const best = M.reduce((b, m) => (m.ba > b.ba ? m : b), M[0]);
    const heaviest = M.reduce((b, m) => (m.w > b.w ? m : b), M[0]);
    const promptsInFold = [0, 1, 2, 3, 4].map((k) => data.prompt_fold.filter((f) => f === k).length);

    // hover / selection state
    let hov = -1;
    let sel = -1;
    const hl = M.map(() => 0);
    let panelEl = null;
    const flows = [];
    const spinners = []; // { obj, axis: 'y', speed }
    const pulses = []; // { mat, base, amp, speed, phase }

    // Views: anchors (see fitView) are filled in once the machines and their labels exist
    // Compact mode, for windows that leave the scene under ~900 px beside the panel (a 4:3 screen):
    // the five long subtitles under the names would collide, so the overview shows the short names
    // only, every second one lifted a little so neighbours never touch.
    const NAME_Y = 16.2;
    const setCompact = (on) => {
      for (const m of M) {
        if (!m.nameLabel) continue;
        const y = NAME_Y + (on && m.i % 2 ? 2.6 : 0);
        m.sub.style.display = on ? 'none' : '';
        m.nameLabel.position.y = y;
        m.nameAnchor[1] = y;
        m.nameAnchor[3] = m.nameAnchor[4] = on ? 56 : 82;
        m.nameAnchor[5] = m.nameAnchor[6] = on ? 11 : 22;
      }
    };
    const freePx = () => {
      const p = document.getElementById('panel');
      return innerWidth - (p && innerWidth > 820 ? p.getBoundingClientRect().right : 0);
    };
    const overview = () => {
      setCompact(freePx() < 900);
      return fitView([0, 29, 80], [0, 6.6, -3], M.flatMap((m) => m.anchors));
    };
    const closeView = (m) => {
      setCompact(false);
      const p = m.pos.clone().addScaledVector(m.face, 31).add(new THREE.Vector3(0, 14, 0));
      const t = m.pos.clone().add(new THREE.Vector3(0, 7.4, 0));
      return fitView(p.toArray(), t.toArray(), [...m.anchors, ...m.closeAnchors], { min: 1 });
    };

    // register a part of machine m: tooltip + click (select) + hover (highlight)
    const part = (m, obj, tipFn) => ctx.pickable(obj, {
      tip: tipFn,
      onClick: () => select(m.i),
      onHover: (hit) => { if (hit) hov = m.i; else if (hov === m.i) hov = -1; },
    });
    const instanced = (geo, material, n, place) => {
      const im = new THREE.InstancedMesh(geo, material, n);
      const o = new THREE.Object3D();
      for (let k = 0; k < n; k++) {
        o.position.set(0, 0, 0); o.rotation.set(0, 0, 0); o.scale.set(1, 1, 1);
        place(o, k);
        o.updateMatrix();
        im.setMatrixAt(k, o.matrix);
      }
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingSphere();
      return im;
    };
    // part names shown only in a machine's close-up (hidden in the overview to keep it legible)
    // a point in machine m's own frame, in chapter space (for the fitView anchors)
    const toCh = (m, x, y, z) => new THREE.Vector3(x, y, z).applyMatrix4(m.group.matrix).toArray();
    const closeLabel = (m, html, at, anchor = 0.5) => {
      const l = ctx.label(html, { cls: 'small box' });
      l.center.set(anchor, 0.5);
      l.position.set(...at);
      l.visible = false;
      m.group.add(l);
      m.close.push(l);
      const w = 18 + 5.9 * html.replace(/<[^>]*>/g, '').length; // 10.5px text in a padded box
      m.closeAnchors.push([...toCh(m, ...at), anchor * w, (1 - anchor) * w, 12, 12]);
      return l;
    };
    const Y = new THREE.Vector3(0, 1, 0);
    const arrow =(from, to, hex, { r = 0.045, head = 0.36, opacity = 0.85 } = {}) => {
      const g = new THREE.Group();
      const a = new THREE.Vector3(...from);
      const b = new THREE.Vector3(...to);
      const dir = b.clone().sub(a);
      const len = dir.length();
      dir.normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(Y, dir);
      const m = flat(hex, { opacity });
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len - head, 8), m);
      shaft.quaternion.copy(q);
      shaft.position.copy(a).addScaledVector(dir, (len - head) / 2);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(r * 3.2, head, 12), m);
      cone.quaternion.copy(q);
      cone.position.copy(b).addScaledVector(dir, -head / 2);
      g.add(shaft, cone);
      return g;
    };
    const headTip = (m, title, rows) => () => tip(title, [...rows, ['click', 'close-up and details']]);

    // ------------------------------------------------------------------------------------------
    // Floor: a curved walkway under the arc
    // ------------------------------------------------------------------------------------------
    {
      const span = 0.58;
      const walk = new THREE.Mesh(new THREE.RingGeometry(ARC_R - 8, ARC_R + 8, 96, 1, Math.PI / 2 - span, span * 2), flat('#121a27', { opacity: 0.85 }));
      walk.rotation.x = -Math.PI / 2;
      walk.position.set(0, 0.01, ARC_Z);
      group.add(walk);
      for (const r of [ARC_R - 8, ARC_R + 8]) {
        const edge = new THREE.Mesh(new THREE.RingGeometry(r - 0.08, r + 0.08, 96, 1, Math.PI / 2 - span, span * 2), flat(INK.axis, { opacity: 0.9 }));
        edge.rotation.x = -Math.PI / 2;
        edge.position.set(0, 0.02, ARC_Z);
        group.add(edge);
      }
    }

    // ------------------------------------------------------------------------------------------
    // Common furniture for every machine: plinth, weight ring, BA gauge, labels
    // ------------------------------------------------------------------------------------------
    for (const m of M) {
      const mg = new THREE.Group();
      mg.position.copy(m.pos);
      mg.rotation.y = Math.atan2(m.face.x, m.face.z);
      mg.updateMatrix();
      group.add(mg);
      m.group = mg;
      // where this machine and its labels reach (px sizes measured at 1600 x 900)
      const gy = PLINTH_H + m.ba * GAUGE_H;
      m.nameAnchor = [...toCh(m, 0, NAME_Y, 0), 82, 82, 22, 22]; // shrinks in compact mode
      m.anchors.push(
        [...toCh(m, -6.7, 0, 0), 0, 0, 0, 0], [...toCh(m, 6.7, 0, 0), 0, 0, 0, 0],
        [...toCh(m, 0, 0, -6.7), 0, 0, 0, 0], [...toCh(m, 0, 0.2, 7.8), 36, 36, 9, 9],
        m.nameAnchor, [...toCh(m, 4.3, PLINTH_H + GAUGE_H, 1.9), 0, 0, 0, 0],
        [...toCh(m, 5.3, gy, 1.9), 0, m.key === 'svm' ? 100 : 62, 9, 9],
      );

      const summary = headTip(m, m.name, [
        ['out-of-fold balanced accuracy', fmt(m.ba, 4)],
        ['blend weight', String(m.w)],
        [m.key === 'svm' ? 'score scale' : 'temperature', m.key === 'svm' ? String(m.scale) : String(m.T)],
        ['reads', DETAILS[m.key].short],
      ]);

      const plinth = new THREE.Mesh(new THREE.CylinderGeometry(PLINTH_R, PLINTH_R + 0.3, PLINTH_H, 48).translate(0, PLINTH_H / 2, 0), mat('#1a2230', { glow: 0.12 }));
      mg.add(plinth);
      part(m, plinth, summary);
      const rim = new THREE.Mesh(new THREE.RingGeometry(PLINTH_R - 0.3, PLINTH_R, 64), flat(m.color, { opacity: 0.55 }));
      rim.rotation.x = -Math.PI / 2;
      rim.position.y = PLINTH_H + 0.01;
      mg.add(rim);

      // weight ring on the floor, centred on the front: a full turn would be weight 1.0
      const ringTip = headTip(m, `${m.short}: weight in the blend`, [
        ['weight', String(m.w)],
        [m.key === 'svm' ? 'score scale' : 'temperature', m.key === 'svm' ? String(m.scale) : String(m.T)],
        ['blend term', termText(m)],
        ['ring', 'a full turn would be 1.0'],
      ]);
      const track = new THREE.Mesh(new THREE.RingGeometry(6.1, 6.7, 96), flat(INK.axis, { opacity: 0.75 }));
      track.rotation.x = -Math.PI / 2;
      track.position.y = 0.025;
      mg.add(track);
      const arc = new THREE.Mesh(new THREE.RingGeometry(6.1, 6.7, 96, 1, -Math.PI / 2 - m.w * Math.PI, m.w * Math.PI * 2), flat(m.color, { opacity: 0.95 }));
      arc.rotation.x = -Math.PI / 2;
      arc.position.y = 0.035;
      mg.add(arc);
      part(m, arc, ringTip);
      part(m, track, ringTip);
      const wl = ctx.label(`<span class="muted">weight</span> ${m.w}`, { cls: 'small num' });
      wl.position.set(0, 0.2, 7.8);
      mg.add(wl);

      // balanced-accuracy gauge: glass tube 0..1, fill = BA, ink ring = base blend, ticks = folds
      const gg = new THREE.Group();
      gg.position.set(4.3, PLINTH_H, 1.9);
      mg.add(gg);
      const glass = new THREE.Mesh(new THREE.CylinderGeometry(0.44, 0.44, GAUGE_H, 24, 1, true).translate(0, GAUGE_H / 2, 0),
        new THREE.MeshBasicMaterial({ color: INK.ink2, transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false }));
      gg.add(glass);
      const fill = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 1, 20).translate(0, 0.5, 0), mat(m.color, { glow: 0.4 }));
      fill.scale.y = m.ba * GAUGE_H;
      gg.add(fill);
      // The experts' out-of-fold predictions come from CHEN Han's own five folds, which hold out other
      // prompts than the LoRA folds; build_data.py scores every member on the LoRA folds.
      const expert = m.key === 'q8' || m.key === 'wemm4';
      const gaugeTip = headTip(m, `${m.short}: out-of-fold balanced accuracy`, [
        ['balanced accuracy', fmt(m.ba, 4)],
        ...(expert ? [['heads', 'plain only (no prompt groups)']] : []),
        ['base blend (ink ring)', `${fmt(blendBA, 4)}, no prompt groups`],
        [expert ? 'on the LoRA folds' : 'folds', m.folds.map((f) => fmt(f, 3)).join(' · ')],
        ['gauge', '0 at the plinth, 1 at the top'],
      ]);
      part(m, fill, gaugeTip);
      part(m, glass, gaugeTip);
      for (const v of [0.25, 0.5, 0.75, 1]) {
        const tick = new THREE.Mesh(new THREE.TorusGeometry(0.46, 0.025, 6, 32), flat(INK.muted, { opacity: 0.8 }));
        tick.rotation.x = Math.PI / 2;
        tick.position.y = v * GAUGE_H;
        gg.add(tick);
      }
      const blendRing = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.07, 8, 40), flat(INK.ink));
      blendRing.rotation.x = Math.PI / 2;
      blendRing.position.y = blendBA * GAUGE_H;
      gg.add(blendRing);
      part(m, blendRing, () => tip('Base blend, before the GLM stage', [['balanced accuracy', fmt(blendBA, 4)], ['prompt groups', 'none (the experts\' centred heads off)'], [`${m.short} alone`, fmt(m.ba, 4)], [`${m.short} − blend`, signed(m.ba - blendBA, 4)]]));
      const foldTicks = instanced(UNIT_BOX_CENTRED, flat(INK.ink2), 5, (o, k) => {
        o.position.set(-0.78, m.folds[k] * GAUGE_H, 0);
        o.scale.set(0.42, 0.07, 0.07);
      });
      gg.add(foldTicks);
      part(m, foldTicks, (hit) => tip(expert ? `${m.short}: LoRA fold ${hit.instanceId}` : `${m.short}: fold ${hit.instanceId}`, [
        ['balanced accuracy', fmt(m.folds[hit.instanceId], 4)],
        [expert ? 'passages of' : 'held out', `${promptsInFold[hit.instanceId]} whole prompts`],
        ...(expert ? [['note', 'CHEN Han\'s own folds hold out other prompts']] : []),
        ['all folds', fmt(m.ba, 4)],
      ]));
      const bl = ctx.label(`<span class="muted">BA</span> ${fmt(m.ba, 3)}`, { cls: 'num' });
      bl.center.set(0, 0.5);
      bl.position.set(1.0, m.ba * GAUGE_H, 0);
      gg.add(bl);
      m.labels.push(wl, bl);
      if (m.key === 'svm') {
        const tl = ctx.label(`base blend ${fmt(blendBA, 3)}`, { cls: 'small' });
        tl.center.set(0, 0.5);
        tl.position.set(1.0, blendBA * GAUGE_H, 0);
        gg.add(tl);
        m.labels.push(tl);
      }

      // name
      const nl = ctx.label(`<span class="dot" style="background:${m.color}"></span>${esc(m.short)}<span class="sub" style="font-size:11px;font-weight:400;color:var(--ink-2)"><br>${esc(m.name)}</span>`, { cls: 'big' });
      nl.position.set(0, NAME_Y, 0);
      mg.add(nl);
      m.labels.push(nl);
      m.sub = nl.userData.inner.querySelector('.sub');
      m.nameLabel = nl;
      m.parts = { rim, fill };
    }

    // ------------------------------------------------------------------------------------------
    // The five machines
    // ------------------------------------------------------------------------------------------
    // 1. SVM: a lattice of n-gram features cut by a separating plane, a comb of 29 style features
    {
      const m = M[0];
      const mg = m.group;
      const rand = mulberry32(11);
      const strata = [
        { name: 'character 1-grams', kind: 'char', count: 12 },
        { name: 'character 2-grams', kind: 'char', count: 18 },
        { name: 'character 3-grams', kind: 'char', count: 24 },
        { name: 'character 4-grams', kind: 'char', count: 30 },
        { name: 'character 5-grams', kind: 'char', count: 34 },
        { name: 'word 1-grams', kind: 'word', count: 22 },
        { name: 'word 2-grams', kind: 'word', count: 30 },
      ];
      const cloud = new THREE.Group();
      cloud.position.set(-0.7, 5.4, -0.2);
      mg.add(cloud);
      spinners.push({ obj: cloud, amp: 0.16, speed: 0.22 });
      const planeQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.15, 0.7, 0.62));
      const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(planeQ);
      const pts = [];
      strata.forEach((s, si) => {
        const cols = Math.ceil(Math.sqrt(s.count * 1.5));
        const rows = Math.ceil(s.count / cols);
        for (let k = 0; k < s.count; k++) {
          const c = k % cols;
          const r = Math.floor(k / cols);
          const p = new THREE.Vector3(
            -3 + ((c + 0.5) / cols) * 6 + (rand() - 0.5) * 0.35,
            -3 + si + (rand() - 0.5) * 0.3,
            -2 + ((r + 0.5) / rows) * 4 + (rand() - 0.5) * 0.35,
          );
          pts.push({ p, si, side: p.dot(normal) > 0 });
        }
      });
      const ptMesh = instanced(new THREE.IcosahedronGeometry(0.15, 0), new THREE.MeshBasicMaterial({ color: 0xffffff }), pts.length, (o, k) => o.position.copy(pts[k].p));
      const cMine = new THREE.Color(m.color);
      const cRest = new THREE.Color(INK.ink2).multiplyScalar(0.75);
      pts.forEach((q, k) => ptMesh.setColorAt(k, q.side ? cMine : cRest));
      ptMesh.instanceColor.needsUpdate = true;
      cloud.add(ptMesh);
      part(m, ptMesh, (hit) => {
        const q = pts[hit.instanceId];
        const s = strata[q.si];
        return tip(`Feature: ${s.name}`, [
          ['block', s.kind === 'char' ? 'TF-IDF, char_wb 1-5-grams' : 'TF-IDF, word 1-2-grams, lowercased'],
          ['weighting', 'sublinear tf, min_df 2'],
          ['side of this plane', q.side ? 'votes for this model' : 'votes against'],
          ['planes', '18, one per model (one-vs-rest)'],
        ]);
      });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(7.6, 7.6), new THREE.MeshBasicMaterial({ color: INK.ink, transparent: true, opacity: 0.11, side: THREE.DoubleSide, depthWrite: false }));
      plane.quaternion.copy(planeQ);
      cloud.add(plane);
      const h = 3.8;
      const frameCurve = [[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0], [-h, -h, 0]].map((p) => new THREE.Vector3(...p).applyQuaternion(planeQ));
      const frame = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(frameCurve, false, 'catmullrom', 0), 64, 0.06, 6, false), flat(INK.ink, { opacity: 0.7 }));
      cloud.add(frame);
      part(m, frame, () => tip('LinearSVC hyperplane', [['C', '0.5, balanced class weights'], ['planes', '18, one per model (one-vs-rest)'], ['blend term', termText(m)]]));
      // the style comb along the front of the plinth
      const comb = instanced(UNIT_BOX, mat(m.color, { glow: 0.45 }), STYLE_FEATURES.length, (o, k) => {
        o.position.set(-3.9 + k * 0.215, PLINTH_H, 3.7);
        o.scale.set(0.13, 0.9, 0.34);
      });
      mg.add(comb);
      part(m, comb, (hit) => {
        const [name, kind] = STYLE_FEATURES[hit.instanceId];
        return tip(`Style feature: ${name}`, [['what', STYLE_KIND[kind]], ['scaling', 'standardised, block weight 0.2'], ['feature', `${hit.instanceId + 1} of ${STYLE_FEATURES.length}`]]);
      });
      closeLabel(m, 'n-gram lattice (TF-IDF)', [-0.7, 10.2, -0.2]);
      closeLabel(m, 'separating hyperplane', [-4.9, 6.2, 0.4], 1);
      closeLabel(m, `${STYLE_FEATURES.length} style features`, [-4.2, 1.5, 4.4], 1);
    }

    // 2. Qwen3-14B LoRA: 24 decoder slabs with LoRA side plates, a seam at the GPU split, 8 taps
    {
      const m = M[1];
      const mg = m.group;
      const TAPS = [2, 4, 6, 8, 12, 16, 20, 24];
      const yOf = (l) => 1.75 + l * 0.44 + (l >= 10 ? 0.5 : 0); // base of decoder layer l (0-based)
      const emb = slab(5.4, 0.45, 3.8, '#2a3446', { glow: 0.2, radius: 0.2 });
      emb.position.set(-0.3, PLINTH_H, 0);
      mg.add(emb);
      part(m, emb, headTip(m, 'Token embeddings', [['device', 'GPU 0'], ['precision', 'fp16, frozen']]));
      const layers = instanced(new THREE.BoxGeometry(5, 0.3, 3.4).translate(0, 0.15, 0), mat(m.color, { glow: 0.3 }), 24, (o, l) => o.position.set(-0.3, yOf(l), 0));
      mg.add(layers);
      const plates = instanced(new THREE.BoxGeometry(0.1, 0.26, 2.7).translate(0, 0.15, 0), mat(INK.ink2, { glow: 0.3 }), 24, (o, l) => o.position.set(2.27, yOf(l), 0));
      mg.add(plates);
      const layerTip = (hit) => {
        // l is the 0-based index (the GPU split counts 0-9 / 10-23); the head's depths count from 1
        const l = hit.instanceId;
        return tip(`Decoder layer ${l + 1} of 24 (index ${l})`, [
          ['device', l <= 9 ? 'GPU 0 (embeddings, indices 0-9)' : 'GPU 1 (indices 10-23)'],
          ['LoRA', 'r = 16, alpha = 32, every linear layer'],
          ['read by the head', TAPS.includes(l + 1) ? `yes: mean state after layer ${l + 1}` : 'no'],
        ]);
      };
      part(m, layers, layerTip);
      part(m, plates, (hit) => tip(`LoRA adapters, layer ${hit.instanceId + 1} of 24`, [['rank', '16 (alpha 32)'], ['on', 'every linear layer'], ['stage 1', '1 epoch, 193k Open Pool passages'], ['stage 2', '2 epochs on train.csv']]));
      const seam = new THREE.Mesh(new THREE.BoxGeometry(6.1, 0.05, 4.1), flat(INK.ink, { opacity: 0.6 }));
      seam.position.set(-0.3, yOf(10) - 0.1, 0);
      mg.add(seam);
      part(m, seam, headTip(m, 'Two-GPU split', [['GPU 0', 'embeddings and layers 0-9'], ['GPU 1', 'layers 10-23'], ['why', '16.2 GiB in fp16: too big for one T4'], ['more', 'chapter 8']]));
      const head = new THREE.Vector3(-4.35, 7.6, 0.2);
      const hb = new THREE.Mesh(UNIT_BOX_CENTRED, mat(m.color, { glow: 0.55 }));
      hb.scale.set(0.9, 1.9, 0.9);
      hb.position.copy(head);
      mg.add(hb);
      const hg = glow(m.color, 3.2, 0.35);
      hg.position.copy(head);
      mg.add(hg);
      pulses.push({ mat: hg.material, base: 0.3, amp: 0.12, speed: 1.4, phase: 0 });
      part(m, hb, headTip(m, 'Pooled head', [['reads', 'mean state after layers 2, 4, 6, 8, 12, 16, 20, 24'], ['then', 'LayerNorm each, concatenate, 1 linear layer'], ['out', '18 logits / T = 1.6615'], ['adapters', '6, averaged at test time']]));
      TAPS.forEach((d, k) => {
        const y = yOf(d - 1) + 0.15;
        const { mesh, curve } = tube([[-2.8, y, 0], [-3.7, (y + head.y) / 2, 0.35], [head.x + 0.3, head.y, head.z]], 0.05, m.color, { opacity: 0.75, glow: 0.5, segments: 20 });
        mg.add(mesh);
        const f = flow(curve, { count: 4, hex: INK.ink, size: 0.32, speed: 0.35, jitter: 0.02, seed: 20 + k });
        mg.add(f);
        flows.push(f);
      });
      closeLabel(m, 'GPU 0 · embeddings, layers 0-9', [-0.3, yOf(4) + 0.15, 2.3]);
      closeLabel(m, 'GPU 1 · layers 10-23', [-0.3, yOf(17) + 0.15, 2.3]);
      closeLabel(m, 'pooled head', [head.x, head.y + 1.6, head.z]);
      closeLabel(m, 'LoRA plates', [2.3, yOf(23) + 1.0, 0]);
    }

    // 3. ModernBERT-large: a 28-layer encoder with arrows running both ways, 4 taps
    {
      const m = M[2];
      const mg = m.group;
      const TAPS = [7, 14, 21, 28];
      const yOf = (l) => 1.6 + l * 0.37;
      const layers = instanced(new THREE.BoxGeometry(4.4, 0.22, 3.0).translate(0, 0.11, 0), mat(m.color, { glow: 0.3 }), 28, (o, l) => o.position.set(-0.3, yOf(l), 0));
      mg.add(layers);
      part(m, layers, (hit) => {
        const l = hit.instanceId + 1;
        return tip(`Encoder layer ${l} of 28`, [['attention', 'bidirectional: each token sees both sides'], ['read by the head', TAPS.includes(l) ? `yes: mean state after layer ${l}` : 'no'], ['hidden size', '1024']]);
      });
      const arrowTip = headTip(m, 'Bidirectional attention', [['decoder (Qwen3, Mistral)', 'a token sees only the words before it'], ['encoder (ModernBERT)', 'a token sees the words on both sides'], ['context', 'up to 512 tokens']]);
      [3.3, 6.0, 8.7, 11.2].forEach((y, k) => {
        const z = 1.75;
        const right = arrow([-2.2, y + 0.2, z], [1.6, y + 0.2, z], INK.ink, { opacity: 0.85 });
        const left = arrow([1.6, y - 0.2, z], [-2.2, y - 0.2, z], INK.ink, { opacity: 0.85 });
        mg.add(right, left);
        right.children.forEach((c) => part(m, c, arrowTip));
        left.children.forEach((c) => part(m, c, arrowTip));
        const fr = flow(new THREE.LineCurve3(new THREE.Vector3(-2.2, y + 0.2, z + 0.05), new THREE.Vector3(1.3, y + 0.2, z + 0.05)), { count: 3, hex: m.color, size: 0.45, speed: 0.4, jitter: 0, seed: 40 + k });
        const fl = flow(new THREE.LineCurve3(new THREE.Vector3(1.6, y - 0.2, z + 0.05), new THREE.Vector3(-1.9, y - 0.2, z + 0.05)), { count: 3, hex: m.color, size: 0.45, speed: 0.4, jitter: 0, seed: 50 + k });
        mg.add(fr, fl);
        flows.push(fr, fl);
      });
      const head = new THREE.Vector3(-4.3, 7.0, 0.2);
      const hb = new THREE.Mesh(UNIT_BOX_CENTRED, mat(m.color, { glow: 0.55 }));
      hb.scale.set(0.9, 1.6, 0.9);
      hb.position.copy(head);
      mg.add(hb);
      const hg = glow(m.color, 3, 0.35);
      hg.position.copy(head);
      mg.add(hg);
      pulses.push({ mat: hg.material, base: 0.3, amp: 0.12, speed: 1.4, phase: 1.2 });
      part(m, hb, headTip(m, 'Pooled head', [['reads', 'masked mean after layers 7, 14, 21, 28'], ['then', 'LayerNorm each, dropout 0.1, 1 linear layer'], ['out', '18 logits / T = 1.0797, mean over 5 folds']]));
      TAPS.forEach((d, k) => {
        const y = yOf(d - 1) + 0.11;
        const { mesh, curve } = tube([[-2.5, y, 0], [-3.5, (y + head.y) / 2, 0.35], [head.x + 0.3, head.y, head.z]], 0.06, m.color, { opacity: 0.75, glow: 0.5, segments: 20 });
        mg.add(mesh);
        const f = flow(curve, { count: 4, hex: INK.ink, size: 0.32, speed: 0.35, jitter: 0.02, seed: 60 + k });
        mg.add(f);
        flows.push(f);
      });
      closeLabel(m, 'attention runs both ways', [-0.3, 12.7, 1.8]);
      closeLabel(m, 'pooled head · depths 7, 14, 21, 28', [head.x, head.y + 1.5, head.z]);
    }

    // 4. Qwen3-Embedding-8B expert: a 36-layer column, 8 taps into a bus, a plain and a centred
    //    head that mix; the centred head reads the passage against its prompt group's mean
    {
      const m = M[3];
      const mg = m.group;
      const DEPTHS = [3, 6, 9, 12, 18, 24, 30, 36];
      const yOf = (l) => 1.5 + l * 0.29;
      const colX = -2.7;
      const discs = instanced(new THREE.CylinderGeometry(1.45, 1.45, 0.16, 28).translate(0, 0.08, 0), mat(m.color, { glow: 0.3 }), 36, (o, l) => o.position.set(colX, yOf(l), 0));
      mg.add(discs);
      part(m, discs, (hit) => {
        const l = hit.instanceId + 1;
        return tip(`Embedding layer ${l} of 36`, [['LoRA', 'rank 16 on q, k, v, o, gate, up, down'], ['read by the heads', DEPTHS.includes(l) ? `yes: last-token state after layer ${l}` : 'no']]);
      });
      const bus = new THREE.Vector3(-0.2, 7.2, 0);
      const busM = new THREE.Mesh(new THREE.SphereGeometry(0.3, 16, 12), mat(INK.ink2, { glow: 0.4 }));
      busM.position.copy(bus);
      mg.add(busM);
      part(m, busM, headTip(m, 'Multi-depth features', [['depths', '3, 6, 9, 12, 18, 24, 30, 36'], ['pooling', 'last token, a LayerNorm each'], ['into', 'both heads']]));
      DEPTHS.forEach((d, k) => {
        const y = yOf(d - 1) + 0.08;
        const { mesh } = tube([[colX + 1.4, y, 0], [-0.9, (y + bus.y) / 2, 0.2], [bus.x, bus.y, bus.z]], 0.045, m.color, { opacity: 0.7, glow: 0.45, segments: 16 });
        mg.add(mesh);
      });
      const P = new THREE.Vector3(1.35, 9.7, 0);
      const C = new THREE.Vector3(1.35, 5.3, 0);
      const plain = new THREE.Mesh(UNIT_BOX_CENTRED, mat(m.color, { glow: 0.55 }));
      plain.scale.setScalar(1.05);
      plain.position.copy(P);
      mg.add(plain);
      const cent = new THREE.Mesh(UNIT_BOX_CENTRED, mat(m.color, { glow: 0.4 }));
      cent.scale.setScalar(1.05);
      cent.position.copy(C);
      mg.add(cent);
      const centRing = new THREE.Mesh(new THREE.TorusGeometry(0.95, 0.05, 6, 40), flat(INK.ink, { opacity: 0.8 }));
      centRing.position.copy(C);
      centRing.rotation.x = Math.PI / 2;
      mg.add(centRing);
      part(m, plain, headTip(m, 'Plain head', [['reads', 'the passage on its own'], ['share', 'at least 0.5 of the mix']]));
      const centTip = headTip(m, 'Centred head', [['reads', 'the passage minus its prompt group\'s mean'], ['share', 'at most 0.5, chosen per fold'], ['applies to', 'groups of 2 to 18 passages']]);
      part(m, cent, centTip);
      part(m, centRing, centTip);
      const flows8 = [];
      flows8.push(tube([bus, [0.6, 8.6, 0], P], 0.09, m.color, { opacity: 0.8, glow: 0.5, segments: 16 }));
      flows8.push(tube([bus, [0.6, 6.0, 0], C], 0.09, m.color, { opacity: 0.8, glow: 0.5, segments: 16 }));
      // the mixer: plain (thick pipe) and centred (thin pipe) meet in a ring
      const MX = new THREE.Vector3(2.1, 12.4, 0);
      const mixer = new THREE.Mesh(new THREE.TorusGeometry(0.55, 0.16, 10, 32), mat(m.color, { glow: 0.65 }));
      mixer.position.copy(MX);
      mg.add(mixer);
      const mg8 = glow(m.color, 3.2, 0.4);
      mg8.position.copy(MX);
      mg.add(mg8);
      pulses.push({ mat: mg8.material, base: 0.35, amp: 0.15, speed: 1.2, phase: 0.4 });
      part(m, mixer, headTip(m, 'Mix of the two heads', [['per fold', 'log_softmax((1 − s)·plain + s·centred)'], ['s', 'at most 0.5'], ['then', 'mean over 5 folds, / T = 1.0259'], ['blend weight', String(m.w)]]));
      flows8.push(tube([P, [1.8, 11.2, 0], MX], 0.13, m.color, { opacity: 0.85, glow: 0.5, segments: 16 }));
      flows8.push(tube([C, [2.8, 6.6, 0], [2.9, 10.6, 0], MX], 0.055, m.color, { opacity: 0.85, glow: 0.5, segments: 24 }));
      flows8.forEach(({ mesh, curve }, k) => {
        mg.add(mesh);
        const f = flow(curve, { count: k >= 2 ? (k === 2 ? 5 : 2) : 4, hex: INK.ink, size: 0.34, speed: 0.3, jitter: 0.02, seed: 70 + k });
        mg.add(f);
        flows.push(f);
      });
      // the prompt group: group-mates around their mean; this passage in the member colour
      const G = new THREE.Vector3(1.4, 2.6, 2.6);
      const mates = new THREE.Group();
      mates.position.copy(G);
      mg.add(mates);
      spinners.push({ obj: mates, speed: 0.35 });
      const mean = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.05, 6, 24), flat(INK.ink));
      mean.rotation.x = Math.PI / 2;
      mates.add(mean);
      const n = 6;
      const mateTip = headTip(m, 'A prompt group', [['what', 'passages that look like answers to one prompt'], ['found by', 'capped_agglo on TF-IDF cosine'], ['cap', '18 passages, similarity ≥ 0.15'], ['used by', 'the experts\' centred heads only']]);
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2;
        const pos = [Math.cos(a) * 0.95, Math.sin(a * 2) * 0.15, Math.sin(a) * 0.95];
        const s = new THREE.Mesh(new THREE.SphereGeometry(k === 0 ? 0.22 : 0.17, 14, 10), k === 0 ? mat(m.color, { glow: 0.6 }) : mat(INK.ink2, { glow: 0.3 }));
        s.position.set(...pos);
        mates.add(s);
        part(m, s, k === 0 ? headTip(m, 'This passage', [['centred head reads', 'it minus the group mean'], ['group', '2 to 18 passages for the centred share']]) : mateTip);
        const ln = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.95, 4), flat(INK.muted, { opacity: 0.8 }));
        ln.position.set(pos[0] / 2, pos[1] / 2, pos[2] / 2);
        ln.quaternion.setFromUnitVectors(Y, new THREE.Vector3(...pos).normalize());
        mates.add(ln);
      }
      part(m, mean, mateTip);
      const { mesh: gm, curve: gc } = tube([G, [1.4, 3.9, 1.6], [C.x, C.y - 0.55, C.z + 0.1]], 0.045, INK.ink2, { opacity: 0.7, glow: 0.3, segments: 16 });
      mg.add(gm);
      const gf = flow(gc, { count: 3, hex: m.color, size: 0.34, speed: 0.3, jitter: 0, seed: 90 });
      mg.add(gf);
      flows.push(gf);
      closeLabel(m, 'plain head', [P.x - 0.8, P.y, P.z], 1);
      closeLabel(m, 'centred head', [C.x, C.y - 1.15, C.z]);
      closeLabel(m, 'mix · centred share ≤ 0.5', [MX.x, MX.y + 1.2, MX.z]);
      closeLabel(m, 'prompt group', [G.x - 1.3, G.y, G.z], 1);
      closeLabel(m, '8 depths', [-0.8, 5.3, 0.3], 1);
    }

    // 5. WeMM-Embedding-4B expert: five fold columns, three on cuda:0 and two on cuda:1
    {
      const m = M[4];
      const mg = m.group;
      const DEPTHS = [3, 6, 8, 11, 16, 22, 27, 32];
      const foldX = [-3.85, -2.55, -1.25, 0.75, 2.05];
      const yOf = (l) => 1.62 + l * 0.27;
      const b0 = slab(4.5, 0.32, 3.4, '#273041', { glow: 0.2, radius: 0.18 });
      b0.position.set(-2.55, PLINTH_H, 0);
      const b1 = slab(3.2, 0.32, 3.4, '#273041', { glow: 0.2, radius: 0.18 });
      b1.position.set(1.4, PLINTH_H, 0);
      mg.add(b0, b1);
      part(m, b0, headTip(m, 'GPU 0 (cuda:0)', [['runs', 'folds 0, 1, 2'], ['in parallel with', 'GPU 1'], ['speed', 'about 10.1 min a fold (effective) per 4k passages']]));
      part(m, b1, headTip(m, 'GPU 1 (cuda:1)', [['runs', 'folds 3, 4'], ['in parallel with', 'GPU 0'], ['check', '24 of 24 probe passages match']]));
      for (const [x0, x1] of [[-4.75, -0.35], [-0.15, 2.95]]) {
        const edge = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, 0.06, 0.06), flat(m.color, { opacity: 0.9 }));
        edge.position.set((x0 + x1) / 2, PLINTH_H + 0.33, 1.7);
        mg.add(edge);
      }
      const discs = instanced(new THREE.CylinderGeometry(0.55, 0.55, 0.13, 20).translate(0, 0.065, 0), mat(m.color, { glow: 0.3 }), 5 * 32, (o, k) => {
        o.position.set(foldX[Math.floor(k / 32)], yOf(k % 32), 0);
      });
      mg.add(discs);
      part(m, discs, (hit) => {
        const f = Math.floor(hit.instanceId / 32);
        const l = (hit.instanceId % 32) + 1;
        return tip(`Fold ${f}, layer ${l} of 32`, [['device', f <= 2 ? 'cuda:0 (folds 0-2)' : 'cuda:1 (folds 3-4)'], ['model', 'WeMM-Embedding-4B, Qwen3.5 linear-attention hybrid'], ['read by the heads', DEPTHS.includes(l) ? `yes: last-token state after layer ${l}` : 'no']]);
      });
      const MG = new THREE.Vector3(-0.9, 12.6, 0);
      const merge = new THREE.Mesh(new THREE.SphereGeometry(0.5, 20, 14), mat(m.color, { glow: 0.65 }));
      merge.position.copy(MG);
      mg.add(merge);
      const mgl = glow(m.color, 3.2, 0.4);
      mgl.position.copy(MG);
      mg.add(mgl);
      pulses.push({ mat: mgl.material, base: 0.35, amp: 0.15, speed: 1.2, phase: 2 });
      part(m, merge, headTip(m, 'Mean over the five folds', [['each fold', 'plain + centred heads, calibrated'], ['then', '/ T = 1.0411'], ['blend weight', String(m.w)]]));
      foldX.forEach((x, k) => {
        const top = yOf(31) + 0.2;
        const { mesh, curve } = tube([[x, top, 0], [x * 0.6 + MG.x * 0.4, top + 1.2, 0], MG], 0.06, m.color, { opacity: 0.75, glow: 0.5, segments: 16 });
        mg.add(mesh);
        const f = flow(curve, { count: 3, hex: INK.ink, size: 0.32, speed: 0.35, jitter: 0.02, seed: 100 + k });
        mg.add(f);
        flows.push(f);
      });
      closeLabel(m, 'cuda:0 · folds 0-2', [-2.55, PLINTH_H + 0.2, 2.4]);
      closeLabel(m, 'cuda:1 · folds 3-4', [1.4, PLINTH_H + 0.2, 2.4]);
      closeLabel(m, 'mean over 5 folds', [MG.x, MG.y + 1.1, MG.z]);
    }

    // ------------------------------------------------------------------------------------------
    // Selection: a close-up of one machine, with its details in the panel
    // ------------------------------------------------------------------------------------------
    const swatch = (hex) => `<i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${hex};margin-right:6px;vertical-align:0"></i>`;
    const detailHtml = (m) => {
      const d = DETAILS[m.key];
      return `
        <h3>${swatch(m.color)}${esc(m.name)}</h3>
        <p><strong>Reads:</strong> ${esc(d.reads)}.</p>
        <p><strong>Trained on:</strong> ${esc(d.train)}</p>
        <p><strong>Architecture:</strong> ${esc(d.arch)}</p>
        <p><strong>In the blend:</strong> weight ${m.w}, ${m.key === 'svm' ? `score scale ${m.scale}` : `temperature ${m.T}`}; the term is <code>${esc(termText(m))}</code>.</p>
        <p><strong>Out of fold:</strong> balanced accuracy ${fmt(m.ba, 4)}${m.key === 'q8' || m.key === 'wemm4'
          ? ` with the plain head only (no prompt groups, so the centred head is off); on the passages of the five LoRA folds ${m.folds.map((f) => fmt(f, 4)).join(' · ')} (CHEN Han's own folds hold out other prompts)`
          : `; by fold ${m.folds.map((f) => fmt(f, 4)).join(' · ')}`}.</p>
        <p>${esc(d.note(data))}</p>
        <div class="btn-row"><button type="button" class="panel-btn" data-back>Back to all five</button></div>
        <p class="src">Sources: data.js (members.${m.key}, v18.${m.key}); ${esc(d.src)}.</p>`;
    };
    const syncButtons = () => {
      if (!panelEl) return;
      panelEl.querySelectorAll('[data-member]').forEach((b) => {
        const k = Number(b.dataset.member);
        b.setAttribute('aria-pressed', String(k === sel));
      });
    };
    const select = (i) => {
      if (i === sel) return;
      sel = i;
      const dur = ctx.reducedMotion ? 0 : 1.3;
      M.forEach((m) => {
        m.labels.forEach((l) => { l.visible = sel < 0 || sel === m.i; });
        m.close.forEach((l) => { l.visible = sel === m.i; });
      });
      if (sel < 0) {
        ctx.setDetail(null);
        ctx.flyTo(overview(), dur);
        ctx.announce('All five judges');
      } else {
        const m = M[sel];
        ctx.setDetail(detailHtml(m));
        ctx.flyTo(closeView(m), dur);
        ctx.announce(`${m.name}: balanced accuracy ${fmt(m.ba, 3)}, weight ${m.w}`);
        const back = panelEl?.querySelector('#p-detail [data-back]');
        // the detail (and this button) goes away: hand focus to the same control in the body
        back?.addEventListener('click', () => { select(-1); panelEl?.querySelector('[data-member="-1"]')?.focus(); });
        const det = panelEl?.querySelector('#p-detail');
        if (det) panelEl.scrollTop = det.offsetTop - 16;
      }
      syncButtons();
    };

    // ------------------------------------------------------------------------------------------
    // Panel
    // ------------------------------------------------------------------------------------------
    const items = [...M.map((m) => ({ label: m.short, color: m.color })), { label: 'base blend (ink ring)', color: INK.ink }];
    const body = `
      ${legend(items)}
      <p><strong>Glass gauge:</strong> the judge's own out-of-fold balanced accuracy, from 0 at the plinth to 1 at the top; the five small ticks are the five prompt-grouped folds and the ink ring is the base blend (${fmt(blendBA, 3)}). <strong>Floor ring:</strong> its weight in the blend, where a full turn would be 1.0.</p>
      <p>No judge reaches the blend alone. The best, ${esc(best.short)}, scores ${fmt(best.ba, 4)}; the five together score ${fmt(blendBA, 4)} before the GLM stage (${signed(blendBA - best.ba, 4)}). Both numbers are without prompt groups, so the two experts use their plain heads only; with TF-IDF prompt groups feeding the centred heads the base blend scores ${fmt(data.base_blend.groups.ba, 4)}. These are V18's own groups: its dense Qwen3-Embedding-8B grouping step fell back to them, and dense groups first ran in V19.</p>
      <h3>How the votes combine</h3>
      <p>Each judge's 18 scores become log-probabilities, rescaled by a temperature (the SVM's scores are multiplied by a scale instead), and are added with the weights on the floor: <code>${M[0].w}·ls(${M[0].scale}·svm) + ${M[1].w}·ls(z14/${M[1].T}) + ${M[2].w}·ls(zMB/${M[2].T})</code>, renormalised, then the two experts are added in turn (${M[3].w} and ${M[4].w}). Four of them (SVM, Qwen3-14B and the two experts) are Tier 1's nested-CV NLL-optimal log-linear weights; ModernBERT's ${M[2].w} took Mistral-7B's slot (0.1022 in Tier 1) in the phase-2 test-like evaluation. Log-linear weights need not sum to 1. Chapter 4 opens the blend.</p>
      <h3>Who left the bench</h3>
      <p>The Qwen3-4B and 8B LoRAs were dropped: without them the out-of-fold score improves and GPU time is freed. ModernBERT-large replaced Mistral-7B in V18, about 40 min faster.</p>
      <h3>Close-ups</h3>
      <div class="btn-row" role="group" aria-label="Close-up of one judge">
        ${M.map((m) => `<button type="button" class="panel-btn" data-member="${m.i}" aria-pressed="false">${esc(m.short)}</button>`).join('')}
        <button type="button" class="panel-btn" data-member="-1" aria-pressed="true">Back to all five</button>
      </div>
      <p class="muted">Hover any part of a machine for what it is; click a machine for its training data, architecture and fold scores.</p>
      <p class="src">Sources: data.js (members: standalone out-of-fold scores recomputed by build_data.py on the LoRA folds; v18 weights and temperatures; base_blend.plain and .groups), reports/pool2000_w1_cv_metrics.json, reports/phase2_modernbert_eval.json, README; architecture from features.py, lora.py, modernbert.py, native_q8.py, native_wemm4.py.</p>`;

    const panel = {
      lede: '<p>Five models read each passage and score all 18 suspects. Each one reads differently: character n-grams and punctuation, a decoder LLM with LoRA adapters, a bidirectional encoder, and two embedding experts.</p>',
      stats: [
        { label: 'judges in V18', value: String(M.length), note: 'each scores all 18' },
        { label: 'best single judge', value: fmt(best.ba, 3), note: `${best.short}, out of fold` },
        { label: 'base blend', value: fmt(blendBA, 4), note: 'before the GLM stage, no prompt groups' },
        { label: 'heaviest weight', value: String(heaviest.w), note: heaviest.short },
      ],
      body,
      table: table('The five judges of V18 (balanced accuracy out of fold, by prompt-grouped folds; the two experts with their plain heads only)', ['Judge', 'Reads', 'OOF BA', 'Weight', 'T / scale'], [
        ...M.map((m) => [m.name, DETAILS[m.key].short, fmt(m.ba, 4), m.w, m.key === 'svm' ? `× ${m.scale}` : m.T]),
        ['Base blend (before GLM, no prompt groups)', 'all five', fmt(blendBA, 4), '–', '–'],
      ]),
    };

    const BASE_GLOW = 0.4;
    const resetSelection = () => {
      sel = -1;
      hov = -1;
      M.forEach((m) => {
        m.labels.forEach((l) => { l.visible = true; });
        m.close.forEach((l) => { l.visible = false; });
      });
    };
    return {
      group,
      // a getter: the shell reads it on each arrival and resize, so the framing follows the window's
      // shape and the selection (enter() clears the selection before the shell reads it)
      get view() { return sel < 0 ? overview() : closeView(M[sel]); },
      panel,
      mount(el) {
        panelEl = el;
        el.querySelectorAll('[data-member]').forEach((b) => b.addEventListener('click', () => select(Number(b.dataset.member))));
        syncButtons();
      },
      enter() { resetSelection(); },
      exit() { resetSelection(); },
      update(t, dt) {
        for (const m of M) {
          const target = m.i === hov || m.i === sel ? 1 : 0;
          const h = ctx.reducedMotion || dt === 0 ? target : damp(hl[m.i], target, 10, dt);
          if (Math.abs(h - hl[m.i]) > 1e-4 || dt === 0) {
            hl[m.i] = h;
            m.parts.rim.material.opacity = 0.55 + 0.45 * h;
            m.parts.fill.material.emissiveIntensity = BASE_GLOW + 0.45 * h;
          }
        }
        if (ctx.reducedMotion) return;
        for (const f of flows) f.userData.update(t);
        for (const s of spinners) {
          if (s.amp) s.obj.rotation.y = Math.sin(t * s.speed) * s.amp;
          else s.obj.rotation.y = t * s.speed;
        }
        for (const p of pulses) p.mat.opacity = p.base + p.amp * Math.sin(t * p.speed + p.phase);
      },
    };
  },
};
