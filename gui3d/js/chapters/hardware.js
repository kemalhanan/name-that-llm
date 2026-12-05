// Chapter 8: the hardware. Two T4 cards lie on a bench; above them stands whatever the selected
// stage of the V18 notebook runs on them: the Qwen3-14B trunk split over both cards, ModernBERT's
// five folds on one card, CHEN Han's experts (Q-Emb-8B split at layer 16, WeMM-4B's folds in
// parallel) or GLM-5.3's layer segments. Around the bench a 9-hour track carries the notebook's
// stages in the order they run, the points where submission.parquet is written, the 8.5 h GLM
// deadline (DEADLINE_S) and the 9 h limit. Stage lengths depend on the hidden test's size, which is
// unknown, so the stages are evenly spaced: the track shows order, not duration.
// Numbers: README.md, AGENTS.md, the V18 notebook's constants (DEADLINE_S, GLM_*, fold_s),
// name_that_llm/lora.py (split_trunk), native_q8.py, native_wemm4.py,
// reports/phase2_modernbert_eval.json, data/interim/lora14b_full/meta.json (head depths).
import * as THREE from 'three';
import { BLEND_COLOR, GLM_COLOR, INK, MEMBER_BY_KEY, UNIT_BOX, clamp01, esc, flat, flow, glow, legend, line, mat, slab, table, tip } from '../kit.js';

const COL = {
  svm: MEMBER_BY_KEY.svm.color, q14: MEMBER_BY_KEY.q14.color, mbert: MEMBER_BY_KEY.mbert.color,
  q8: MEMBER_BY_KEY.q8.color, wemm4: MEMBER_BY_KEY.wemm4.color, glm: GLM_COLOR, blend: BLEND_COLOR, cpu: INK.ink2,
};
// hardware stays in neutral greys so it never reads as data
const HW = { bench: '#151c28', pcb: '#1d2533', sink: '#2b3341', fin: '#6f7888', rail: '#3b4453', bracket: '#5e6776', contact: '#9a9890', gauge: '#0f151f', host: '#2e3644', ihs: '#7d8590' };

// The 9-hour track is a stadium (two straights along x, two half circles) around the bench, so the
// scene is wide rather than deep. Offsets below are from its centre line (R_TRACK = 0).
const R_TRACK = 0;
const TR = { L: 18, R: 17, z0: -3 };
const PERIM = 4 * TR.L + 2 * Math.PI * TR.R;
const HOUR = (h) => (h / 9) * 360; // hour -> degrees along the track

// The V18 notebook's stages, in the order its cells run them.
const STAGES = [
  { id: 'setup', short: 'Setup', name: 'Find the inputs, start the clock', col: COL.cpu, where: 'CPU', mode: 'cpu', timing: null, writes: null,
    what: 'Finds every input by globbing /kaggle/input/** (competition data, Open Pool, adapters, base models) and sets T_START, the start of the 9 h budget.' },
  { id: 'svm', short: 'SVM', name: 'TF-IDF + stylometry SVM', col: COL.svm, where: 'CPU', mode: 'cpu', timing: null, writes: null,
    what: 'Draws the style-matched Open Pool sample (2,000 per label, 36,000 rows), fits the LinearSVC on train.csv plus the sample and scores the test set.' },
  { id: 'q14', short: 'Qwen3-14B LoRA', name: 'Qwen3-14B LoRA, 6 adapters', col: COL.q14, where: 'cuda:0 + cuda:1, one process', mode: 'q14', timing: null, writes: null,
    what: 'Loads the 24-layer trunk split over both cards and runs its 6 adapters (all of train.csv + one per fold) one after another; their log-probabilities at T 1.6615 are averaged.' },
  { id: 'mbert', short: 'ModernBERT', name: 'ModernBERT-large, 5 folds', col: COL.mbert, where: 'cuda:0', mode: 'mbert', timing: 'about 2.5 min inference', writes: null,
    what: 'Five fold checkpoints of ModernBERT-large, one after another on the first card, averaged at T 1.0797. It replaced Mistral-7B in V18, about 40 min faster.' },
  { id: 'groups', short: 'Prompt groups', name: 'Test prompt groups', col: COL.cpu, where: 'CPU', mode: 'cpu', timing: null, writes: null,
    what: 'TF-IDF groups on the CPU: capped_agglo on TF-IDF cosine, at most 18 a group, similarity ≥ 0.15 (native_member.prompt_groups). The groups only feed the experts’ centred heads. The cell also has a dense Qwen3-Embedding-8B grouping step, but in the scored V18 run it failed on a missing import and kept the TF-IDF groups; dense groups (similarity 0.70) first ran in V19.' },
  { id: 'blend', short: 'First blend', name: 'First blend (SVM + Qwen3-14B + ModernBERT)', col: COL.blend, where: 'CPU', mode: 'cpu', timing: null, writes: 'first',
    what: '0.1176·ls(3.5298·SVM) + 0.3275·Qwen3-14B + 0.14·ModernBERT, renormalised. Writes submission.parquet straight away: the blend without the experts and without the GLM stage.' },
  { id: 'q8', short: 'Q-Emb-8B expert', name: 'CHEN Han’s Qwen3-Embedding-8B expert', col: COL.q8, where: 'cuda:0 + cuda:1, one worker process', mode: 'q8', timing: 'planned at 900 s a fold per 4,000 passages', writes: 'rewrite',
    what: '5 fold states; embeddings and layers 0–15 on cuda:0, layers 16–35 on cuda:1 (native_q8.py). Calibrated plain + centred heads, added at weight 0.4203 (T 1.0259). The worker stops by 8.5 h minus the GLM reserve.' },
  { id: 'wemm4', short: 'WeMM-4B expert', name: 'CHEN Han’s WeMM-Embedding-4B expert', col: COL.wemm4, where: 'cuda:0 ‖ cuda:1, two worker processes', mode: 'wemm4', timing: 'about 10.1 min a fold (effective) per 4k passages', writes: 'fallback',
    what: 'Folds 0, 1, 2 on cuda:0 and folds 3, 4 on cuda:1 in parallel (24/24 probe match); added at weight 0.2254 (T 1.0411). The file it rewrites is the fallback the GLM stage starts from.' },
  { id: 'glm', short: 'GLM-5.3 stage', name: 'GLM-5.3 likelihood stage', col: COL.glm, where: 'both cards (ntl-segrun, --split-mid)', mode: 'glm', timing: 'about 25 min + 5 s a passage', writes: 'final',
    what: 'Fits the hybrid head on train.csv’s PB-115 features, takes the 30% of test passages with the most GLM mass and scores them under GLM-5.3-Flash (6 layer segments), then GLM-5.3 (19), capped at 512 tokens. Adds 1.25 × RBF-SVC LLR + 0.35 × LR. Starts no new work after 8.5 h.' },
];
const BEAD_DEG = STAGES.map((_, i) => 22 + i * 36.5); // evenly spaced: order, not duration
const FLAGS = [
  { deg: 223, kind: 'first', label: 'submission.parquet · blend only', h: 5.2,
    text: 'The blend of SVM, Qwen3-14B and ModernBERT is written first, so a later failure still leaves a submission.' },
  { deg: 259.5, kind: 'rewrite', label: null, h: 3.4, text: 'Rewritten with the Q-Emb-8B expert added (only if it ran).' },
  { deg: 296, kind: 'fallback', label: 'rewritten · the fallback', h: 4.6,
    text: 'Rewritten with the WeMM-4B expert added. If the GLM stage is late or fails in the hidden-test rerun, this file is the submission.' },
  { deg: 328, kind: 'final', label: 'final submission', h: 4.6, text: 'Rewritten with the GLM-5.3 member on the passages it scored.' },
];
const MODE_BUTTONS = [
  ['q14', 'Qwen3-14B split', 2], ['mbert', 'ModernBERT', 3], ['q8', 'Q-Emb-8B split', 6], ['wemm4', 'WeMM-4B folds', 7], ['glm', 'GLM segments', 8],
];

export default {
  kicker: 'The machine',
  title: 'Two T4s, nine hours',
  build(ctx) {
    const group = new THREE.Group();
    const RM = ctx.reducedMotion;
    const CZ = -4; // card centre line
    const CARD_X = [-13, 13];
    const Y = { pcb: 0.75, sink: 1.1, fin: 1.55, work: 3.6 };
    const tmpV = new THREE.Vector3();
    const tmpM = new THREE.Matrix4();
    const tmpQ = new THREE.Quaternion();
    const tmpS = new THREE.Vector3();
    const WHITE = new THREE.Color(1, 1, 1);
    const BRIGHT = new THREE.Color(1.7, 1.7, 1.7);
    const DIM = new THREE.Color(0.45, 0.45, 0.45);

    // point on the track at a time (deg 0..360 = 0..9 h, starting front centre and running left,
    // back, right), off units outward from the centre line; tan receives the direction of travel
    function trackPos(deg, off, y = 0, out = new THREE.Vector3(), tan = null) {
      const { L, R, z0 } = TR;
      let s = ((((deg / 360) % 1) + 1) % 1) * PERIM;
      let px, pz, nx, nz, tx, tz;
      if (s < L) { px = -s; pz = z0 + R; nx = 0; nz = 1; tx = -1; tz = 0; }
      else if ((s -= L) < Math.PI * R) { const a = s / R; px = -L - R * Math.sin(a); pz = z0 + R * Math.cos(a); nx = -Math.sin(a); nz = Math.cos(a); tx = -Math.cos(a); tz = -Math.sin(a); }
      else if ((s -= Math.PI * R) < 2 * L) { px = -L + s; pz = z0 - R; nx = 0; nz = -1; tx = 1; tz = 0; }
      else if ((s -= 2 * L) < Math.PI * R) { const a = s / R; px = L + R * Math.sin(a); pz = z0 - R * Math.cos(a); nx = Math.sin(a); nz = -Math.cos(a); tx = Math.cos(a); tz = Math.sin(a); }
      else { s -= Math.PI * R; px = L - s; pz = z0 + R; nx = 0; nz = 1; tx = -1; tz = 0; }
      if (tan) tan.set(tx, 0, tz);
      return out.set(px + nx * off, y, pz + nz * off);
    }
    const tmpT = new THREE.Vector3();
    const yaw = (t) => Math.atan2(t.x, t.z); // rotation.y that turns +z along t

    // ------------------------------------------------------------------ floor, bench, host
    const floor = slab(2 * (TR.L + TR.R) + 12, 0.02, 2 * TR.R + 14, '#121a27', { radius: TR.R });
    floor.material = flat('#121a27', { opacity: 0.85 });
    floor.position.set(0, 0, TR.z0);
    group.add(floor);
    const bench = slab(50, 0.3, 25, HW.bench, { glow: 0.12, radius: 2 });
    bench.position.set(0, 0, -3);
    group.add(bench);

    const host = new THREE.Group();
    const sub = slab(4.6, 0.3, 4.6, HW.host, { glow: 0.15, radius: 0.25 });
    sub.position.y = 0.3;
    const ihs = slab(3.2, 0.35, 3.2, HW.ihs, { glow: 0.12, metalness: 0.7, roughness: 0.35, radius: 0.3 });
    ihs.position.y = 0.6;
    host.add(sub, ihs);
    host.position.set(0, 0, 8.4);
    group.add(host);
    const hostGlow = glow(INK.ink, 7, 0.0);
    hostGlow.position.set(0, 1.4, 8.4);
    group.add(hostGlow);
    const hostLab = ctx.label('host CPU', { cls: 'small' });
    hostLab.position.set(4.3, 0.5, 8.4);
    group.add(hostLab);
    ctx.pickable(host, { tip: () => tip('Host CPU', [['runs', 'setup, SVM, TF-IDF groups, blend, GLM head fit'], ['cards', 'idle during those stages']]) });

    // ------------------------------------------------------------------ the two T4 cards
    const N_FIN = 44;
    const fins = new THREE.InstancedMesh(new THREE.BoxGeometry(0.14, 1.6, 7.0).translate(0, 0.8, 0), mat(HW.fin, { glow: 0.14, metalness: 0.7, roughness: 0.35 }), 2 * N_FIN);
    const N_PIN = 22;
    const pins = new THREE.InstancedMesh(new THREE.BoxGeometry(0.32, 0.06, 0.9), mat(HW.contact, { glow: 0.2, metalness: 0.8, roughness: 0.3 }), 2 * N_PIN);
    const gauges = [];
    const cards = [];
    CARD_X.forEach((cx, k) => {
      const card = new THREE.Group();
      const outer = k === 0 ? -1 : 1; // bracket at the outer end
      for (const [dx, dz] of [[-9.5, -3.6], [9.5, -3.6], [-9.5, 3.6], [9.5, 3.6]]) {
        const post = new THREE.Mesh(UNIT_BOX, mat(HW.rail, { glow: 0.1 }));
        post.scale.set(0.5, 0.45, 0.5);
        post.position.set(cx + dx, 0.3, CZ + dz);
        card.add(post);
      }
      const pcb = slab(22, 0.35, 9, HW.pcb, { glow: 0.18, radius: 0.35 });
      pcb.position.set(cx, Y.pcb, CZ);
      const sink = slab(19.1, 0.45, 7.6, HW.sink, { glow: 0.15, metalness: 0.6, roughness: 0.4, radius: 0.2 });
      sink.position.set(cx - outer * 0.45, Y.sink, CZ);
      card.add(pcb, sink);
      for (const dz of [-3.85, 3.85]) {
        const rail = new THREE.Mesh(UNIT_BOX, mat(HW.rail, { glow: 0.14, metalness: 0.5, roughness: 0.4 }));
        rail.scale.set(19.1, 1.8, 0.22);
        rail.position.set(cx - outer * 0.45, Y.sink + 0.45, CZ + dz);
        card.add(rail);
      }
      const bracket = new THREE.Mesh(UNIT_BOX, mat(HW.bracket, { glow: 0.14, metalness: 0.6, roughness: 0.35 }));
      bracket.scale.set(0.24, 3.4, 9.6);
      bracket.position.set(cx + outer * 11.15, 0.3, CZ);
      card.add(bracket);
      for (let v = 0; v < 4; v++) { // vent slots in the bracket
        const slot = new THREE.Mesh(UNIT_BOX, flat('#0b0f16'));
        slot.scale.set(0.3, 2.2, 0.55);
        slot.position.set(cx + outer * 11.15, 0.9, CZ - 2.4 + v * 1.6);
        card.add(slot);
      }
      const x0 = cx - outer * 0.45 - 9.1;
      for (let f = 0; f < N_FIN; f++) {
        tmpM.makeTranslation(x0 + 0.25 + f * 0.425, Y.fin, CZ);
        fins.setMatrixAt(k * N_FIN + f, tmpM);
      }
      for (let p = 0; p < N_PIN; p++) {
        tmpM.makeTranslation(cx - 6 + p * 0.5, Y.pcb + 0.38, CZ - 4.05);
        pins.setMatrixAt(k * N_PIN + p, tmpM);
      }
      group.add(card);
      cards.push(card);
      ctx.pickable(card, {
        tip: () => tip(`GPU ${k} · cuda:${k}`, [['card', 'NVIDIA T4, 16 GB'], ['precision', 'fp16 (bf16 only on compute capability 8+)'], ['in V18', k === 0 ? '14B embeddings + layers 0–9, ModernBERT, Q-Emb-8B layers 0–15, WeMM folds 0–2' : '14B layers 10–23, Q-Emb-8B layers 16–35, WeMM folds 3–4'], ['GLM stage', 'half of each layer segment (--split-mid)']]),
      });

      // memory bar along the front edge: a 16 GB track
      const track = new THREE.Mesh(UNIT_BOX, mat(HW.gauge, { glow: 0.1 }));
      track.scale.set(19, 0.2, 1.2);
      track.position.set(cx, 0.3, CZ + 6.2);
      group.add(track);
      const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(19.1, 0.55, 1.3)), new THREE.LineBasicMaterial({ color: INK.muted, transparent: true, opacity: 0.55 }));
      frame.position.set(cx, 0.575, CZ + 6.2);
      group.add(frame);
      gauges.push({ track, k });
      ctx.pickable(track, { tip: () => gaugeTip(k) });

      const lab = ctx.label(`GPU ${k} · cuda:${k} · T4, 16 GB`, { cls: 'big' });
      lab.position.set(cx, 0.4, CZ + 9.0);
      group.add(lab);
    });
    fins.instanceMatrix.needsUpdate = true;
    pins.instanceMatrix.needsUpdate = true;
    group.add(fins, pins);
    ctx.pickable(fins, { tip: () => tip('Passive heat sink', [['cooling', 'server airflow, no fan on the card'], ['cards', '2 × T4 on Kaggle']]) });

    // ------------------------------------------------------------------ workloads above the cards
    const work = {}; // mode -> group
    const flows = []; // { points, mode }
    const anim = {}; // per-mode animated parts
    const addWork = (mode) => { const g = new THREE.Group(); g.visible = false; group.add(g); work[mode] = g; return g; };

    // A layer pipeline: plates standing in a row over both cards, a stream of hidden states through
    // them and a hop across the gap where the trunk changes card.
    function pipeline(mode, { n0, n1, hex, thick, embed = true, describe }) {
      const g = addWork(mode);
      const count = n0 + n1;
      const im = new THREE.InstancedMesh(UNIT_BOX, mat(hex, { glow: 0.3, roughness: 0.5 }), count);
      const xs = [];
      for (let i = 0; i < count; i++) {
        const onFirst = i < n0;
        const j = onFirst ? i : i - n0;
        const n = onFirst ? n0 : n1;
        const x = onFirst ? -22 + j * (17.5 / (n - 1)) : 4.5 + j * (17.5 / (n - 1));
        xs.push(x);
        const isEmb = embed && i === 0;
        tmpS.set(isEmb ? thick * 1.9 : thick, isEmb ? 4.2 : 5.0, isEmb ? 5.0 : 5.6);
        tmpV.set(x, Y.work, CZ);
        tmpM.compose(tmpV, tmpQ.identity(), tmpS);
        im.setMatrixAt(i, tmpM);
        im.setColorAt(i, isEmb ? new THREE.Color(1.35, 1.35, 1.35) : (i % 2 ? WHITE : new THREE.Color(0.86, 0.86, 0.86)));
      }
      im.instanceMatrix.needsUpdate = true;
      im.instanceColor.needsUpdate = true;
      g.add(im);
      const base = [];
      for (let i = 0; i < count; i++) { const c = new THREE.Color(); im.getColorAt(i, c); base.push(c); }
      let hot = -1;
      ctx.pickable(im, {
        tip: (hit) => describe(hit.instanceId),
        onHover: (hit) => {
          if (hot >= 0) im.setColorAt(hot, base[hot]);
          hot = hit ? hit.instanceId : -1;
          if (hot >= 0) im.setColorAt(hot, BRIGHT);
          im.instanceColor.needsUpdate = true;
        },
      });
      const yf = Y.work + 2.6;
      const curve = new THREE.CatmullRomCurve3([
        [-24.5, yf, CZ], [-14, yf, CZ], [-4.2, yf, CZ], [-2.2, yf + 2.2, CZ], [0, yf + 4.4, CZ], [2.2, yf + 2.2, CZ], [4.2, yf, CZ], [14, yf, CZ], [24.5, yf, CZ],
      ].map((p) => new THREE.Vector3(...p)), false, 'centripetal');
      const tubeMesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 160, 0.13, 8, false), mat(hex, { glow: 0.45, opacity: 0.35 }));
      g.add(tubeMesh);
      const pts = flow(curve, { count: 70, hex, size: 0.75, speed: 0.07, jitter: 0.12, opacity: 0.95, seed: count });
      g.add(pts);
      flows.push({ points: pts, mode });
      return { g, xs, im };
    }

    // Qwen3-14B: embeddings + layers 0-9 on cuda:0, layers 10-23 on cuda:1 (README; lora.py split_trunk)
    const HEAD_DEPTHS = [2, 4, 6, 8, 12, 16, 20, 24]; // hidden_states read by the head (meta.json cfg.layers)
    const HEAD_Y = 15.0; // the head floats over the first card, above the stage names on the far straight
    const p14 = pipeline('q14', {
      n0: 11, n1: 14, hex: COL.q14, thick: 0.85,
      describe: (i) => (i === 0
        ? tip('Embeddings', [['card', 'GPU 0 · cuda:0'], ['dtype', 'fp16']])
        : tip(`Decoder layer ${i} of 24 (index ${i - 1})`, [['card', i <= 10 ? 'GPU 0 · cuda:0' : 'GPU 1 · cuda:1'], ['LoRA', 'r 16, alpha 32 on q, k, v, o, gate, up, down'], ['read by the head', HEAD_DEPTHS.includes(i) ? `yes: mean state after layer ${i}` : 'no']])),
    });
    {
      const g = p14.g;
      const head = slab(4.2, 1.0, 2.6, COL.q14, { glow: 0.55, radius: 0.3 });
      head.position.set(-13, HEAD_Y, CZ);
      g.add(head);
      ctx.pickable(head, { tip: () => tip('Linear head', [['reads', 'mean-pooled hidden states at 8 depths'], ['depths', HEAD_DEPTHS.join(', ')], ['lives on', 'cuda:0 (later depths are copied back)'], ['adapters', '6, averaged at test time']]) });
      for (const d of HEAD_DEPTHS) {
        const x = p14.xs[d]; // plate d holds layer d-1, whose output is hidden_states[d]
        const l = line([[x, Y.work + 5.0, CZ], [x, Y.work + 6.2, CZ], [-13 + (x + 13) * 0.08, HEAD_Y, CZ]], COL.q14, { opacity: 0.45 });
        g.add(l);
      }
      const hl = ctx.label('head · 8 depths · cuda:0', { cls: 'small' });
      hl.position.set(-13, HEAD_Y + 2.0, CZ); // head and name sit above the stage names on the far straight
      g.add(hl);
      const a = ctx.label('embeddings + layers 0–9', { cls: 'box small' });
      a.position.set(-13, 10.0, CZ + 3.4);
      const b = ctx.label('layers 10–23', { cls: 'box small' });
      b.position.set(13, 10.0, CZ + 3.4);
      const hop = ctx.label('hidden states → cuda:1', { cls: 'small' });
      hop.position.set(0, 6.2, CZ + 3.2);
      g.add(a, b, hop);
      // memory bars to scale: the 16.2 GiB trunk, about half on each card (split_trunk)
      const U = 19 / 16; // gauge units per GiB of a 16 GB card
      const EMB = 1.45, LAYER = 0.615; // GiB, Qwen3-14B embeddings / decoder layer in fp16 (sum 16.2 GiB)
      const fill = new THREE.InstancedMesh(UNIT_BOX, mat(COL.q14, { glow: 0.45 }), 25);
      let off0 = 0, off1 = 0;
      for (let i = 0; i < 25; i++) {
        const w = (i === 0 ? EMB : LAYER) * U;
        const onFirst = i <= 10;
        const cx = CARD_X[onFirst ? 0 : 1];
        const x = cx - 9.5 + (onFirst ? off0 : off1) + w / 2;
        if (onFirst) off0 += w; else off1 += w;
        tmpS.set(w - 0.06, 0.3, 0.9);
        tmpV.set(x, 0.5, CZ + 6.2);
        tmpM.compose(tmpV, tmpQ.identity(), tmpS);
        fill.setMatrixAt(i, tmpM);
        fill.setColorAt(i, i === 0 ? new THREE.Color(1.35, 1.35, 1.35) : WHITE);
      }
      fill.instanceMatrix.needsUpdate = true;
      fill.instanceColor.needsUpdate = true;
      g.add(fill);
      ctx.pickable(fill, { tip: (hit) => tip(hit.instanceId === 0 ? 'Embeddings (weights)' : `Layer ${hit.instanceId} of 24 (index ${hit.instanceId - 1}, weights)`, [['card', hit.instanceId <= 10 ? 'cuda:0' : 'cuda:1'], ['whole trunk', '16.2 GiB fp16, more than one T4 holds'], ['split', 'about half of the weights on each card']]) });
    }

    // Qwen3-Embedding-8B expert: embeddings + layers 0-15 on cuda:0, 16-35 on cuda:1 (native_q8.py)
    const p8 = pipeline('q8', {
      n0: 17, n1: 20, hex: COL.q8, thick: 0.5,
      describe: (i) => (i === 0
        ? tip('Embeddings', [['card', 'cuda:0'], ['model', 'Qwen3-Embedding-8B, fp16']])
        : tip(`Layer ${i} of 36 (index ${i - 1})`, [['card', i <= 16 ? 'cuda:0' : 'cuda:1'], ['fold states', '5, CHEN Han’s, one after another'], ['heads', 'plain + centred (prompt group)']])),
    });
    {
      const a = ctx.label('embeddings + layers 0–15', { cls: 'box small' });
      a.position.set(-13, 10.0, CZ + 3.4);
      const b = ctx.label('layers 16–35', { cls: 'box small' });
      b.position.set(13, 10.0, CZ + 3.4);
      const hop = ctx.label('hidden states → cuda:1', { cls: 'small' });
      hop.position.set(0, 6.2, CZ + 3.2);
      p8.g.add(a, b, hop);
    }

    // V18's prompt groups are TF-IDF groups made on the CPU, so they have no work mode on the cards
    // (the dense Qwen3-Embedding-8B grouping first ran in V19).

    // fold cartridges (WeMM-4B: two processes in parallel; ModernBERT: one card)
    function foldBlocks(mode, hex, specs, size) {
      const g = addWork(mode);
      const blocks = [];
      for (const s of specs) {
        const shell = new THREE.Mesh(UNIT_BOX, mat(hex, { glow: 0.25, opacity: 0.22 }));
        shell.scale.set(size[0], size[1], size[2]);
        shell.position.set(s.x, Y.work, CZ);
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(size[0], size[1], size[2])), new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: 0.9 }));
        edges.position.set(s.x, Y.work + size[1] / 2, CZ);
        const core = new THREE.Mesh(UNIT_BOX, mat(hex, { glow: 0.5 }));
        core.scale.set(size[0] * 0.8, size[1] * 0.92, size[2] * 0.8);
        core.position.set(s.x, Y.work, CZ);
        g.add(shell, edges, core);
        const l = ctx.label(`fold ${s.fold}`, { cls: 'small' });
        l.position.set(s.x, Y.work + size[1] + 0.9, CZ);
        g.add(l);
        ctx.pickable(shell, { tip: () => tip(`${mode === 'wemm4' ? 'WeMM-4B' : 'ModernBERT-large'} · fold ${s.fold}`, s.rows) });
        blocks.push({ core, h: size[1] * 0.92, ...s });
      }
      anim[mode] = blocks;
      return g;
    }
    const wRows = (fold, dev) => [['card', dev], ['process', dev === 'cuda:0' ? 'worker 1 of 2' : 'worker 2 of 2'], ['speed', 'about 10.1 min a fold (effective) per 4k passages'], ['order on this card', dev === 'cuda:0' ? 'folds 0 → 1 → 2' : 'folds 3 → 4']];
    const gw = foldBlocks('wemm4', COL.wemm4, [
      { x: -19.5, fold: 0, dev: 0, slot: 0, rows: wRows(0, 'cuda:0') }, { x: -13, fold: 1, dev: 0, slot: 1, rows: wRows(1, 'cuda:0') }, { x: -6.5, fold: 2, dev: 0, slot: 2, rows: wRows(2, 'cuda:0') },
      { x: 9.5, fold: 3, dev: 1, slot: 0, rows: wRows(3, 'cuda:1') }, { x: 16.5, fold: 4, dev: 1, slot: 1, rows: wRows(4, 'cuda:1') },
    ], [4.6, 4.4, 5.4]);
    {
      // in front of the heat sinks, below the fold blocks, so no block is hidden
      const a = ctx.label('folds 0, 1, 2 · cuda:0', { cls: 'box small' });
      a.position.set(-13, 2.4, CZ + 4.2);
      const b = ctx.label('folds 3, 4 · cuda:1', { cls: 'box small' });
      b.position.set(13, 2.4, CZ + 4.2);
      const par = ctx.label('‖ in parallel', { cls: 'small' });
      par.position.set(0, 6.2, CZ);
      gw.add(a, b, par);
    }
    const mRows = (fold) => [['card', 'cuda:0 only'], ['fold', `${fold + 1} of 5, one after another`], ['all 5 folds', 'about 2.5 min inference'], ['standalone OOF BA', '0.6157']];
    const gm = foldBlocks('mbert', COL.mbert, [0, 1, 2, 3, 4].map((f) => ({ x: -21.2 + f * 4.1, fold: f, dev: 0, slot: f, rows: mRows(f) })), [3.0, 3.8, 4.8]);
    {
      const a = ctx.label('5 folds · cuda:0 · about 2.5 min', { cls: 'box small' });
      a.position.set(-13, 2.4, CZ + 4.2);
      const idle = ctx.label('idle', { cls: 'small muted' });
      idle.position.set(13, 4.6, CZ);
      gm.add(a, idle);
    }

    // GLM-5.3: ntl-segrun streams one layer segment at a time, split mid-way over both cards
    const SEG = { flash: 6, glm53: 19 }; // segment GGUFs in the notebook's GLM_SEGMENTS
    {
      const g = addWork('glm');
      const n = SEG.flash + SEG.glm53;
      const chips = new THREE.InstancedMesh(UNIT_BOX, mat(GLM_COLOR, { glow: 0.35 }), n);
      const xsChip = [];
      for (let i = 0; i < n; i++) {
        const x = i < SEG.flash ? -21 + i * 1.5 : -10.5 + (i - SEG.flash) * 1.65;
        xsChip.push(x);
        tmpS.set(1.1, i < SEG.flash ? 2.0 : 2.6, 2.2);
        tmpV.set(x, 0.3, CZ - 10.2);
        tmpM.compose(tmpV, tmpQ.identity(), tmpS);
        chips.setMatrixAt(i, tmpM);
        chips.setColorAt(i, WHITE);
      }
      chips.instanceMatrix.needsUpdate = true;
      chips.instanceColor.needsUpdate = true;
      g.add(chips);
      ctx.pickable(chips, {
        tip: (hit) => {
          const i = hit.instanceId;
          const fl = i < SEG.flash;
          return tip(fl ? `GLM-5.3-Flash · segment ${i + 1} of 6` : `GLM-5.3 · segment ${i - SEG.flash + 1} of 19`, [['format', 'IQ3_XXS layer-segment GGUF'], ['file sizes', fl ? '14.4–22.9 GB' : '12.8–16.3 GB'], ['on the cards', 'split mid-way (--split-mid)'], ['order', 'Flash first, then GLM-5.3']]);
        },
      });
      const halves = [];
      for (const cx of CARD_X) {
        const h = slab(15, 1.6, 5.6, GLM_COLOR, { glow: 0.35, radius: 0.4 });
        h.position.set(cx, Y.work, CZ);
        g.add(h);
        halves.push(h);
        ctx.pickable(h, { tip: () => tip(`Current segment · ${cx < 0 ? 'first' : 'second'} half`, [['card', cx < 0 ? 'cuda:0' : 'cuda:1'], ['runs over', 'every passage in the chunk, then saves the hidden state'], ['next', 'the following segment picks up that state']]) });
      }
      const carrier = glow(GLM_COLOR, 3.2, 0.9);
      carrier.position.set(xsChip[0], 3.2, CZ - 10.2); // over the first segment (where it rests under reduced motion)
      g.add(carrier);
      const l1 = ctx.label('GLM-5.3-Flash · 6 segments', { cls: 'small' });
      l1.position.set(-17.2, 3.6, CZ - 10.2);
      const l2 = ctx.label('GLM-5.3 · 19 segments', { cls: 'small' });
      l2.position.set(4.4, 4.1, CZ - 10.2);
      const l3 = ctx.label('one segment at a time, split over both cards', { cls: 'box small' });
      l3.position.set(0, 7.2, CZ);
      g.add(l1, l2, l3);
      anim.glm = { chips, halves, carrier, xsChip, n, cur: -1 };
    }

    // CPU stages: the cards wait
    {
      const g = addWork('cpu');
      for (const cx of CARD_X) {
        const l = ctx.label('idle', { cls: 'small muted' });
        l.position.set(cx, 4.6, CZ);
        g.add(l);
      }
    }

    // ------------------------------------------------------------------ the 9-hour track
    function arcBand(r0, r1, d0, d1, y, segs) {
      const pos = [];
      const idx = [];
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      for (let i = 0; i <= segs; i++) {
        const d = d0 + (d1 - d0) * (i / segs);
        trackPos(d, r0, y, a);
        trackPos(d, r1, y, b);
        pos.push(a.x, a.y, a.z, b.x, b.y, b.z);
        if (i < segs) { const q = i * 2; idx.push(q, q + 2, q + 1, q + 1, q + 2, q + 3); }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      return g;
    }
    const bandMat = flat('#26324a');
    bandMat.side = THREE.DoubleSide;
    const band = new THREE.Mesh(arcBand(R_TRACK - 1.1, R_TRACK + 1.1, 0, HOUR(8.5), 0.06, 240), bandMat);
    group.add(band);
    ctx.pickable(band, { tip: () => tip('The 9-hour run, 0 → 8.5 h', [['stages', '9, in notebook order'], ['spacing', 'even: stage lengths depend on the hidden test size'], ['budget', 'Kaggle stops a submission at 9 h']]) });
    const marginMat = flat('#151b26');
    marginMat.side = THREE.DoubleSide;
    const margin = new THREE.Mesh(arcBand(R_TRACK - 1.1, R_TRACK + 1.1, HOUR(8.5), 360, 0.06, 40), marginMat);
    group.add(margin);
    ctx.pickable(margin, { tip: () => tip('8.5 h → 9 h: the margin', [['GLM stage', 'starts no new work after 8.5 h'], ['what is left', 'writing the final file'], ['9 h', 'Kaggle stops the notebook']]) });
    { // hatching across the margin
      const n = 9;
      const hatch = new THREE.InstancedMesh(UNIT_BOX, flat(INK.muted, { opacity: 0.7 }), n);
      for (let i = 0; i < n; i++) {
        const d = HOUR(8.5) + (i + 0.5) * ((360 - HOUR(8.5)) / n);
        trackPos(d, R_TRACK, 0.07, tmpV, tmpT);
        tmpQ.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw(tmpT) + Math.PI / 4);
        tmpS.set(0.16, 0.04, 2.6);
        tmpM.compose(tmpV, tmpQ, tmpS);
        hatch.setMatrixAt(i, tmpM);
      }
      hatch.instanceMatrix.needsUpdate = true;
      group.add(hatch);
    }
    // direction chevrons between beads
    {
      const n = STAGES.length - 1;
      const chev = new THREE.InstancedMesh(new THREE.ConeGeometry(0.42, 1.1, 3).rotateX(Math.PI / 2), flat(INK.muted, { opacity: 0.85 }), n);
      for (let i = 0; i < n; i++) {
        const d = (BEAD_DEG[i] + BEAD_DEG[i + 1]) / 2 + (i === 5 || i === 6 || i === 7 ? -6 : 0);
        trackPos(d, R_TRACK, 0.35, tmpV, tmpT);
        tmpQ.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw(tmpT)); // points along increasing time
        tmpS.set(1, 1, 1);
        tmpM.compose(tmpV, tmpQ, tmpS);
        chev.setMatrixAt(i, tmpM);
      }
      chev.instanceMatrix.needsUpdate = true;
      group.add(chev);
    }

    // stage beads
    const beads = STAGES.map((s, i) => {
      const d = BEAD_DEG[i];
      const b = slab(3.0, 1.3, 3.0, s.col, { glow: 0.3, radius: 0.6 });
      trackPos(d, R_TRACK, 0.06, b.position, tmpT);
      b.rotation.y = yaw(tmpT);
      group.add(b);
      const lab = ctx.label(`<span class="dot" style="background:${s.col}"></span>${i + 1} · ${esc(s.short)}`, { cls: 'box small' });
      // outward of the bead, except at the two ends of the stadium, where outward is sideways on screen
      // and a label wider than the offset would cover its own bead: there it stands over the bead
      if (Math.abs(tmpT.z) > 0.9) trackPos(d, R_TRACK, 3.4, lab.position);
      else trackPos(d, R_TRACK + 5.6, 0.4, lab.position);
      group.add(lab);
      ctx.pickable(b, {
        tip: () => stageTip(i),
        onClick: () => { stopTour(); select(i, true); },
        onHover: (hit) => { b.material.emissiveIntensity = hit || i === sel ? 0.75 : 0.3; },
      });
      return b;
    });
    const selGlow = glow(INK.ink, 6.5, 0.5);
    group.add(selGlow);
    const cursor = glow(INK.ink, 3.2, 0.95);
    group.add(cursor);

    // time posts: 0 h / 9 h at the front, 8.5 h DEADLINE_S
    function post(deg, h, hex, opts) {
      const m = new THREE.Mesh(UNIT_BOX, mat(hex, opts));
      m.scale.set(0.3, h, 0.3);
      trackPos(deg, R_TRACK + 1.4, 0, m.position);
      group.add(m);
      return m;
    }
    const pStart = post(0, 4.2, INK.ink, { glow: 0.4 });
    const pStart2 = post(0, 4.2, INK.ink, { glow: 0.4 });
    trackPos(0, R_TRACK - 1.4, 0, pStart2.position);
    const pDead = post(HOUR(8.5), 6.5, INK.ink, { glow: 0.5 });
    const pDead2 = post(HOUR(8.5), 6.5, INK.ink, { glow: 0.5 });
    trackPos(HOUR(8.5), R_TRACK - 1.4, 0, pDead2.position);
    const lineStart = line([trackPos(0, R_TRACK - 1.4, 4.2), trackPos(0, R_TRACK + 1.4, 4.2)], INK.ink, { opacity: 0.9 });
    const lineDead = line([trackPos(HOUR(8.5), R_TRACK - 1.4, 6.5), trackPos(HOUR(8.5), R_TRACK + 1.4, 6.5)], INK.ink, { opacity: 0.9 });
    group.add(lineStart, lineDead);
    const startTip = () => tip('0 h start · 9 h limit', [['0 h', 'T_START, the first cell'], ['9 h', 'Kaggle stops a submission notebook'], ['internet', 'off: every input is attached']]);
    const deadTip = () => tip('8.5 h · DEADLINE_S', [['GLM stage', 'scores only what fits before it'], ['its process', 'killed at the deadline; the file without GLM stands'], ['experts', 'stop by 8.5 h minus the GLM reserve']]);
    for (const m of [pStart, pStart2]) ctx.pickable(m, { tip: startTip });
    for (const m of [pDead, pDead2]) ctx.pickable(m, { tip: deadTip });
    {
      // the two gates are only about 10 units apart on the front straight, so the 8.5 h name sits a
      // row nearer the reader, on a short leader from its gate
      const l9 = ctx.label('0 h start · 9 h limit', { cls: 'box' });
      trackPos(0, R_TRACK + 5.0, 0.4, l9.position);
      const l85 = ctx.label('8.5 h · DEADLINE_S', { cls: 'box' });
      trackPos(HOUR(8.5), R_TRACK + 10.0, 0.4, l85.position);
      group.add(l9, l85, line([trackPos(HOUR(8.5), R_TRACK + 1.6, 0.08), trackPos(HOUR(8.5), R_TRACK + 8.9, 0.08)], INK.ink, { opacity: 0.6 }));
    }
    // the GLM stage reaches at most to the deadline
    {
      const pts = [];
      for (let d = BEAD_DEG[8] + 2.5; d <= HOUR(8.5) + 0.01; d += 1) pts.push(trackPos(d, R_TRACK + 2.2, 0.3));
      const l = line(pts, GLM_COLOR, { opacity: 0.95, dashed: true });
      group.add(l);
    }

    // flags where submission.parquet is written
    const flagGeo = new THREE.ShapeGeometry(new THREE.Shape([new THREE.Vector2(0, 0), new THREE.Vector2(2.2, -0.7), new THREE.Vector2(0, -1.4)]));
    for (const f of FLAGS) {
      const fg = new THREE.Group();
      trackPos(f.deg, R_TRACK, 0, fg.position); // pennants face the camera (double-sided)
      const pole = new THREE.Mesh(UNIT_BOX, mat(INK.ink2, { glow: 0.3 }));
      pole.scale.set(0.14, f.h, 0.14);
      const pen = new THREE.Mesh(flagGeo, mat(BLEND_COLOR, { glow: f.kind === 'rewrite' ? 0.25 : 0.45, side: THREE.DoubleSide }));
      pen.position.y = f.h;
      pen.scale.setScalar(f.kind === 'rewrite' ? 0.7 : 1);
      fg.add(pole, pen);
      group.add(fg);
      ctx.pickable(fg, { tip: () => tip('submission.parquet written', [['when', f.kind === 'first' ? 'after the first blend: SVM, Qwen3-14B, ModernBERT (first write)' : f.kind === 'final' ? 'after the GLM stage' : f.kind === 'fallback' ? 'after the WeMM-4B expert' : 'after the Q-Emb-8B expert'], ['what', f.text]]) });
      if (f.label) {
        const l = ctx.label(esc(f.label), { cls: 'small' });
        // clear of the stage labels: the first flag's name sits over its pennant, the others inside the track
        if (f.kind === 'first') trackPos(f.deg, R_TRACK + 1.2, f.h + 1.3, l.position);
        else trackPos(f.deg, R_TRACK - 4.2, 0.4, l.position);
        // the fallback's name runs right from its anchor, clear of the GPU 1 name on the bench
        if (f.kind === 'fallback') l.center.set(0, 0.5);
        group.add(l);
      }
    }

    // the stage now shown, as one title over the cards
    const title = ctx.label('', { cls: 'box' });
    title.position.set(0, 24, CZ);
    group.add(title);

    // ------------------------------------------------------------------ state
    let sel = -1;
    let playing = !RM;
    let tourT = 0;
    let tourIdx = 0;
    let panelEl = null;
    const gaugeBase = new THREE.Color(HW.gauge);
    const gaugeTint = [new THREE.Color(), new THREE.Color()];

    function gaugeTip(k) {
      const m = STAGES[Math.max(sel, 0)].mode;
      const use = {
        q14: k === 0 ? 'embeddings + layers 0–9 of the 14B trunk (to scale)' : 'layers 10–23 of the 14B trunk (to scale)',
        q8: k === 0 ? 'Q-Emb-8B embeddings + layers 0–15' : 'Q-Emb-8B layers 16–35',
        wemm4: k === 0 ? 'a WeMM-4B copy for folds 0, 1, 2' : 'a WeMM-4B copy for folds 3, 4',
        mbert: k === 0 ? 'ModernBERT-large' : 'nothing (idle)',
        glm: 'half of the current GLM layer segment',
        cpu: 'nothing (idle)',
      }[m];
      return tip(`GPU ${k} memory · 16 GB`, [['holds now', use], ['drawn to scale', m === 'q14' ? 'yes: weights only, fp16' : 'only for the 14B split']]);
    }

    function stageTip(i) {
      const s = STAGES[i];
      const rows = [['runs on', s.where]];
      if (s.timing) rows.push(['known timing', s.timing]);
      if (s.writes) rows.push(['submission.parquet', s.writes === 'first' ? 'written (first time)' : s.writes === 'final' ? 'final write' : 'rewritten']);
      return `${tip(`${i + 1} · ${s.name}`, rows)}<div style="margin-top:4px">${esc(s.what)}</div>`;
    }

    function stageDetail(i) {
      const s = STAGES[i];
      return `<h3>${i + 1} · ${esc(s.name)}</h3><p>${esc(s.what)}</p>
        <p><strong>Runs on:</strong> ${esc(s.where)}${s.timing ? `<br><strong>Known timing:</strong> ${esc(s.timing)}` : ''}${s.writes ? `<br><strong>submission.parquet:</strong> ${s.writes === 'first' ? 'written for the first time' : s.writes === 'final' ? 'final write' : 'rewritten'}` : ''}</p>`;
    }

    function setMode(mode) {
      for (const [m, g] of Object.entries(work)) g.visible = m === mode;
      for (const { track, k } of gauges) {
        let hex = null;
        if (mode === 'q14') hex = COL.q14;
        else if (mode === 'q8') hex = COL.q8;
        else if (mode === 'wemm4') hex = COL.wemm4;
        else if (mode === 'glm') hex = GLM_COLOR;
        else if (mode === 'mbert' && k === 0) hex = COL.mbert;
        const c = gaugeTint[k];
        if (hex) c.set(hex); else c.copy(gaugeBase);
        track.material.color.copy(gaugeBase).lerp(c, hex ? 0.35 : 0);
        track.material.emissive.copy(c);
        track.material.emissiveIntensity = hex ? (mode === 'q14' ? 0.15 : 0.45) : 0.1;
      }
      hostGlow.material.opacity = mode === 'cpu' ? 0.35 : 0.0;
      ihs.material.emissiveIntensity = mode === 'cpu' ? 0.45 : 0.12;
    }

    function select(i, fromUser = false) {
      if (i === sel) { if (fromUser) ctx.setDetail(stageDetail(i)); return; }
      const prev = sel;
      sel = i;
      if (prev >= 0) beads[prev].material.emissiveIntensity = 0.3;
      beads[i].material.emissiveIntensity = 0.75;
      trackPos(BEAD_DEG[i], R_TRACK, 2.6, selGlow.position);
      const s = STAGES[i];
      title.userData.inner.innerHTML = `<span class="dot" style="background:${s.col}"></span>Stage ${i + 1} · ${esc(s.name)} · ${esc(s.where)}`;
      setMode(s.mode);
      if (fromUser) {
        ctx.setDetail(stageDetail(i));
        ctx.announce(`Stage ${i + 1}: ${s.name}, on ${s.where}`);
      }
      syncButtons();
    }

    function stopTour() {
      playing = false;
      syncButtons();
    }

    function syncButtons() {
      if (!panelEl) return;
      const mode = STAGES[Math.max(sel, 0)].mode;
      panelEl.querySelectorAll('[data-hw-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.hwMode === mode)));
      const pb = panelEl.querySelector('#hw-play');
      if (pb) pb.textContent = playing ? 'Pause the tour' : 'Play the tour';
    }

    // tour: dwell on each bead (GPU stages longer), then run on to 8.5 h and 9 h and start over
    const DWELL = STAGES.map((s) => (s.mode === 'cpu' ? 1.6 : 3.4));
    const MOVE = 0.8;
    const STOPS = [...BEAD_DEG, HOUR(8.5), 360];
    const STOP_DWELL = [...DWELL, 1.4, 1.4];
    function placeCursor(deg) { trackPos(deg, R_TRACK, 1.0, cursor.position); }

    select(RM ? 2 : 0);
    placeCursor(RM ? BEAD_DEG[2] : BEAD_DEG[0]);
    cursor.visible = !RM;

    // ------------------------------------------------------------------ panel
    const legendItems = [
      { label: 'SVM', color: COL.svm }, { label: 'Qwen3-14B LoRA', color: COL.q14 }, { label: 'ModernBERT', color: COL.mbert },
      { label: 'Q-Emb-8B expert', color: COL.q8 }, { label: 'WeMM-4B expert', color: COL.wemm4 }, { label: 'GLM-5.3 stage', color: GLM_COLOR },
      { label: 'blend / submission.parquet', color: BLEND_COLOR }, { label: 'CPU bookkeeping', color: INK.ink2 },
    ];
    const tableRows = STAGES.map((s, i) => [`${i + 1}. ${s.name}`, s.where, s.timing || '–', s.writes === 'first' ? 'written' : s.writes === 'final' ? 'final' : s.writes ? 'rewritten' : '–']);
    tableRows.push(['8.5 h · DEADLINE_S', 'the GLM stage starts no new work', '8.5 h after T_START', '–']);
    tableRows.push(['9 h · limit', 'Kaggle stops the notebook', '9 h', '–']);

    const panel = {
      lede: `<p>The submission is a notebook that runs offline on two NVIDIA T4 cards, 16 GB each, and must finish in 9 hours. One model is too big for one card and is split over both; another runs its folds on both cards at once; and the GLM stage runs last, behind a safety net.</p>`,
      stats: [
        { label: 'GPUs', value: '2 × T4', note: '16 GB each, fp16' },
        { label: 'time limit', value: '9 h', note: 'GLM stops new work at 8.5 h' },
        { label: '14B trunk', value: '16.2 GiB', note: 'layers 0–9 | 10–23' },
        { label: 'WeMM-4B', value: '~10.1 min', note: 'a fold per 4k passages, 2 cards' },
      ],
      body: `
        ${legend(legendItems)}
        <div class="btn-row" role="group" aria-label="Show on the cards">${MODE_BUTTONS.map(([m, l]) => `<button type="button" class="panel-btn" data-hw-mode="${m}" aria-pressed="false">${esc(l)}</button>`).join('')}</div>
        ${RM ? '' : '<div class="btn-row"><button type="button" class="panel-btn" id="hw-play">Pause the tour</button></div>'}
        <p>Click a stage on the track (or a button above) to see what the cards hold while it runs. The track shows the stages in the order the V18 notebook runs them. Their lengths depend on the size of the hidden test set, which is not known, so the stages are evenly spaced: <strong>order, not duration</strong>.</p>
        <h3>One model, two cards</h3>
        <p>Qwen3-14B's first 24 layers are 16.2 GiB in fp16, more than one T4 holds. One process splits them by weight, about half on each card: embeddings and layers 0–9 on <code>cuda:0</code>, layers 10–23 on <code>cuda:1</code>. Each layer on the second card first copies its inputs across. The head reads mean-pooled hidden states at depths 2, 4, 6, 8, 12, 16, 20 and 24 and lives on <code>cuda:0</code>. The memory bars show this split to scale (weights only). CHEN Han's Q-Emb-8B expert splits its 36 layers the same way, at layer 16.</p>
        <h3>Two cards, two processes</h3>
        <p>CHEN Han's WeMM-Embedding-4B expert runs folds 0, 1, 2 on <code>cuda:0</code> and folds 3, 4 on <code>cuda:1</code> in parallel: about 10.1 min a fold per 4,000 passages (effective), with all 24 of his probe passages matched. ModernBERT's five folds need only one card and about 2.5 min.</p>
        <h3>The safety net</h3>
        <p>The first blend (SVM, Qwen3-14B and ModernBERT, before the experts) writes <code>submission.parquet</code> before any expert runs, and each expert rewrites it. Each expert's worker stops by 8.5 h minus a reserve for the GLM stage (planned at 900 s a fold per 4,000 passages for the experts; 1,330 s + 4.75 s a passage for GLM, ×1.25 at the 512-token cap, ×1.25 safety). The GLM stage scores as many of its top-30% passages as fit before 8.5 h (<code>DEADLINE_S</code>; about 25 min plus 5 s a passage), so a late or failed GLM stage still leaves a submission.</p>
        <h3>Drift</h3>
        <p>GLM-5.3's sparse attention depends on which passages share a batch, so its features at test time drift slightly from the stored train features (per-token log-probs about 0.2 nats apart); Flash does not drift. Simulated on the out-of-fold blend, the drift costs at most about 0.002.</p>
        <h3>Training</h3>
        <p>Training runs on Kaggle's two T4s too. There the 14B needs about 30 h, more than one 12-hour session, so its notebook saves progress, stops cleanly and resumes in the next version (the 14B's own run began on a Colab A100 and finished on Kaggle).</p>
        <p class="src">Sources: README.md (approach, GLM notes, results), AGENTS.md (Kaggle runtime), the V18 notebook <code>kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb</code> (stage order, DEADLINE_S, GLM_* and fold_s constants, GLM_SEGMENTS), name_that_llm/lora.py (split_trunk), native_q8.py, native_wemm4.py, data/interim/lora14b_full/meta.json (head depths), reports/phase2_modernbert_eval.json. The memory blocks use Qwen3-14B's layer shapes, which sum to the README's 16.2 GiB.</p>`,
      table: table('The V18 notebook, stage by stage', ['Stage', 'Runs on', 'Known timing', 'submission.parquet'], tableRows),
    };

    return {
      group,
      // far enough back that the stage names at both ends of the track stay clear of the panel at 1280 x 720
      view: { position: [2, 62, 77], target: [2, 1, -7] },
      panel,
      mount(el) {
        panelEl = el;
        el.querySelectorAll('[data-hw-mode]').forEach((b) => {
          b.addEventListener('click', () => {
            const m = MODE_BUTTONS.find((x) => x[0] === b.dataset.hwMode);
            stopTour();
            select(m[2], true);
          });
        });
        const pb = el.querySelector('#hw-play');
        if (pb) pb.addEventListener('click', () => { playing = !playing; cursor.visible = true; syncButtons(); });
        syncButtons();
      },
      enter() {
        // reset to stage 1 while the camera flies in; the tour itself starts in arrive()
        if (!RM) { playing = false; tourT = 0; tourIdx = 0; select(0); placeCursor(BEAD_DEG[0]); cursor.visible = true; }
        syncButtons();
      },
      arrive() {
        if (!RM) { playing = true; tourT = 0; tourIdx = 0; }
        syncButtons();
      },
      exit() { ctx.setDetail(null); },
      update(t, dt, active) {
        if (!active) return;
        // tour along the track
        if (playing && !RM) {
          tourT += dt;
          const stay = STOP_DWELL[tourIdx];
          if (tourT < stay) {
            placeCursor(STOPS[tourIdx]);
          } else if (tourT < stay + MOVE) {
            const u = (tourT - stay) / MOVE;
            const next = tourIdx + 1 < STOPS.length ? STOPS[tourIdx + 1] : STOPS[0] + 360;
            const e = u * u * (3 - 2 * u);
            placeCursor((STOPS[tourIdx] + (next - STOPS[tourIdx]) * e) % 360);
          } else {
            tourT = 0;
            tourIdx = (tourIdx + 1) % STOPS.length;
            if (tourIdx < STAGES.length) select(tourIdx);
          }
        }
        if (RM) return;
        // flows through the visible pipeline
        for (const f of flows) if (work[f.mode].visible) f.points.userData.update(t);
        // fold progress: WeMM-4B's two cards run at once; ModernBERT runs its folds in turn
        if (work.wemm4.visible) {
          const tau = (t % 7.5) / 7.5;
          for (const b of anim.wemm4) {
            const p = Math.max(0.03, clamp01(tau * 3 - b.slot));
            b.core.scale.y = b.h * p;
          }
        }
        if (work.mbert.visible) {
          const tau = (t % 5) / 5;
          for (const b of anim.mbert) b.core.scale.y = b.h * Math.max(0.03, clamp01(tau * 5 - b.slot));
        }
        if (work.glm.visible) {
          const G = anim.glm;
          const k = Math.floor(t / 0.55) % G.n;
          if (k !== G.cur) {
            G.cur = k;
            for (let i = 0; i < G.n; i++) G.chips.setColorAt(i, i < k ? DIM : i === k ? BRIGHT : WHITE);
            G.chips.instanceColor.needsUpdate = true;
          }
          const u = (t % 0.55) / 0.55;
          G.carrier.position.set(G.xsChip[k] * (1 - u), 3.2 + 2.6 * Math.sin(Math.PI * u), CZ - 10.2 * (1 - u));
          const pulse = 0.3 + 0.25 * (0.5 + 0.5 * Math.sin(t * 6));
          for (const h of G.halves) h.material.emissiveIntensity = pulse;
        }
        selGlow.material.opacity = 0.35 + 0.15 * Math.sin(t * 2.4);
      },
    };
  },
};
