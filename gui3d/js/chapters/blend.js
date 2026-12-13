// Chapter 4: the blend. Five members' calibrated log-probabilities run as glowing streams into one
// log-linear mixing core; each stream's radius is proportional to that member's V18 weight. One
// ink-white stream leaves toward the GLM gate. Beside it, a score tower shows what blending and
// prompt groups add, and a floor of passage clusters illustrates the capped_agglo prompt groups that
// feed the two experts' centred heads.
// Numbers: data.js (v18, members, agreement, base_blend, v18_scores) and AGENTS.md (the public cost of
// the two group tricks left off). The clusters are an illustration, not data.
import * as THREE from 'three';
import {
  BLEND_COLOR, GLM_COLOR, INK, MEMBERS, MEMBER_BY_KEY, clamp01, damp, ease, esc, flat, flow, fmt,
  glow, legend, lerp, mat, mulberry32, pct, table, tip, tube,
} from '../kit.js';

const CORE = new THREE.Vector3(0, 12, 0);
const W_RADIUS = 1.7; // stream radius per unit of V18 weight
const BA0 = 0.6; // the tower's axis starts at this balanced accuracy
const BA_SCALE = 150; // world units per unit of balanced accuracy on the tower
const TOWER_Y0 = 2; // height of BA0 on the tower
const TX = 25; // tower position
const TZ = -3;
// Illustration of what capped_agglo returns: groups of at most 18 passages, and a few singletons.
const GROUP_SIZES = [18, 18, 15, 11, 6, 3, 1, 1];
const GROUP_AT = [[-24, 15], [-15, 16], [-6, 15.5], [-21, 23.5], [-11.5, 24], [-2.5, 22.5], [2.5, 16.5], [5, 25.5]];

const ROLE = {
  svm: 'TF-IDF character 1–5-grams and word 1–2-grams plus 29 punctuation and style features (17 rates per 100 words, 8 presence flags, length and lexical diversity), read by a LinearSVC. Its decision scores are multiplied by a fitted scale before the log-softmax.',
  q14: 'Qwen3-14B-Base cut to its first 24 decoder layers, LoRA on every linear layer. Six adapters (one on all of train.csv, one per fold) are averaged at test time.',
  mbert: 'ModernBERT-large, a bidirectional encoder trained in 5 folds. The mean of the folds’ calibrated log-probabilities enters the blend. It replaced Mistral-7B in V18.',
  q8: 'CHEN Han’s 5-fold multi-depth Qwen3-Embedding-8B expert. Its calibration mixes a plain head with a centred head that reads each passage relative to the mean of its prompt group (centred share at most 0.5).',
  wemm4: 'CHEN Han’s 5-fold WeMM-Embedding-4B expert (a Qwen3.5 linear-attention hybrid), calibrated the same way: a plain head mixed with a centred head.',
};

const dotHtml = (hex) => `<span class="dot" style="background:${hex}"></span>`;
const swatch = (hex) => `<span style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:${hex}"></span>`;

export default {
  kicker: 'The blend',
  title: 'Five streams, one log-linear mix',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const V = data.v18;
    const M = data.members;
    const keys = MEMBERS.map((m) => m.key);
    const A = data.agreement.matrix;
    const agreeKeys = data.agreement.keys;
    const plain = data.base_blend.plain.ba;
    const grouped = data.base_blend.groups.ba;
    const fullOof = data.v18_scores.full_oof;
    const best = MEMBERS.reduce((a, m) => (M[m.key].ba > M[a.key].ba ? m : a), MEMBERS[0]);
    const towerY = (ba) => TOWER_Y0 + (ba - BA0) * BA_SCALE;
    const state = { groups: true, focus: null };

    const tempText = (key) => (key === 'svm' ? `scale ×${fmt(V.svm.scale, 2)}` : `T ${fmt(V[key].temp, 3)}`);
    const TERM = {
      svm: `${V.svm.weight} · ls(${V.svm.scale} · s)`,
      q14: `${V.q14.weight} · ls(mean_a ls(z_a / ${V.q14.temp}))`,
      mbert: `${V.mbert.weight} · mean_f ls(z_f / ${V.mbert.temp})`,
      q8: `logp ← ls(logp + ${V.q8.weight} · ls(mean_f lp_f / ${V.q8.temp}))`,
      wemm4: `logp ← ls(logp + ${V.wemm4.weight} · ls(mean_f lp_f / ${V.wemm4.temp}))`,
    };

    // ---------------------------------------------------------------------------------------
    // Member emitters and their streams (radius proportional to weight)
    // ---------------------------------------------------------------------------------------
    const streams = MEMBERS.map((m, k) => {
      const d = k - 2;
      const w = V[m.key].weight;
      const at = new THREE.Vector3(-30 - 0.6 * d * d, 22.5 - 5 * k, d * 3);
      const r = W_RADIUS * w;
      const { mesh: tubeMesh, curve } = tube([
        at,
        at.clone().add(new THREE.Vector3(7, 0, 0)),
        new THREE.Vector3(-12, lerp(at.y, CORE.y, 0.8), at.z * 0.35),
        new THREE.Vector3(CORE.x - 1.4, CORE.y, 0),
      ], r, m.color, { opacity: 0.34, glow: 0.45, segments: 90 });
      group.add(tubeMesh);
      const particles = flow(curve, {
        count: Math.round(30 + 120 * w), hex: m.color, size: 0.5 + 1.3 * w, speed: 0.1, jitter: r * 0.5, seed: 17 + k,
      });
      group.add(particles);
      const orb = new THREE.Mesh(new THREE.IcosahedronGeometry(0.85 + 1.3 * w, 1), mat(m.color, { glow: 0.45, roughness: 0.35 }));
      orb.position.copy(at);
      group.add(orb);
      const halo = glow(m.color, 3.5 + 7 * w, 0.32);
      halo.position.copy(at);
      group.add(halo);
      const lab = ctx.label(`${dotHtml(m.color)}${esc(m.short)} · w ${fmt(w, 3)} · ${tempText(m.key)}`, { cls: 'small num' });
      lab.center.set(0.12, 1);
      lab.position.set(at.x, at.y + 1.25 + 1.3 * w, at.z);
      group.add(lab);
      const s = { m, k, w, at, r, tubeMesh, particles, orb, halo, hover: false };
      const memberTip = () => tip(m.name, [
        ['V18 weight', String(w)],
        [m.key === 'svm' ? 'score scale' : 'temperature', String(m.key === 'svm' ? V.svm.scale : V[m.key].temp)],
        ['standalone OOF BA', fmt(M[m.key].ba, 4)],
        ['stream radius', '∝ weight'],
        ['click', state.focus === m.key ? 'clear' : 'details'],
      ]);
      const onHover = (hit) => { s.hover = !!hit; paintStream(s); };
      const onClick = () => focusMember(state.focus === m.key ? null : m.key);
      ctx.pickable(orb, { tip: memberTip, onHover, onClick });
      ctx.pickable(tubeMesh, { tip: memberTip, onHover, onClick });
      return s;
    });

    // the two experts carry a centred head: a small chip beside the emitter that the groups feed
    const chips = {};
    for (const key of ['q8', 'wemm4']) {
      const s = streams[keys.indexOf(key)];
      const chip = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.9, 0.9), mat(s.m.color, { glow: 0.5 }));
      chip.position.copy(s.at).add(new THREE.Vector3(1.8, -1.6, 2.4));
      chip.rotation.set(0.5, 0.6, 0);
      group.add(chip);
      chips[key] = chip;
      ctx.pickable(chip, {
        tip: () => tip(`${s.m.short} · centred head`, [
          ['reads a passage', 'relative to its group mean'],
          ['share of the mix', 'at most 0.5'],
          ['used for groups of', '2–18 passages'],
          ['prompt groups now', state.groups ? 'on' : 'off'],
        ]),
      });
    }

    function paintStream(s) {
      const focused = state.focus === s.m.key;
      const dim = state.focus && !focused;
      s.tubeMesh.material.opacity = dim ? 0.1 : focused ? 0.6 : 0.34;
      s.tubeMesh.material.emissiveIntensity = s.hover || focused ? 0.9 : 0.45;
      s.orb.material.emissiveIntensity = s.hover || focused ? 0.85 : 0.45;
      s.particles.material.opacity = dim ? 0.18 : 0.9;
      s.halo.material.opacity = dim ? 0.1 : 0.32;
    }

    // ---------------------------------------------------------------------------------------
    // The mixing core and the outgoing stream
    // ---------------------------------------------------------------------------------------
    const core = new THREE.Mesh(new THREE.SphereGeometry(2.2, 40, 24), mat(BLEND_COLOR, { glow: 0.55, roughness: 0.3 }));
    core.position.copy(CORE);
    group.add(core);
    const shell = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(3.6, 1)),
      new THREE.LineBasicMaterial({ color: INK.ink2, transparent: true, opacity: 0.35 }),
    );
    shell.position.copy(CORE);
    group.add(shell);
    const coreHalo = glow(BLEND_COLOR, 13, 0.26);
    coreHalo.position.copy(CORE);
    group.add(coreHalo);
    const coreLab = ctx.label('log-linear blend', { cls: 'box' });
    coreLab.center.set(0.5, 1);
    coreLab.position.set(CORE.x, CORE.y + 4.4, 0);
    group.add(coreLab);
    ctx.pickable(core, {
      tip: () => tip('Log-linear blend', [
        ['inputs', '5 members × 18 log-probs'],
        ['weights', `Tier 1 (V16) NLL fit; ModernBERT ${V.mbert.weight}`],
        ['Sinkhorn balancing', 'off (strength 0.0)'],
        ['base blend OOF BA', `${fmt(plain, 4)} plain`],
        ['click', 'the formula'],
      ]),
      onHover: (hit) => { core.material.emissiveIntensity = hit ? 0.8 : 0.55; },
      onClick: () => focusMember(null, true),
    });

    const out = tube([
      [CORE.x + 1.6, CORE.y, 0], [9, 9.6, 2], [17, 4.6, 6], [28, 2.6, 8], [40, 2.6, 8],
    ], 0.5, BLEND_COLOR, { opacity: 0.3, glow: 0.5, segments: 90 });
    group.add(out.mesh);
    const outFlow = flow(out.curve, { count: 70, hex: BLEND_COLOR, size: 0.75, speed: 0.09, jitter: 0.25, seed: 41 });
    group.add(outFlow);
    const outLab = ctx.label('to the GLM gate →', { cls: 'small' });
    outLab.center.set(1, 1);
    outLab.position.set(40, 3.8, 8);
    group.add(outLab);
    ctx.pickable(out.mesh, {
      tip: () => tip('The blend’s output', [
        ['per passage', '18 log-probabilities'],
        ['OOF BA, plain', fmt(plain, 4)],
        ['with prompt groups', fmt(grouped, 4)],
        ['next', 'the GLM gate'],
      ]),
    });

    // ---------------------------------------------------------------------------------------
    // Score tower: axis from 0.60; rings mark each score, the column rises to the current one
    // ---------------------------------------------------------------------------------------
    const tower = new THREE.Group();
    tower.position.set(TX, 0, TZ);
    group.add(tower);
    const plate = new THREE.Mesh(new THREE.CircleGeometry(5.6, 64), flat('#121a27', { opacity: 0.9 }));
    plate.rotation.x = -Math.PI / 2;
    plate.position.y = 0.02;
    tower.add(plate);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 25, 8), flat(INK.muted));
    pole.position.y = 0.5 + 12.5;
    tower.add(pole);
    for (const v of [0.6, 0.65, 0.7, 0.75]) {
      const y = towerY(v);
      const tick = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.06, 0.06), flat(INK.muted));
      tick.position.set(-1.75, y, 0);
      tower.add(tick);
      const l = ctx.label(v.toFixed(2), { cls: 'small muted num' });
      l.center.set(1, 0.5);
      l.position.set(-2.4, y, 0);
      tower.add(l);
    }
    const towerTitle = ctx.label('Balanced accuracy, out of fold<br><span class="muted">axis from 0.60</span>', { cls: 'box' });
    towerTitle.center.set(0.5, 1);
    towerTitle.position.set(0, 29, 0);
    tower.add(towerTitle);

    const column = new THREE.Mesh(
      new THREE.CylinderGeometry(1.15, 1.15, 1, 40).translate(0, 0.5, 0),
      mat(BLEND_COLOR, { glow: 0.3, opacity: 0.4 }),
    );
    column.position.y = TOWER_Y0;
    tower.add(column);
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(1.32, 1.32, 0.18, 40), mat(BLEND_COLOR, { glow: 0.85 }));
    tower.add(cap);
    const columnTip = () => tip('Current base blend', [
      ['prompt groups', state.groups ? 'on (TF-IDF, recomputed)' : 'off'],
      ['OOF balanced accuracy', fmt(state.groups ? grouped : plain, 4)],
      ['axis', 'starts at 0.60'],
      ['SVM alone', `${fmt(M.svm.ba, 4)} (below the axis)`],
    ]);
    ctx.pickable(column, { tip: columnTip });

    const RINGS = [
      {
        id: 'best', ba: M[best.key].ba, r: 1.9, hex: best.color, op: 1,
        html: `${dotHtml(best.color)}best single member · ${esc(best.short)} <strong>${fmt(M[best.key].ba, 3)}</strong>`,
        tip: () => tip('Best single member', [[best.name, fmt(M[best.key].ba, 4)], ['measured', 'OOF, recomputed']]),
      },
      {
        id: 'plain', ba: plain, r: 2.3, hex: BLEND_COLOR, op: 1,
        html: `${dotHtml(BLEND_COLOR)}base blend · 5 members <strong>${fmt(plain, 3)}</strong>`,
        tip: () => tip('Base blend, plain', [['OOF balanced accuracy', fmt(plain, 4)], ['over the best member', `+${fmt(plain - M[best.key].ba, 4)}`], ['measured', 'recomputed by build_data.py']]),
      },
      {
        id: 'groups', ba: grouped, r: 2.7, hex: BLEND_COLOR, op: 0.99,
        html: `${dotHtml(BLEND_COLOR)}+ prompt groups <strong>${fmt(grouped, 3)}</strong>`,
        tip: () => tip('Base blend with prompt groups', [['OOF balanced accuracy', fmt(grouped, 4)], ['over plain', `+${fmt(grouped - plain, 4)}`], ['groups', 'TF-IDF, into the centred heads'], ['measured', 'recomputed by build_data.py']]),
      },
      {
        id: 'glm', ba: fullOof, r: 3.1, hex: GLM_COLOR, op: 0.6,
        html: `${dotHtml(GLM_COLOR)}after the GLM gate (next) <strong>${fmt(fullOof, 3)}</strong>`,
        tip: () => tip('V18 after the GLM gate', [['full OOF balanced accuracy', fmt(fullOof, 4)], ['includes', 'TF-IDF groups + GLM stage'], ['source', 'phase-2 report']]),
      },
    ];
    const ringsById = {};
    const hitMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });
    for (const R of RINGS) {
      const y = towerY(R.ba);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(R.r, 0.1, 8, 80), mat(R.hex, { glow: 0.5, opacity: R.op }));
      ring.rotation.x = Math.PI / 2;
      ring.position.y = y;
      tower.add(ring);
      const hit = new THREE.Mesh(new THREE.CylinderGeometry(R.r + 0.3, R.r + 0.3, 0.8, 32, 1, true), hitMat);
      hit.position.y = y;
      tower.add(hit);
      const l = ctx.label(R.html, { cls: 'small num' });
      l.center.set(0, 0.5);
      l.position.set(R.r + 0.9, y, 0);
      tower.add(l);
      ctx.pickable(hit, { tip: R.tip, onHover: (h) => { ring.material.emissiveIntensity = h ? 0.95 : 0.5; } });
      ringsById[R.id] = { ring, label: l };
    }
    // the other members' standalone scores: small beads on the column's front
    for (const m of MEMBERS) {
      if (m.key === best.key || M[m.key].ba < BA0) continue;
      const bead = new THREE.Mesh(new THREE.SphereGeometry(0.3, 16, 10), mat(m.color, { glow: 0.5 }));
      bead.position.set(0, towerY(M[m.key].ba), 1.3);
      tower.add(bead);
      ctx.pickable(bead, { tip: () => tip(`${m.name} alone`, [['OOF balanced accuracy', fmt(M[m.key].ba, 4)], ['V18 weight', String(V[m.key].weight)]]) });
    }

    // ---------------------------------------------------------------------------------------
    // Prompt groups (illustration): passages gather into capped clusters that feed the centred heads
    // ---------------------------------------------------------------------------------------
    const nDots = GROUP_SIZES.reduce((a, b) => a + b, 0);
    const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.3, 12, 8), mat(INK.ink2, { glow: 0.35 }), nDots);
    const home = new Float32Array(nDots * 3);
    const away = new Float32Array(nDots * 3);
    const owner = new Uint8Array(nDots);
    const rand = mulberry32(29);
    let n = 0;
    GROUP_SIZES.forEach((size, g) => {
      const [cx, cz] = GROUP_AT[g];
      for (let i = 0; i < size; i++, n++) {
        const rr = size === 1 ? 0 : 0.62 * Math.sqrt(i + 0.5);
        const a = i * 2.39996;
        home.set([cx + rr * Math.cos(a), 0.35, cz + rr * Math.sin(a)], n * 3);
        away.set([-28 + rand() * 35, 0.35, 11.5 + rand() * 17], n * 3);
        owner[n] = g;
      }
    });
    group.add(dots);
    const dummy = new THREE.Object3D();
    let lastDotMix = -1;
    function placeDots(e) {
      for (let i = 0; i < nDots; i++) {
        dummy.position.set(lerp(away[i * 3], home[i * 3], e), 0.35, lerp(away[i * 3 + 2], home[i * 3 + 2], e));
        dummy.updateMatrix();
        dots.setMatrixAt(i, dummy.matrix);
      }
      dots.instanceMatrix.needsUpdate = true;
      dots.computeBoundingSphere(); // reuses the existing sphere: no allocation while animating
      lastDotMix = e;
    }
    ctx.pickable(dots, {
      tip: (hit) => {
        const size = GROUP_SIZES[owner[hit.instanceId]];
        if (!state.groups) return tip('A passage (illustration)', [['prompt groups', 'off'], ['experts read it', 'on its own (plain head)']]);
        return tip('A passage (illustration)', [
          ['its prompt group', size === 1 ? 'alone' : `${size} passages`],
          ['centred heads', size === 1 ? 'not used' : 'read it against the group mean'],
        ]);
      },
    });

    const ringMat = flat(INK.ink2, { opacity: 0.4 });
    const feedMat = new THREE.LineBasicMaterial({ color: INK.ink2, transparent: true, opacity: 0.3, depthWrite: false });
    const groupHits = [];
    GROUP_SIZES.forEach((size, g) => {
      if (size < 2) return;
      const [cx, cz] = GROUP_AT[g];
      const rad = 0.62 * Math.sqrt(size) + 0.45;
      const ring = new THREE.Mesh(new THREE.RingGeometry(rad - 0.09, rad + 0.09, 56), ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(cx, 0.05, cz);
      group.add(ring);
      const hit = new THREE.Mesh(new THREE.CircleGeometry(rad, 32), hitMat);
      hit.rotation.x = -Math.PI / 2;
      hit.position.set(cx, 0.06, cz);
      group.add(hit);
      groupHits.push(hit);
      ctx.pickable(hit, {
        tip: () => tip(`Prompt group of ${size} (illustration)`, [
          ['found by', 'capped_agglo on TF-IDF cosine'],
          ['cap', '18 passages (one prompt × 18 models)'],
          ['merged while', 'similarity ≥ 0.15'],
          ['feeds', 'the experts’ centred heads'],
        ]),
      });
      for (const key of ['q8', 'wemm4']) {
        const a = new THREE.Vector3(cx, 0.4, cz);
        const b = chips[key].position;
        const mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0, 5, 0));
        const pts = new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(24);
        group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), feedMat));
      }
    });
    const groupLab = ctx.label('prompt groups · capped_agglo, at most 18 a group (illustration)', { cls: 'small muted' });
    groupLab.center.set(0.5, 0);
    groupLab.position.set(-9, 0.6, 30.5);
    group.add(groupLab);

    // ---------------------------------------------------------------------------------------
    // Interaction
    // ---------------------------------------------------------------------------------------
    function memberDetail(m) {
      const i = agreeKeys.indexOf(m.key);
      const agree = agreeKeys
        .map((o, j) => (j === i ? null : `${esc(MEMBER_BY_KEY[o].short)} ${pct(A[i][j])}`))
        .filter(Boolean)
        .join(', ');
      const f = M[m.key].fold_ba;
      return `<h3>${swatch(m.color)}${esc(m.name)}</h3>
        <p>${ROLE[m.key]}</p>
        <p>In the blend: <code>${esc(TERM[m.key])}</code></p>
        <p>On its own: out-of-fold balanced accuracy <strong>${fmt(M[m.key].ba, 4)}</strong> (folds ${fmt(Math.min(...f), 3)}–${fmt(Math.max(...f), 3)}).</p>
        <p>Same top pick as ${agree} of the passages.</p>
        <p class="src">Click the stream again to clear. Source: data.js (v18, members, agreement).</p>`;
    }
    function formulaDetail() {
      return `<h3>${swatch(BLEND_COLOR)}What the core computes</h3>
        <p>Every member is first turned into calibrated log-probabilities (its own temperature), then the log-probabilities are added with fixed weights and renormalised with a log-softmax. Adding log-probabilities multiplies the members’ beliefs: a label survives only if no heavily weighted member rules it out.</p>
        <p>The two experts are added last, each followed by a log-softmax, exactly as in the notebook. The result goes to the GLM gate with no Sinkhorn balancing (strength 0.0).</p>
        <p class="src">Source: notebooks/kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb.</p>`;
    }
    function focusMember(key, showFormula = false) {
      state.focus = key;
      for (const s of streams) paintStream(s);
      if (key) {
        ctx.setDetail(memberDetail(MEMBER_BY_KEY[key]));
        ctx.announce(`${MEMBER_BY_KEY[key].name}: weight ${V[key].weight}`);
      } else {
        ctx.setDetail(showFormula ? formulaDetail() : null);
      }
    }

    function setGroups(on, panelEl) {
      state.groups = on;
      const btn = panelEl?.querySelector('[data-act="blend-groups"]');
      if (btn) btn.setAttribute('aria-pressed', String(on));
      ctx.announce(on
        ? `Prompt groups on: base blend ${fmt(grouped, 3)}`
        : `Prompt groups off: base blend ${fmt(plain, 3)}`);
    }

    // ---------------------------------------------------------------------------------------
    // Panel
    // ---------------------------------------------------------------------------------------
    const formula = [
      `logp = ${TERM.svm}`,
      `     + ${TERM.q14}`,
      `     + ${TERM.mbert}`,
      'logp = ls(logp)',
      TERM.q8,
      TERM.wemm4,
    ].join('\n');
    const sumW = MEMBERS.reduce((a, m) => a + V[m.key].weight, 0);
    const svmAgree = agreeKeys.filter((k) => k !== 'svm').map((k) => A[0][agreeKeys.indexOf(k)]);
    const neural = [];
    for (let i = 1; i < agreeKeys.length; i++) for (let j = i + 1; j < agreeKeys.length; j++) neural.push(A[i][j]);

    const tableHtml = table('V18 blend members (stream radius ∝ weight)', ['Member', 'Weight', 'Temperature', 'Standalone OOF BA'],
      MEMBERS.map((m) => [m.name, String(V[m.key].weight), m.key === 'svm' ? `scale ×${V.svm.scale}` : String(V[m.key].temp), fmt(M[m.key].ba, 4)]))
      + table('Score tower (balanced accuracy, out of fold)', ['Stage', 'OOF BA', 'Source'], [
        [`Best single member (${best.short})`, fmt(M[best.key].ba, 4), 'recomputed'],
        ['Base blend, plain', fmt(plain, 4), 'recomputed'],
        ['Base blend + TF-IDF prompt groups', fmt(grouped, 4), 'recomputed'],
        ['V18 after the GLM gate (full)', fmt(fullOof, 4), 'phase-2 report'],
      ]);

    const panel = () => ({
      lede: `<p>Each member turns a passage into 18 calibrated log-probabilities. The blend adds them with fixed weights; here each stream’s thickness is its V18 weight. One stream leaves the core for the GLM gate.</p>`,
      stats: [
        { label: 'best single member', value: fmt(M[best.key].ba, 3), note: `${best.short}, OOF BA` },
        { label: 'base blend', value: fmt(plain, 3), note: '5 members, recomputed' },
        { label: '+ prompt groups', value: fmt(grouped, 3), note: 'TF-IDF groups, recomputed' },
        { label: 'Sinkhorn balancing', value: 'off', note: 'strength 0.0 in V18' },
      ],
      body: `
        ${legend([...MEMBERS.map((m) => ({ label: m.short, color: m.color })), { label: 'the blend', color: BLEND_COLOR }, { label: 'GLM gate (next)', color: GLM_COLOR }, { label: 'passages (illustration)', color: INK.ink2 }])}
        <div class="btn-row"><button type="button" class="panel-btn" data-act="blend-groups" aria-pressed="${state.groups}">Prompt groups</button></div>
        <p>The tower rises from <strong>${fmt(M[best.key].ba, 3)}</strong> (${esc(best.short)} alone) to <strong>${fmt(plain, 3)}</strong> for the blend, and to <strong>${fmt(grouped, 3)}</strong> when the experts’ centred heads read prompt groups. Click a stream or the core for details.</p>
        <h3>The formula</h3>
        <p><code style="display:block;white-space:pre-wrap;line-height:1.55;padding:6px 8px">${esc(formula)}</code></p>
        <p><code>ls</code> is log-softmax and <code>mean_f</code> averages a member’s 5 folds; <code>mean_a</code> averages the 14B’s 6 adapters (each adapter’s logits <code>z_a</code> are calibrated first); <code>s</code> are the SVM’s decision scores.</p>
        <h3>Why these weights</h3>
        <p>Four of them are Tier 1’s NLL-optimal log-linear weights (<code>modeling/calibrated_blend.py</code>): each member gets a temperature, then non-negative weights are chosen to minimise the negative log-likelihood of the members’ out-of-fold log-probabilities. Nested CV keeps the recipe honest: fitted on four folds, scored on the fifth, whose prompts it never saw. The weights are not forced to add to one (here they add to ${fmt(sumW, 4)}).</p>
        <p>The SVM, Qwen3-14B and the two experts keep those Tier 1 weights. ModernBERT’s ${V.mbert.weight} took the slot of Mistral-7B (0.1022 in Tier 1) in the phase-2 evaluation, which kept it because it beat V16, the Tier 1 submission (public 0.704), on all four drifted test-like structures.</p>
        <p>Q-Emb-8B, the best single member, gets the most weight. The SVM is the weakest alone (${fmt(M.svm.ba, 3)}) and also the most different: it shares the top pick with a neural member on ${pct(Math.min(...svmAgree))}–${pct(Math.max(...svmAgree))} of passages, the neural members with each other on ${pct(Math.min(...neural))}–${pct(Math.max(...neural))}.</p>
        <p>Left out: the Qwen3-4B and 8B LoRAs (dropping them improves the out-of-fold score and frees GPU time) and, in V18, Mistral-7B, replaced by ModernBERT-large (${fmt(data.v18_scores.modernbert.oof_balanced_accuracy, 4)} alone, about 40 min faster).</p>
        <h3>Prompt groups</h3>
        <p>Every model answered every prompt, so passages written for one prompt form a group of up to 18. The test has no prompt ids, so V18 turns test passages into TF-IDF vectors (sublinear tf, English stop words) and runs <code>capped_agglo</code> on their cosine similarities: merge the most similar pair of groups while the merged group has at most 18 passages and similarity stays ≥ 0.15. The groups feed only the two experts’ centred heads; a passage alone in its group gets the plain head only. The tower’s ${fmt(grouped, 3)} uses these same TF-IDF groups, so it is V18’s own grouping; on train.csv they score as well as the true prompt ids (reports/phase1_pb115_sinkhorn.json). Dense Qwen3-Embedding-8B groups (similarity ≥ 0.70) first ran in V19.</p>
        <h3>Two group tricks left off</h3>
        <ul>
          <li><strong>Centring the whole blend</strong> within each group: gained out of fold, lost <strong>0.006</strong> on the public board.</li>
          <li><strong>One model per passage</strong> in each group (assignment): gained out of fold, lost <strong>0.021</strong> on the public board.</li>
        </ul>
        <p>The hidden test is built differently from train.csv, so both stay off in V18 (<code>GROUP_CENTRE 0.0</code>, <code>GROUP_ASSIGN False</code>).</p>
        <p class="src">Sources: weights and temperatures from the V18 notebook (data.v18); Tier 1 weights from README.md; group settings from name_that_llm/native_member.py (<code>prompt_groups</code>); standalone, agreement and base-blend scores recomputed out of fold by gui3d/build_data.py (GroupKFold(5) by prompt_id); ${fmt(fullOof, 4)} from reports/phase2_modernbert_eval.json; public costs from AGENTS.md. The passage clusters are an illustration.</p>`,
      table: tableHtml,
    });

    let mix = 1;
    let lastLabelMix = -1;
    let enterAt = null;
    let held = false; // the tower waits at its start between enter() and arrive()
    placeDots(1);

    return {
      group,
      view: { position: [4, 30, 80], target: [4, 11, 3] },
      panel,
      mount(panelEl) {
        const btn = panelEl.querySelector('[data-act="blend-groups"]');
        btn?.addEventListener('click', () => setGroups(!state.groups, panelEl));
      },
      enter() {
        enterAt = null;
        held = true;
        state.focus = null;
        for (const s of streams) { s.hover = false; paintStream(s); }
      },
      arrive() { held = false; }, // the next update starts the tower's rise

      update(t, dt) {
        const ft = ctx.reducedMotion ? 6 : t; // a frozen snapshot under reduced motion
        for (let i = 0; i < streams.length; i++) streams[i].particles.userData.update(ft);
        outFlow.userData.update(ft);
        if (!ctx.reducedMotion) {
          shell.rotation.y = t * 0.25;
          shell.rotation.x = t * 0.11;
          coreHalo.material.opacity = 0.22 + 0.06 * Math.sin(t * 1.7);
        }
        if (enterAt === null && !held) enterAt = t;
        const target = state.groups ? 1 : 0;
        mix = ctx.reducedMotion ? target : damp(mix, target, 3.2, dt);
        if (Math.abs(mix - target) < 1e-3) mix = target;
        const rise = ctx.reducedMotion ? 1 : held ? 0 : ease.outCubic(clamp01((t - enterAt) / 1.6));
        const ba = lerp(plain, grouped, mix);
        const h = towerY(lerp(BA0, ba, rise)) - TOWER_Y0;
        column.scale.y = Math.max(0.001, h);
        cap.position.y = TOWER_Y0 + h;
        const g = ringsById.groups;
        g.ring.material.opacity = 0.25 + 0.75 * mix;
        if (mix !== lastLabelMix) { // touch the DOM only while the toggle animates
          lastLabelMix = mix;
          g.label.userData.inner.style.opacity = String(0.45 + 0.55 * mix);
        }
        const e = ease.inOutCubic(mix);
        if (Math.abs(e - lastDotMix) > 1e-4) placeDots(e);
        ringMat.opacity = 0.4 * mix;
        feedMat.opacity = 0.3 * mix;
        chips.q8.material.emissiveIntensity = 0.2 + 0.4 * mix;
        chips.wemm4.material.emissiveIntensity = 0.2 + 0.4 * mix;
        for (let i = 0; i < groupHits.length; i++) groupHits[i].visible = mix > 0.5; // no group tooltips once the clusters dissolve
      },
    };
  },
};
