// Chapter 7: measuring it. train.csv is a grid of 150 prompts x 18 models; every CV split holds out
// whole prompts (GroupKFold(5) by prompt_id). The grid cycles through the five folds, lifting the
// held-out prompts; a toggle swaps in a random split to show the leak. Behind it, the test-like
// validation that decides between versions. Numbers: data.js (prompt_fold, grid_missing,
// v18_scores), reports/testlike_fit.json, the README results table and calibrated_blend.py.
import * as THREE from 'three';
import { BLEND_COLOR, INK, SLOTS, UNIT_BOX, bar, damp, esc, flat, fmt, legend, line, mulberry32, pct, signed, table, tip } from '../kit.js';

// grid
const PX = 0.38; // prompt pitch (x)
const PZ = 0.9; // model pitch (z)
const CW = 0.29; // cube width (x)
const CD = 0.68; // cube depth (z)
const CH = 0.34; // cube height
const LIFT = 2.4; // how far a held-out cell grows
const GZ = 13; // grid centre z
const PERIOD = 3.4; // seconds per fold while cycling
// chart
const BASE = 0.72; // the bars start here (the axis is truncated, and says so)
const SCALE = 400; // world units per unit of balanced accuracy
const CZ = -15; // chart z
const BW = 2.8; // bar width
const GROUP = 10; // structure pitch
const CX0 = 0; // x of the first structure

const STRUCTS = [
  { key: 'sparse', name: 'sparse', kept: '6% kept · uneven', groups: 'no groups', lines: ['6% kept', 'uneven rates', 'no groups'], long: 'keeps about 6% of passages, at very uneven per-model rates (log-normal spread 1.2), with no prompt groups' },
  { key: 'bestfit', name: 'bestfit', kept: '12% kept · uneven', groups: '2-prompt groups', lines: ['12% kept', 'uneven rates', 'prompt pairs'], long: 'keeps about 12%, uneven rates (spread 1.2); groups join the kept passages of 2 prompts. Of the structures tried, it best reproduced the public-board deltas' },
  { key: 'flat', name: 'flat', kept: '12% kept · even', groups: '2-prompt groups', lines: ['12% kept', 'even rates', 'prompt pairs'], long: 'keeps about 12% at equal per-model rates; groups join 2 prompts' },
  { key: 'full', name: 'full', kept: 'all of train.csv', groups: 'TF-IDF groups', lines: ['every passage', 'TF-IDF groups'], long: 'all of train.csv, with TF-IDF prompt groups feeding the experts' },
];

// Lit material whose emissive follows the per-instance colour (as kit.mat does for one colour).
function instancedMat(glowAmt) {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xffffff, emissiveIntensity: glowAmt, roughness: 0.5, metalness: 0.1 });
  m.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace(
      'vec3 totalEmissiveRadiance = emissive;',
      'vec3 totalEmissiveRadiance = emissive;\n#ifdef USE_COLOR\n\ttotalEmissiveRadiance *= vColor.rgb;\n#endif',
    );
  };
  return m;
}

export default {
  kicker: 'Measuring it',
  title: 'Hold out whole prompts, then test like the test',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const labels = data.labels;
    const K = labels.length;
    const P = data.n_prompts;
    const promptFold = data.prompt_fold;
    const NF = 5;
    const FOLD_C = SLOTS.slice(0, NF).map((h) => new THREE.Color(h));
    const missing = new Set(data.grid_missing.map(([p, m]) => p * K + m));

    // ---- cells (the empty one left out) ---------------------------------------------------
    const cellP = [];
    const cellM = [];
    for (let p = 0; p < P; p++) for (let m = 0; m < K; m++) if (!missing.has(p * K + m)) { cellP.push(p); cellM.push(m); }
    const NC = cellP.length; // 2,699
    const foldSize = Array.from({ length: NF }, (_, f) => promptFold.filter((x) => x === f).length);

    // a seeded random 5-fold split of the same cells (shuffle, then deal round-robin)
    const rand = mulberry32(2026);
    const order = Array.from({ length: NC }, (_, c) => c);
    for (let c = NC - 1; c > 0; c--) { const r = Math.floor(rand() * (c + 1)); [order[c], order[r]] = [order[r], order[c]]; }
    const randFold = new Uint8Array(NC);
    order.forEach((c, rank) => { randFold[c] = rank % NF; });
    // per prompt, how its passages spread over the random folds
    const spread = Array.from({ length: P }, () => new Array(NF).fill(0));
    for (let c = 0; c < NC; c++) spread[cellP[c]][randFold[c]]++;
    const perPrompt = Array.from({ length: P }, (_, p) => spread[p].reduce((a, b) => a + b, 0));
    // for each held-out fold: prompts that sit on both sides, and held-out passages with a sibling in training
    const leak = Array.from({ length: NF }, (_, f) => {
      let promptsIn = 0;
      let both = 0;
      let heldOut = 0;
      let withSibling = 0;
      for (let p = 0; p < P; p++) {
        const k = spread[p][f];
        if (k > 0) promptsIn++;
        if (k > 0 && k < perPrompt[p]) { both++; withSibling += k; }
        heldOut += k;
      }
      return { promptsIn, both, heldOut, withSibling };
    });
    const leakMin = Math.min(...leak.map((l) => l.both));
    const leakMax = Math.max(...leak.map((l) => l.both));
    const sibN = leak.reduce((a, l) => a + l.withSibling, 0);
    const heldN = leak.reduce((a, l) => a + l.heldOut, 0);
    const sibShare = sibN / heldN;

    // ---- layout ---------------------------------------------------------------------------
    const gx = (p) => (p - (P - 1) / 2) * PX;
    const gz = (m) => GZ + (m - (K - 1) / 2) * PZ;
    const gHalfX = ((P - 1) / 2) * PX + CW / 2;
    const gHalfZ = ((K - 1) / 2) * PZ + CD / 2;

    const plate = new THREE.Mesh(new THREE.PlaneGeometry(2 * gHalfX + 2.4, 2 * gHalfZ + 2.0), flat('#121a27', { opacity: 0.9 }));
    plate.rotation.x = -Math.PI / 2;
    plate.position.set(0, 0.005, GZ);
    group.add(plate);

    // ---- the grid: one InstancedMesh -------------------------------------------------------
    const cubes = new THREE.InstancedMesh(UNIT_BOX, instancedMat(0.32), NC);
    cubes.frustumCulled = false;
    group.add(cubes);
    const lift = new Float32Array(NC); // 0 = training, 1 = held out (animated)
    const state = { random: false, auto: !ctx.reducedMotion, fold: 0, prev: 0, switchT: 0, lastT: 0, restart: true, focusP: -1 };
    let settled = false;
    const foldOf = (c) => (state.random ? randFold[c] : promptFold[cellP[c]]);
    const delay = new Float32Array(NC);
    for (let c = 0; c < NC; c++) delay[c] = (cellP[c] / (P - 1)) * 0.55 + (cellM[c] / (K - 1)) * 0.08;
    const m4 = new THREE.Matrix4();
    const tmpC = new THREE.Color();
    function writeCube(c) {
      const u = lift[c];
      // a held-out cell rises into a wall; a prompt held out whole becomes one solid wall
      m4.makeScale(CW, CH + u * LIFT, CD);
      m4.setPosition(gx(cellP[c]), 0, gz(cellM[c]));
      cubes.setMatrixAt(c, m4);
      const focusDim = state.focusP >= 0 && cellP[c] !== state.focusP ? 0.55 : 1;
      tmpC.copy(FOLD_C[foldOf(c)]).multiplyScalar((0.3 + 0.95 * u) * focusDim);
      cubes.setColorAt(c, tmpC);
    }
    for (let c = 0; c < NC; c++) { lift[c] = foldOf(c) === state.fold ? 1 : 0; writeCube(c); }
    cubes.instanceMatrix.needsUpdate = true;
    cubes.instanceColor.needsUpdate = true;

    // hover / focus outline around one prompt's column of 18 passages
    const colBox = new THREE.LineSegments(new THREE.EdgesGeometry(UNIT_BOX), new THREE.LineBasicMaterial({ color: INK.ink, transparent: true, opacity: 0.9 }));
    colBox.visible = false;
    colBox.scale.set(CW + 0.16, LIFT + CH + 0.2, 2 * gHalfZ + 0.3);
    group.add(colBox);
    const showCol = (p) => {
      const q = p >= 0 ? p : state.focusP;
      colBox.visible = q >= 0;
      if (q >= 0) colBox.position.set(gx(q), -0.05, GZ);
    };

    // the empty cell, marked rather than drawn
    const [mp, mm] = data.grid_missing[0] || [-1, -1];
    if (mp >= 0) {
      const hole = new THREE.Mesh(new THREE.PlaneGeometry(CW + 0.06, CD + 0.06), flat(INK.ink, { opacity: 0.12 }));
      hole.rotation.x = -Math.PI / 2;
      hole.position.set(gx(mp), 0.03, gz(mm));
      group.add(hole);
      const hw = (CW + 0.06) / 2;
      const hd = (CD + 0.06) / 2;
      group.add(line([[gx(mp) - hw, 0.04, gz(mm) - hd], [gx(mp) + hw, 0.04, gz(mm) - hd], [gx(mp) + hw, 0.04, gz(mm) + hd], [gx(mp) - hw, 0.04, gz(mm) + hd], [gx(mp) - hw, 0.04, gz(mm) - hd]], INK.ink, { opacity: 0.9 }));
      ctx.pickable(hole, { tip: () => tip('The empty cell', [['prompt', `#${mp + 1}`], ['model', labels[mm]], ['passages', '0'], ['train.csv', `${data.n.toLocaleString('en')} = ${P} × ${K} − 1`]]) });
    }

    // grid labels (ink only: fold colours and family colours must not share this view)
    const status = ctx.label('', { cls: 'box' });
    status.center.set(0.5, 0); // hangs below the front edge, clear of the chart behind
    status.position.set(0, 0.1, GZ + gHalfZ + 1.9);
    group.add(status);
    const axP = ctx.label(`${P} prompts →`, { cls: 'muted' });
    axP.center.set(0, 0);
    axP.position.set(-gHalfX, 0.1, GZ + gHalfZ + 1.9);
    group.add(axP);
    for (const p of [0, 49, 99, 149].filter((x) => x < P)) {
      const tk = ctx.label(`#${p + 1}`, { cls: 'small muted num' });
      tk.position.set(gx(p), 0.1, GZ + gHalfZ + 0.75);
      group.add(tk);
    }
    const axM = ctx.label(`${K} models ↓`, { cls: 'muted' });
    axM.center.set(1, 0.5);
    axM.position.set(-gHalfX - 0.8, 0.1, GZ - gHalfZ - 0.2);
    group.add(axM);
    // family names, alternating sides so the one-model families never collide
    const famRuns = [];
    data.families.forEach((f, m) => {
      const last = famRuns[famRuns.length - 1];
      if (last && last.f === f) last.b = m; else famRuns.push({ f, a: m, b: m });
    });
    famRuns.forEach((r, k) => {
      const left = k % 2 === 0;
      const name = { claude: 'Claude', gemini: 'Gemini', glm: 'GLM', gpt: 'GPT', kimi: 'Kimi', qwen: 'Qwen' }[r.f] || r.f;
      const lab = ctx.label(`${name} ×${r.b - r.a + 1}`, { cls: 'small muted' });
      lab.center.set(left ? 1 : 0, 0.5);
      lab.position.set(left ? -gHalfX - 0.8 : gHalfX + 1.5, 0.1, (gz(r.a) + gz(r.b)) / 2);
      group.add(lab);
    });

    function statusHtml() {
      const f = state.fold;
      if (!state.random) {
        return `<strong>GroupKFold · fold ${f + 1} held out</strong><br>${foldSize[f]} whole prompts · ${promptFold.filter((x) => x === f).length * K - data.grid_missing.filter(([p]) => promptFold[p] === f).length} passages · 0 prompts on both sides`;
      }
      const l = leak[f];
      return `<strong>Random split · fold ${f + 1} held out</strong><br>${l.heldOut} passages from ${l.promptsIn} prompts · ${l.both} of those prompts also train`;
    }
    const refreshStatus = () => { status.userData.inner.innerHTML = statusHtml(); };
    refreshStatus();

    // ---- picking on the grid --------------------------------------------------------------
    function promptDetail(p) {
      if (!state.random) {
        const f = promptFold[p];
        const n = perPrompt[p];
        return `<h3>Prompt #${p + 1}</h3><p>All ${n} of its passages (one per model) are in <strong>fold ${f + 1}</strong>. When fold ${f + 1} is held out, nothing written for this prompt is in training, so the score cannot lean on recognising the topic.</p><p class="src">Press Random split instead to see the same prompt torn across folds.</p>`;
      }
      const parts = spread[p].map((k, f) => `fold ${f + 1} ×${k}`).join(', ');
      const f = state.fold;
      const out = spread[p][f];
      return `<h3>Prompt #${p + 1}, random split</h3><p>Its ${perPrompt[p]} passages fall in ${parts}. With fold ${f + 1} held out, ${out} of them are scored while the other ${perPrompt[p] - out} train: the model has already seen this prompt's topic, written by the other models.</p>`;
    }
    // The cubes are thin with gaps between them, so the plate under the grid is pickable too: a
    // pointer in a gap finds the nearest cell. The shell calls onHover only when the hit object or
    // instance changes, so the plate also moves the column outline from its tip callback.
    const cellIx = new Int32Array(P * K).fill(-1);
    for (let c = 0; c < NC; c++) cellIx[cellP[c] * K + cellM[c]] = c;
    const tmpV = new THREE.Vector3();
    function cellAt(hit) {
      if (hit.object === cubes) return hit.instanceId;
      group.worldToLocal(tmpV.copy(hit.point));
      const p = Math.round(tmpV.x / PX + (P - 1) / 2);
      const m = Math.round((tmpV.z - GZ) / PZ + (K - 1) / 2);
      if (p < 0 || p >= P || m < 0 || m >= K) return -1;
      return cellIx[p * K + m];
    }
    const gridPick = {
      tip: (hit) => {
        const c = cellAt(hit);
        if (hit.object !== cubes) showCol(c >= 0 ? cellP[c] : -1);
        if (c < 0) return null;
        const p = cellP[c];
        const f = foldOf(c);
        const rows = [['model', labels[cellM[c]]], ['fold', `${f + 1}`], ['now', f === state.fold ? 'held out' : 'training']];
        if (state.random) rows.push(['same prompt in training', `${perPrompt[p] - spread[p][state.fold]} of ${perPrompt[p]}`]);
        else rows.push(['same prompt', `all ${perPrompt[p]} in fold ${f + 1}`]);
        return tip(`Prompt #${p + 1}`, rows);
      },
      onHover: (hit) => {
        const c = hit ? cellAt(hit) : -1;
        showCol(c >= 0 ? cellP[c] : -1);
      },
      onClick: (hit) => {
        const c = cellAt(hit);
        if (c < 0) return;
        const p = cellP[c];
        if (state.focusP === p) {
          state.focusP = -1;
          ctx.setDetail(null);
        } else {
          state.focusP = p;
          state.auto = false;
          setFold(foldOf(c), false);
          ctx.setDetail(promptDetail(p));
        }
        settled = false;
        showCol(-1);
        syncAll();
      },
    };
    ctx.pickable(cubes, gridPick);
    ctx.pickable(plate, gridPick);

    // ---- test-like bars -------------------------------------------------------------------
    const vs = data.v18_scores;
    const yOf = (v) => Math.max(0.05, (v - BASE) * SCALE);
    const sx = (s) => CX0 + s * GROUP;
    const chartL = sx(0) - BW - 2.2;
    const chartR = sx(STRUCTS.length - 1) + BW + 2.2;
    const back = new THREE.Mesh(new THREE.PlaneGeometry(chartR - chartL, 2.0 * BW + 3), flat('#121a27', { opacity: 0.9 }));
    back.rotation.x = -Math.PI / 2;
    back.position.set((chartL + chartR) / 2, 0.005, CZ);
    group.add(back);
    const ticks = [0.72, 0.73, 0.74, 0.75, 0.76];
    for (const v of ticks) {
      const y = yOf(v);
      group.add(line([[chartL, y, CZ - BW / 2 - 0.3], [chartR, y, CZ - BW / 2 - 0.3]], INK.axis, { opacity: v === BASE ? 0.9 : 0.55 }));
      const tl = ctx.label(v.toFixed(2), { cls: 'small muted num' });
      tl.center.set(1, 0.5);
      tl.position.set(chartL - 0.4, y, CZ - BW / 2 - 0.3);
      group.add(tl);
    }
    const axisNote = ctx.label(`axis starts at ${BASE.toFixed(2)}`, { cls: 'small muted' });
    axisNote.center.set(1, 0.5);
    axisNote.position.set(chartL - 0.4, -0.9, CZ + 1.4);
    group.add(axisNote);

    const VERS = [
      { key: 'v16', name: 'V16', color: INK.muted, glow: 0.22, vals: vs.v16_testlike, mean: vs.v16_mean, lb: 0.704 },
      { key: 'v18', name: 'V18', color: BLEND_COLOR, glow: 0.1, vals: vs.testlike_drifted, mean: vs.testlike_mean, lb: vs.public_lb },
    ];
    STRUCTS.forEach((st, s) => {
      VERS.forEach((ver, k) => {
        const v = ver.vals[st.key];
        const x = sx(s) + (k === 0 ? -1 : 1) * (BW / 2 + 0.2);
        const b = bar(BW, yOf(v), BW, ver.color, { glow: ver.glow });
        b.position.set(x, 0, CZ);
        group.add(b);
        const other = VERS[1 - k].vals[st.key];
        ctx.pickable(b, {
          tip: () => tip(`${st.name} · ${ver.name}`, [
            ['balanced accuracy', fmt(v, 4)],
            [`${VERS[1 - k].name}`, fmt(other, 4)],
            ['V18 − V16', signed(vs.testlike_drifted[st.key] - vs.v16_testlike[st.key], 4)],
            ['draw', `${st.kept}, ${st.groups}`],
          ]),
          onHover: (hit) => { b.material.emissiveIntensity = hit ? ver.glow + 0.25 : ver.glow; },
        });
        const vl = ctx.label(fmt(v, 4), { cls: 'small num' });
        vl.center.set(k === 0 ? 0.68 : 0.32, 0.5); // lean the pair apart so neighbouring values never touch
        vl.position.set(x, yOf(v) + 0.75, CZ);
        group.add(vl);
      });
      const nl = ctx.label(`<strong>${esc(st.name)}</strong><br><span class="muted">${st.lines.map(esc).join("<br>")}</span>`, { cls: "small" });
      nl.center.set(0.5, 0);
      nl.position.set(sx(s), 0.05, CZ + BW / 2 + 0.7);
      group.add(nl);
    });
    // mean lines across the chart, in front of the bars
    VERS.forEach((ver, k) => {
      const y = yOf(ver.mean);
      const ln = line([[chartL + 0.4, y, CZ + BW / 2 + 0.15], [chartR - 0.4, y, CZ + BW / 2 + 0.15]], ver.color, { opacity: 0.95, dashed: k === 0 });
      group.add(ln);
      const ml = ctx.label(`${ver.name} mean ${fmt(ver.mean, 4)}`, { cls: 'small num' });
      ml.center.set(0, k === 1 ? 0.85 : 0.15); // V18 above its line, V16 below: the means are close
      ml.position.set(chartR - 0.2, y, CZ + BW / 2 + 0.15);
      group.add(ml);
    });
    const title = ctx.label(`Test-like validation · balanced accuracy`, { cls: 'big' });
    title.position.set((chartL + chartR) / 2, yOf(0.76) + 3.1, CZ - BW / 2);
    group.add(title);
    const key = ctx.label(VERS.map((v) => `<span class="dot" style="background:${v.color}"></span>${v.name} (public ${v.lb})`).join('&nbsp;&nbsp;&nbsp;'), { cls: 'small' });
    key.position.set((chartL + chartR) / 2, yOf(0.76) + 1.3, CZ - BW / 2);
    group.add(key);

    // ---- note card: why the test-like check exists ----------------------------------------
    // README results table: OOF and public score of the versions around each prompt-group step
    const CARD_X = -22;
    const card = ctx.label(`<strong>Up out of fold, down in public</strong><br>
      centring within a prompt group<br>
      <span class="num">OOF ${signed(0.7391 - 0.7217, 3)} · public ${signed(0.684 - 0.690, 3)}</span><br>
      one model per passage in a group<br>
      <span class="num">OOF ${signed(0.8495 - 0.7391, 3)} · public ${signed(0.663 - 0.684, 3)}</span><br>
      <span class="muted">hence the test-like checks →</span>`, { cls: 'box small' });
    card.center.set(0.5, 1); // the card sits on top of its post
    card.position.set(CARD_X, 6.4, CZ);
    group.add(card);
    group.add(line([[CARD_X, 0, CZ], [CARD_X, 6.4, CZ]], INK.axis, { opacity: 0.8 }));
    const cardFoot = new THREE.Mesh(new THREE.CircleGeometry(0.6, 24), flat(INK.axis, { opacity: 0.9 }));
    cardFoot.rotation.x = -Math.PI / 2;
    cardFoot.position.set(CARD_X, 0.02, CZ);
    group.add(cardFoot);

    // ---- fold control ---------------------------------------------------------------------
    let panelRoot = null;
    function setFold(f, fromUser = true) {
      if (f === state.fold) return;
      state.prev = state.fold;
      state.fold = f;
      state.switchT = state.lastT;
      settled = false;
      refreshStatus();
      if (fromUser) state.auto = false;
    }
    function syncAll() {
      refreshStatus();
      if (!panelRoot) return;
      panelRoot.querySelectorAll('[data-valid]').forEach((b) => {
        const v = b.dataset.valid;
        if (v === 'auto') b.setAttribute('aria-pressed', String(state.auto));
        else if (v === 'random') b.setAttribute('aria-pressed', String(state.random));
        else if (v.startsWith('f')) b.setAttribute('aria-pressed', String(!state.auto && state.fold === Number(v.slice(1))));
      });
    }

    // ---- panel ----------------------------------------------------------------------------
    const foldLegend = FOLD_C.map((_, f) => ({ label: `fold ${f + 1} (${foldSize[f]} prompts)`, color: SLOTS[f] }));
    const sw = (hex) => `<i style="display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;background:${hex}"></i>`;
    const foldBtns = FOLD_C.map((_, f) => `<button type="button" class="panel-btn" data-valid="f${f}" aria-pressed="false">${sw(SLOTS[f])}${f + 1}</button>`).join('');
    const delta = (s) => vs.testlike_drifted[s] - vs.v16_testlike[s];
    const tableRows = STRUCTS.map((st) => [st.name, `${st.kept}, ${st.groups}`, fmt(vs.v16_testlike[st.key], 4), fmt(vs.testlike_drifted[st.key], 4), signed(delta(st.key), 4)]);
    tableRows.push(['mean of the four', '', fmt(vs.v16_mean, 4), fmt(vs.testlike_mean, 4), signed(vs.testlike_mean - vs.v16_mean, 4)]);
    tableRows.push(['public LB', '', '0.704', String(vs.public_lb), signed(vs.public_lb - 0.704, 3)]);
    const wins = STRUCTS.filter((st) => delta(st.key) > 0).length;

    return {
      group,
      view: { position: [1, 51, 72], target: [1, 2, -3] },
      panel: {
        lede: `<p>Every model answered every prompt, so <code>train.csv</code> is a ${P} × ${K} grid. Each fold holds out <strong>whole prompts</strong>, never single passages. Then every candidate is scored again on subsamples built to look like the hidden test.</p>`,
        stats: [
          { label: 'folds', value: `${NF} × ${foldSize[0]}`, note: 'prompts each, GroupKFold' },
          { label: 'test-like mean, V18', value: fmt(vs.testlike_mean, 4), note: `V16 ${fmt(vs.v16_mean, 4)}` },
          { label: 'full OOF, V18', value: fmt(vs.full_oof, 4), note: 'all of train.csv' },
          { label: 'public LB, V18', value: String(vs.public_lb), note: 'V16 0.704' },
        ],
        body: `
          <div class="btn-row" role="group" aria-label="Held-out fold">
            <button type="button" class="panel-btn" data-valid="auto" aria-pressed="true">Cycle</button>${foldBtns}
          </div>
          <div class="btn-row">
            <button type="button" class="panel-btn" data-valid="random" aria-pressed="false">Random split instead</button>
          </div>
          ${legend(foldLegend)}
          ${legend([{ label: 'V16 bars', color: INK.muted }, { label: 'V18 bars', color: BLEND_COLOR }])}
          <h3>GroupKFold(5) by prompt_id</h3>
          <p>A prompt's 18 passages share a topic. If some of them train while the rest are scored, a model can win by recognising the topic instead of the author. So every split here holds out whole prompts. The LoRA folds and the GLM member's folds are the same ${NF} × ${foldSize[0]} prompts drawn here; CHEN Han's published folds split the prompts differently but are also prompt-pure, so every member's prediction for every passage is out of fold and the blend can be measured on all of <code>train.csv</code>.</p>
          <p>The seeded random split shown by the button deals the same ${NC.toLocaleString('en')} cells into 5 folds at random. Then, depending on the fold, <strong>${leakMin}${leakMax !== leakMin ? `–${leakMax}` : ''} of the ${P} prompts</strong> have passages on both sides, and ${sibN === heldN ? `every one of the ${heldN.toLocaleString('en')} held-out passages, across the five folds, has` : `${sibN.toLocaleString('en')} of the ${heldN.toLocaleString('en')} held-out passages (${pct(sibShare, 1)}) have`} a sibling from the same prompt in training. Under GroupKFold the count is 0.</p>
          <h3>Test-like validation</h3>
          <p>Two steps that lean on prompt groups gained out of fold and lost on the public board: centring the blend within a group (−0.006) and giving each passage in a group a different model (−0.021). The hidden test is built differently from <code>train.csv</code>, so <code>modeling/testlike.py</code> draws subsamples that look like it. The best-fitting draw (12% of passages kept, uneven per-model rates, groups that join 2 prompts) reproduces the board: −0.005 and −0.018 against −0.006 and −0.021, and +0.032 against +0.028 for the step that did help (CHEN Han's Qwen3-Embedding-8B expert).</p>
          <p>Candidates are scored on four structures, with the GLM features drifted as they are at test time. V18 beats V16 (the Tier 1 submission, public 0.704) on ${wins} of ${STRUCTS.length} (${signed(vs.testlike_mean - vs.v16_mean, 4)} on the mean) and gains ${signed(vs.public_lb - 0.704, 3)} in public.</p>
          <ul>${STRUCTS.map((st) => `<li><strong>${esc(st.name)}</strong>: ${esc(st.long)}.</li>`).join('')}</ul>
          <h3>Prompt-bootstrap intervals</h3>
          <p>Every gain is reported with a paired 95% interval from 1,000 resamples of whole prompts. Adding the first GLM member: +0.030 (+0.023 to +0.037). The user-turn prefix: +0.0087 (+0.002 to +0.016). The hybrid GLM head V18 uses, against V16's head: +0.0030 (−0.0019 to +0.0078), better in 89% of resamples. An interval that crosses zero is not a win on its own; the head was kept because it also gained on the drifted test-like draws.</p>
          <p class="src">Sources: data.js <code>prompt_fold</code> (the Qwen3-14B LoRA's fold column), <code>grid_missing</code> and <code>v18_scores</code> (from <code>reports/phase2_modernbert_eval.json</code>); structures from <code>STRESS_STRUCTURES</code> in <code>modeling/calibrated_blend.py</code>; board fit from <code>reports/testlike_fit.json</code>; OOF and public scores in the note card from the README results table; intervals from the README and <code>reports/phase1_pb115_sinkhorn.json</code>; CHEN Han's prompt-pure folds per <code>modeling/native_blend.py</code> and its fold column in <code>data/external/native_q8/tokens.npz</code>; the random split is a seeded illustration computed in this page.</p>`,
        table: table('Test-like validation, drifted GLM features: balanced accuracy', ['Structure', 'Draw', 'V16', 'V18', 'V18 − V16'], tableRows),
      },
      mount(root) {
        panelRoot = root;
        root.querySelectorAll('[data-valid]').forEach((b) => {
          b.addEventListener('click', () => {
            const v = b.dataset.valid;
            if (v === 'auto') {
              state.auto = ctx.reducedMotion ? false : !state.auto;
              // cycling under a focused prompt would leave its detail describing another fold
              if (state.auto && state.focusP >= 0) { state.focusP = -1; settled = false; showCol(-1); ctx.setDetail(null); }
              state.switchT = state.lastT;
              ctx.announce(state.auto ? 'Cycling through the folds' : `Fold ${state.fold + 1} held out`);
            } else if (v === 'random') {
              state.random = !state.random;
              settled = false;
              if (state.focusP >= 0) ctx.setDetail(promptDetail(state.focusP));
              const l = leak[state.fold];
              ctx.announce(state.random
                ? `Random split: ${l.both} of ${l.promptsIn} prompts in fold ${state.fold + 1} also have passages in training`
                : 'GroupKFold by prompt: no prompt on both sides');
            } else {
              setFold(Number(v.slice(1)));
              state.auto = false;
              if (state.focusP >= 0) ctx.setDetail(promptDetail(state.focusP));
              ctx.announce(`Fold ${state.fold + 1} held out: ${foldSize[state.fold]} prompts`);
            }
            syncAll();
          });
        });
        syncAll();
      },
      enter() {
        state.restart = true;
        state.auto = !ctx.reducedMotion;
        syncAll();
      },
      // restart the cycle where the flight lands, so fold 1 gets its full PERIOD in view
      arrive() { state.restart = true; },
      // drop the prompt focus on leaving; settled = false repaints the cubes without its dim
      exit() { state.focusP = -1; settled = false; colBox.visible = false; },
      update(t, dt) {
        state.lastT = t;
        if (state.restart) {
          state.restart = false;
          if (state.auto) { state.prev = state.fold; state.fold = 0; state.switchT = t; settled = false; refreshStatus(); }
        }
        if (state.auto && !ctx.reducedMotion && t - state.switchT > PERIOD) {
          state.prev = state.fold;
          state.fold = (state.fold + 1) % NF;
          state.switchT = t;
          settled = false;
          refreshStatus();
        }
        if (settled) return;
        const since = t - state.switchT;
        const snap = ctx.reducedMotion || dt === 0;
        let moving = false;
        for (let c = 0; c < NC; c++) {
          const fold = snap || since >= delay[c] ? state.fold : state.prev;
          const target = foldOf(c) === fold ? 1 : 0;
          const u = snap ? target : damp(lift[c], target, 8, dt);
          if (Math.abs(u - target) > 0.002) moving = true;
          lift[c] = Math.abs(u - target) > 0.002 ? u : target;
          writeCube(c);
        }
        cubes.instanceMatrix.needsUpdate = true;
        cubes.instanceColor.needsUpdate = true;
        cubes.boundingSphere = null;
        if (!moving && (snap || since > 0.7)) settled = true;
      },
    };
  },
};
