// Chapter 6: the verdict. The base blend's 18 x 18 confusion matrix (out of fold, before the GLM
// stage) as a terrain of columns: rows are the true model, columns the predicted one. The diagonal
// ridge is the correct answers; family blocks are outlined on the floor so within-family confusion
// reads at a glance. Numbers: data.js (base_blend.plain), reports/phase1_pb115_sinkhorn.json and
// reports/phase2_modernbert_eval.json via data.glm_stage / data.v18_scores.
import * as THREE from 'three';
import { BLEND_COLOR, FAMILY_COLORS, FAMILY_NAMES, FAMILY_ORDER, INK, SEQ, UNIT_BOX, damp, esc, familyOf, flat, fmt, legend, line, mat, pct, table, tip } from '../kit.js';

const PITCH = 2.2; // world units between neighbouring rows / columns
const FGAP = 0.9; // extra gap between family blocks
const COL = 1.7; // column footprint
const HMAX = 12; // height of a column that holds 100% of its row
const HIDE_PEAK = 11; // tallest mistake when the diagonal is hidden
const FLOOR_H = 0.05; // a zero cell is a flat tile

// Lit material whose emissive follows the per-instance colour, like kit.mat does for one colour.
function instancedMat(glowAmt) {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xffffff, emissiveIntensity: glowAmt, roughness: 0.55, metalness: 0.1 });
  m.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace(
      'vec3 totalEmissiveRadiance = emissive;',
      'vec3 totalEmissiveRadiance = emissive;\n#ifdef USE_COLOR\n\ttotalEmissiveRadiance *= vColor.rgb;\n#endif',
    );
  };
  return m;
}

export default {
  kicker: 'The verdict',
  title: 'Who gets mistaken for whom',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const labels = data.labels;
    const K = labels.length;
    const fams = labels.map(familyOf);
    const famIx = fams.map((f) => FAMILY_ORDER.indexOf(f));
    const conf = data.base_blend.plain.confusion;
    const support = conf.map((r) => r.reduce((a, b) => a + b, 0));
    const maxSupport = Math.max(...support);
    const share = conf.map((r, i) => r.map((v) => v / support[i]));
    const recall = conf.map((r, i) => r[i] / support[i]);
    const N = support.reduce((a, b) => a + b, 0);

    // ---- numbers computed from the matrix -------------------------------------------------
    const offCells = [];
    let correct = 0;
    let inFamily = 0;
    for (let i = 0; i < K; i++) {
      for (let j = 0; j < K; j++) {
        if (i === j) { correct += conf[i][j]; continue; }
        if (conf[i][j] > 0) offCells.push({ i, j, n: conf[i][j], s: share[i][j] });
        if (fams[i] === fams[j]) inFamily += conf[i][j];
      }
    }
    const mistakes = N - correct;
    offCells.sort((a, b) => b.n - a.n || b.s - a.s);
    const top5 = offCells.slice(0, 5);
    // every wrong answer tied for a row's largest count (three rows have a tie)
    const topMiss = labels.map((_, i) => {
      const mine = offCells.filter((c) => c.i === i);
      return mine.length ? mine.filter((c) => c.n === mine[0].n) : [];
    });
    // the family pair (either direction) that swaps the most passages across families
    const pairSum = {};
    for (const c of offCells) {
      if (fams[c.i] === fams[c.j]) continue;
      const key = [fams[c.i], fams[c.j]].sort().join('|');
      pairSum[key] = (pairSum[key] || 0) + c.n;
    }
    const [crossKey, crossN] = Object.entries(pairSum).sort((a, b) => b[1] - a[1])[0];
    const crossPair = crossKey.split('|').map((f) => FAMILY_NAMES[f]);
    const glmIx = labels.map((l, i) => (fams[i] === 'glm' ? i : -1)).filter((i) => i >= 0);
    const glmRecallBase = glmIx.reduce((a, i) => a + recall[i], 0) / glmIx.length;
    const gs = data.glm_stage;
    const vs = data.v18_scores;
    // V16 is the submission the journey calls "Tier 1"; its public score comes from the README table
    const tier1 = (data.lb_history || []).find((h) => h.step.startsWith('Tier 1'));

    // ---- layout ---------------------------------------------------------------------------
    const posOf = (i) => i * PITCH + famIx[i] * FGAP;
    const half = posOf(K - 1) / 2;
    const cx = (j) => posOf(j) - half; // predicted model -> x
    const cz = (i) => posOf(i) - half; // true model -> z (row 0 at the back)
    const edge = half + COL / 2;

    // ---- state ----------------------------------------------------------------------------
    const state = { mode: 'share', hideDiag: false, focus: -1 };
    const n2 = K * K;
    const cur = { h: new Float32Array(n2), t: new Float32Array(n2), d: new Float32Array(n2), z: new Uint8Array(n2) };
    const tgt = { h: new Float32Array(n2), t: new Float32Array(n2), d: new Float32Array(n2) };
    const valueOf = (i, j) => (state.mode === 'count' ? conf[i][j] / maxSupport : share[i][j]);
    function computeTargets() {
      let maxAll = 0;
      let maxOff = 0;
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
        const v = valueOf(i, j);
        maxAll = Math.max(maxAll, v);
        if (i !== j) maxOff = Math.max(maxOff, v);
      }
      const zoom = HIDE_PEAK / (maxOff * HMAX);
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
        const id = i * K + j;
        const v = valueOf(i, j);
        const diag = i === j;
        cur.z[id] = conf[i][j] === 0 ? 1 : 0;
        if (state.hideDiag) {
          tgt.h[id] = diag || v === 0 ? FLOOR_H : v * HMAX * zoom;
          tgt.t[id] = diag ? 0 : v / maxOff;
        } else {
          tgt.h[id] = v === 0 ? FLOOR_H : v * HMAX;
          tgt.t[id] = v / maxAll;
        }
        if (diag && state.hideDiag) cur.z[id] = 1; // a hidden diagonal cell reads as floor
        tgt.d[id] = state.focus < 0 || state.focus === i ? 1 : 0.22;
      }
    }

    // ---- floor, family blocks -------------------------------------------------------------
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(2 * edge + 3.2, 2 * edge + 3.2), flat('#121a27', { opacity: 0.88 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = 0.005;
    group.add(floor);
    const famBlocks = FAMILY_ORDER.map((f) => {
      const ids = labels.map((_, i) => i).filter((i) => fams[i] === f);
      return { f, a: ids[0], b: ids[ids.length - 1], n: ids.length };
    });
    const rim = 0.32;
    for (const blk of famBlocks) {
      const x0 = cx(blk.a) - COL / 2 - rim;
      const x1 = cx(blk.b) + COL / 2 + rim;
      const z0 = cz(blk.a) - COL / 2 - rim;
      const z1 = cz(blk.b) + COL / 2 + rim;
      const w = x1 - x0;
      const d = z1 - z0;
      const fill = new THREE.Mesh(new THREE.PlaneGeometry(w, d), flat(FAMILY_COLORS[blk.f], { opacity: 0.1 }));
      fill.rotation.x = -Math.PI / 2;
      fill.position.set((x0 + x1) / 2, 0.012, (z0 + z1) / 2);
      group.add(fill);
      const edgeMat = mat(FAMILY_COLORS[blk.f], { glow: 0.55 });
      const th = 0.13;
      for (const [ex, ez, sw, sd] of [
        [(x0 + x1) / 2, z0, w + th, th], [(x0 + x1) / 2, z1, w + th, th],
        [x0, (z0 + z1) / 2, th, d + th], [x1, (z0 + z1) / 2, th, d + th],
      ]) {
        const e = new THREE.Mesh(UNIT_BOX, edgeMat);
        e.scale.set(sw, 0.07, sd);
        e.position.set(ex, 0.01, ez);
        group.add(e);
      }
    }

    // ---- the terrain: one InstancedMesh for all 324 cells ---------------------------------
    const cols = new THREE.InstancedMesh(UNIT_BOX, instancedMat(0.3), n2);
    cols.frustumCulled = false;
    group.add(cols);
    // diagonal caps: per-instance colour so they dim with the rest when one row is focused
    const caps = new THREE.InstancedMesh(UNIT_BOX, instancedMat(0.7), K);
    caps.frustumCulled = false;
    group.add(caps);

    const SEQ_C = SEQ.map((h) => new THREE.Color(h));
    const ZERO_C = new THREE.Color(INK.grid);
    const CAP_C = new THREE.Color(BLEND_COLOR);
    const tmpC = new THREE.Color();
    const m4 = new THREE.Matrix4();
    function seqInto(out, t) {
      const x = Math.min(1, Math.max(0, t)) * (SEQ_C.length - 1);
      const k = Math.floor(x);
      return out.copy(SEQ_C[k]).lerp(SEQ_C[Math.min(SEQ_C.length - 1, k + 1)], x - k);
    }
    function writeCell(id) {
      const i = (id / K) | 0;
      const j = id - i * K;
      m4.makeScale(COL, Math.max(cur.h[id], 0.01), COL);
      m4.setPosition(cx(j), 0, cz(i));
      cols.setMatrixAt(id, m4);
      if (cur.z[id]) tmpC.copy(ZERO_C); else seqInto(tmpC, cur.t[id]);
      tmpC.multiplyScalar(cur.d[id]);
      cols.setColorAt(id, tmpC);
      if (i === j) {
        m4.makeScale(COL + 0.14, 0.16, COL + 0.14);
        m4.setPosition(cx(j), Math.max(cur.h[id], 0.01) - 0.02, cz(i));
        caps.setMatrixAt(i, m4);
        caps.setColorAt(i, tmpC.copy(CAP_C).multiplyScalar(cur.d[id]));
      }
    }
    function flush() {
      cols.instanceMatrix.needsUpdate = true;
      cols.instanceColor.needsUpdate = true;
      caps.instanceMatrix.needsUpdate = true;
      caps.instanceColor.needsUpdate = true;
      cols.boundingSphere = null; // heights changed: let the raycaster recompute
      caps.boundingSphere = null;
    }

    computeTargets();
    cur.h.set(tgt.h);
    cur.t.set(tgt.t);
    cur.d.set(tgt.d);
    for (let id = 0; id < n2; id++) writeCell(id);
    flush();
    let dirty = false;
    let held = false; // true from enter() until arrive(): the terrain stays flat while the camera flies in

    // ---- hover outline --------------------------------------------------------------------
    const hoverBox = new THREE.LineSegments(new THREE.EdgesGeometry(UNIT_BOX), new THREE.LineBasicMaterial({ color: INK.ink, transparent: true, opacity: 0.95 }));
    hoverBox.visible = false;
    group.add(hoverBox);
    function showHover(id) {
      if (id == null) { hoverBox.visible = false; return; }
      const i = (id / K) | 0;
      const j = id - i * K;
      hoverBox.visible = true;
      hoverBox.scale.set(COL + 0.12, Math.max(cur.h[id], 0.05) + 0.06, COL + 0.12);
      hoverBox.position.set(cx(j), 0, cz(i));
    }

    // ---- labels ---------------------------------------------------------------------------
    const dot = (f) => `<span class="dot" style="background:${FAMILY_COLORS[f]}"></span>`;
    // true model: left edge, right-aligned so each name ends at its row
    labels.forEach((l, i) => {
      const lab = ctx.label(`${esc(l)}`, { cls: 'small' });
      lab.center.set(1, 0.5);
      lab.position.set(-edge - 1.1, 0.1, cz(i));
      group.add(lab);
    });
    // predicted model: front edge, slanted, each name ending at its column
    labels.forEach((l, j) => {
      const lab = ctx.label(`<span style="display:inline-block;transform:rotate(-42deg) translateX(-50%);transform-origin:50% 50%">${esc(l)}</span>`, { cls: 'small' });
      lab.position.set(cx(j) + 0.2, 0.1, edge + 1.0);
      group.add(lab);
    });
    // family names: true families on the right edge (on the floor); predicted families in a
    // header that floats above the back edge, so the tall back columns never cover it
    const HEAD_Y = HMAX + 0.6;
    const headZ = -edge - 1.2;
    famBlocks.forEach((blk, b) => {
      const zc = (cz(blk.a) + cz(blk.b)) / 2;
      const r = ctx.label(`${dot(blk.f)}${FAMILY_NAMES[blk.f]}`, { cls: '' });
      r.center.set(0, 0.5);
      r.position.set(edge + 2.0, 0.1, zc);
      group.add(r);
      const x0 = cx(blk.a) - COL / 2;
      const x1 = cx(blk.b) + COL / 2;
      const brace = new THREE.Mesh(UNIT_BOX, mat(FAMILY_COLORS[blk.f], { glow: 0.5 }));
      brace.scale.set(x1 - x0, 0.12, 0.12);
      brace.position.set((x0 + x1) / 2, HEAD_Y, headZ);
      group.add(brace);
      // faint drop lines tie the floating header to its block of columns
      for (const xe of [x0, x1]) group.add(line([[xe, 0.02, headZ], [xe, HEAD_Y, headZ]], FAMILY_COLORS[blk.f], { opacity: 0.22 }));
      // two neighbouring one-model families (Kimi, Qwen) would touch if both were centred:
      // the first ends at its brace's right end, the second starts at its brace's left end
      const solo = blk.n === 1;
      const nextSolo = solo && famBlocks[b + 1]?.n === 1;
      const prevSolo = solo && famBlocks[b - 1]?.n === 1;
      const c = ctx.label(`${dot(blk.f)}${FAMILY_NAMES[blk.f]}`, { cls: 'small' });
      c.center.set(nextSolo ? 1 : prevSolo ? 0 : 0.5, 0.5);
      c.position.set(nextSolo ? x1 : prevSolo ? x0 : (x0 + x1) / 2, HEAD_Y + 1.0, headZ);
      group.add(c);
    });
    const tPred = ctx.label('predicted as →', { cls: 'muted' });
    tPred.center.set(1, 0.5);
    tPred.position.set(-edge - 0.4, HEAD_Y + 0.5, headZ);
    group.add(tPred);
    const tTrue = ctx.label('true model ↓', { cls: 'muted' });
    tTrue.center.set(1, 0.5);
    tTrue.position.set(-edge - 1.1, 0.1, -edge - 2.2);
    group.add(tTrue);

    // value labels on the five biggest mistakes
    const valueText = (c) => (state.mode === 'count' ? `${c.n}` : pct(c.s));
    const topLabels = top5.map((c, r) => {
      const lab = ctx.label('', { cls: 'small num box' });
      // Right of the column top. A pair of swapped models puts two big mistakes on diagonal
      // neighbours (i, j) and (i - 1, j + 1); the front one's label goes left so the two never meet.
      const left = top5.some((o) => o.i === c.i - 1 && o.j === c.j + 1);
      lab.center.set(left ? 1 : 0, 0.5);
      lab.userData.cell = c;
      lab.userData.dx = left ? -(COL / 2 + 0.2) : COL / 2 + 0.6;
      lab.userData.rank = r + 1;
      group.add(lab);
      return lab;
    });
    function placeTopLabels() {
      for (const lab of topLabels) {
        const c = lab.userData.cell;
        lab.position.set(cx(c.j) + lab.userData.dx, cur.h[c.i * K + c.j] + 0.45, cz(c.i));
      }
    }
    function textTopLabels() {
      for (const lab of topLabels) lab.userData.inner.textContent = valueText(lab.userData.cell);
    }
    textTopLabels();
    placeTopLabels();

    // ---- picking --------------------------------------------------------------------------
    const cellTip = (id) => {
      const i = (id / K) | 0;
      const j = id - i * K;
      const rows = [
        ['passages', String(conf[i][j])],
        [`share of ${labels[i]}`, pct(share[i][j], 1)],
      ];
      if (i === j) rows.push(['', 'correct: this is its recall']);
      else if (conf[i][j] === 0) rows.push(['', 'never confused']);
      else rows.push(['', fams[i] === fams[j] ? 'mistake within the family' : 'mistake across families']);
      return tip(`true ${labels[i]}, predicted ${labels[j]}`, rows);
    };
    function focusDetail(i) {
      const misses = offCells.filter((c) => c.i === i);
      const inF = misses.filter((c) => fams[c.j] === fams[i]).reduce((a, c) => a + c.n, 0);
      const missN = support[i] - conf[i][i];
      const rows = misses.slice(0, 8).map((c) => `<li>${esc(labels[c.j])}: <strong>${c.n}</strong> (${pct(c.s, 1)})${fams[c.j] === fams[i] ? '' : ' · other family'}</li>`).join('');
      return `<h3>${esc(labels[i])}</h3>
        <p>Recall <strong>${fmt(recall[i], 3)}</strong>: ${conf[i][i]} of its ${support[i]} passages named correctly. Of the ${missN} it lost, ${inF} (${pct(missN ? inF / missN : 0)}) went to another ${FAMILY_NAMES[fams[i]]} model.</p>
        ${rows ? `<p>Where its misses went:</p><ul>${rows}</ul>` : ''}
        <p class="src">Click the row again, or press Clear row focus, to show every row.</p>`;
    }
    let panelRoot = null;
    function setFocus(i) {
      state.focus = i;
      computeTargets();
      dirty = true;
      ctx.setDetail(i >= 0 ? focusDetail(i) : null);
      if (panelRoot) syncButtons(panelRoot);
      ctx.announce(i >= 0 ? `Showing the row of ${labels[i]}: recall ${fmt(recall[i], 3)}` : 'Showing every row');
    }
    ctx.pickable(cols, {
      tip: (hit) => cellTip(hit.instanceId),
      onHover: (hit) => showHover(hit ? hit.instanceId : null),
      onClick: (hit) => {
        const i = (hit.instanceId / K) | 0;
        setFocus(state.focus === i ? -1 : i);
      },
    });
    ctx.pickable(caps, {
      tip: (hit) => cellTip(hit.instanceId * K + hit.instanceId),
      onHover: (hit) => showHover(hit ? hit.instanceId * K + hit.instanceId : null),
      onClick: (hit) => setFocus(state.focus === hit.instanceId ? -1 : hit.instanceId),
    });
    // The floor between the columns finds the nearest cell, so the tooltip does not blink off in
    // the gaps. The shell calls onHover only when the hit object changes, so the floor moves the
    // hover outline from its tip callback.
    const tmpV = new THREE.Vector3();
    function nearestRow(v) {
      let best = -1;
      let bestD = PITCH / 2 + FGAP / 2;
      for (let k = 0; k < K; k++) {
        const d = Math.abs(posOf(k) - half - v);
        if (d <= bestD) { bestD = d; best = k; }
      }
      return best;
    }
    function floorCell(hit) {
      group.worldToLocal(tmpV.copy(hit.point));
      const i = nearestRow(tmpV.z);
      const j = nearestRow(tmpV.x);
      return i < 0 || j < 0 ? -1 : i * K + j;
    }
    ctx.pickable(floor, {
      tip: (hit) => {
        const id = floorCell(hit);
        showHover(id >= 0 ? id : null);
        return id >= 0 ? cellTip(id) : null;
      },
      onHover: (hit) => {
        const id = hit ? floorCell(hit) : -1;
        showHover(id >= 0 ? id : null);
      },
      onClick: (hit) => {
        const id = floorCell(hit);
        if (id < 0) return;
        const i = (id / K) | 0;
        setFocus(state.focus === i ? -1 : i);
      },
    });

    // ---- panel ----------------------------------------------------------------------------
    function syncButtons(root) {
      root.querySelectorAll('[data-verdict]').forEach((b) => {
        const v = b.dataset.verdict;
        if (v === 'share' || v === 'count') b.setAttribute('aria-pressed', String(state.mode === v));
        if (v === 'diag') b.setAttribute('aria-pressed', String(state.hideDiag));
        if (v === 'clear') {
          // a focused button that disables itself would drop focus: hand it to its neighbour
          const off = state.focus < 0;
          if (off && document.activeElement === b) root.querySelector('[data-verdict="diag"]')?.focus();
          b.disabled = off;
        }
      });
    }
    const famLegend = FAMILY_ORDER.map((f) => ({ label: `${FAMILY_NAMES[f]} block`, color: FAMILY_COLORS[f] }));
    const ramp = `<div style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--ink-2);margin:2px 0 6px">
        <span>few</span><span style="flex:1;height:9px;border-radius:3px;background:linear-gradient(90deg,${SEQ.join(',')})"></span><span>many</span></div>`;
    const top5Html = top5.map((c) => `<li>${esc(labels[c.i])} → ${esc(labels[c.j])}: <strong>${c.n}</strong> (${pct(c.s)})</li>`).join('');
    const tableRows = labels.map((l, i) => {
      const m = topMiss[i];
      if (!m.length) return [l, FAMILY_NAMES[fams[i]], fmt(recall[i], 3), '–', '–'];
      const names = m.map((c) => labels[c.j]).join(' / ');
      return [l, FAMILY_NAMES[fams[i]], fmt(recall[i], 3), m.length > 1 ? `${names} (tie)` : names, `${m[0].n} (${pct(m[0].s)})${m.length > 1 ? ' each' : ''}`];
    });

    return {
      group,
      view: { position: [2, 70, 57], target: [2, 1, 0] },
      panel: {
        lede: `<p>Every passage in <code>train.csv</code>, held out and named by the <strong>base blend</strong>, before the GLM stage. A column stands where the true model (row) meets the predicted one (column). The bright ridge is the correct answers; the rest are mistakes, and most of them stay inside the author's own family.</p>`,
        stats: [
          { label: 'base blend (no GLM stage)', value: fmt(data.base_blend.plain.ba, 4), note: 'balanced accuracy, OOF' },
          { label: 'mistakes within family', value: pct(inFamily / mistakes), note: `${inFamily} of ${mistakes}` },
          { label: '+ GLM stage', value: fmt(gs.plain_oof_ba, 4), note: 'plain OOF, Phase 1 blend' },
          { label: 'V18 full OOF', value: fmt(vs.full_oof, 4), note: `public LB ${vs.public_lb}` },
        ],
        body: `
          <div class="btn-row" role="group" aria-label="Column height">
            <button type="button" class="panel-btn" data-verdict="share" aria-pressed="true">Share of the true model</button>
            <button type="button" class="panel-btn" data-verdict="count" aria-pressed="false">Counts</button>
          </div>
          <div class="btn-row">
            <button type="button" class="panel-btn" data-verdict="diag" aria-pressed="false">Hide the diagonal</button>
            <button type="button" class="panel-btn" data-verdict="clear" disabled>Clear row focus</button>
          </div>
          ${ramp}
          ${legend([{ label: 'correct (diagonal cap)', color: BLEND_COLOR }, ...famLegend])}
          <p>Height is the share of the true model's passages that landed in each column (row-normalised). Every model has ${maxSupport} passages except ${esc(labels[support.indexOf(Math.min(...support))])} (${Math.min(...support)}), so counts and shares draw almost the same terrain. <strong>Hide the diagonal</strong> flattens the correct answers and stretches the mistakes. Click any column to focus its row.</p>
          <h3>The five biggest mistakes</h3>
          <ul>${top5Html}</ul>
          <p>Of the ${mistakes} mistakes (${pct(mistakes / N)} of ${N.toLocaleString('en')} passages), <strong>${inFamily}</strong> name a model from the author's own family: the Gemini flashes swap with each other, and so do the GPT-5.x models. The largest leak across families is ${crossPair[0]} ↔ ${crossPair[1]} (${crossN} passages in the two directions). The GLM stage goes after both GLM problems: glm-5.3 against glm-5.3-flash, and GLM against everyone else.</p>
          <h3>Before and after the GLM stage</h3>
          <p>This matrix is the base blend: balanced accuracy <strong>${fmt(data.base_blend.plain.ba, 4)}</strong>, GLM recall ${fmt(glmRecallBase, 3)} (mean of glm-5.3 and glm-5.3-flash). The GLM stage scores the most GLM-like ${pct(gs.cover)} (by blend GLM probability) under the real GLM-5.3 and GLM-5.3-Flash weights. Its own measurement was made on the Phase 1 blend (V16, the Tier 1 submission${tier1 ? ` at public ${tier1.lb}` : ''}: its members, with Mistral-7B where V18 has ModernBERT), not on this exact matrix: there the stage brings the mean GLM recall to <strong>${fmt(gs.glm_recall, 3)}</strong>, claude-fable-5 recall to ${fmt(gs.claude_fable_5_recall, 3)} and the plain out-of-fold score to <strong>${fmt(gs.plain_oof_ba, 4)}</strong>. V18 itself, with the GLM stage and TF-IDF prompt groups feeding the experts, scores <strong>${fmt(vs.full_oof, 4)}</strong> out of fold and <strong>${vs.public_lb}</strong> on the public board.</p>
          <p class="src">Sources: data.js <code>base_blend.plain</code> (confusion and recall recomputed by <code>gui3d/build_data.py</code> from the out-of-fold logits with V18's weights and temperatures); GLM-stage numbers from <code>reports/phase1_pb115_sinkhorn.json</code> (<code>winner_hybrid_rbf_svc</code>, measured on the Phase 1 blend); ties in the table's top confusion are listed together; V18 full OOF from <code>reports/phase2_modernbert_eval.json</code>; public LBs (V16, V18) from the README.</p>`,
        table: table('Base blend, per true model: recall and its most common wrong answer', ['Model', 'Family', 'Recall', 'Top confusion', 'Passages'], tableRows),
      },
      mount(root) {
        panelRoot = root;
        root.querySelectorAll('[data-verdict]').forEach((b) => {
          b.addEventListener('click', () => {
            const v = b.dataset.verdict;
            if (v === 'share' || v === 'count') {
              state.mode = v;
              textTopLabels();
              ctx.announce(v === 'count' ? 'Heights show passage counts' : 'Heights show the share of the true model');
            } else if (v === 'diag') {
              state.hideDiag = !state.hideDiag;
              ctx.announce(state.hideDiag ? 'Diagonal hidden: only mistakes stand' : 'Diagonal shown');
            } else if (v === 'clear') {
              setFocus(-1);
              return;
            }
            computeTargets();
            dirty = true;
            syncButtons(root);
          });
        });
        syncButtons(root);
        if (state.focus >= 0) ctx.setDetail(focusDetail(state.focus));
      },
      enter() {
        if (ctx.reducedMotion) return;
        // the terrain grows out of the floor each time the chapter opens: flat while the camera
        // flies in, held there until arrive()
        for (let id = 0; id < n2; id++) { cur.h[id] = FLOOR_H; writeCell(id); }
        flush();
        placeTopLabels();
        held = true;
      },
      arrive() {
        // the camera has landed: let the terrain grow
        held = false;
        dirty = true;
      },
      exit() {
        hoverBox.visible = false;
        // a reader who leaves mid-flight never gets arrive(): grow while leaving, so the chapter
        // never sits flat as a neighbour
        if (held) { held = false; dirty = true; }
      },
      update(t, dt) {
        if (!dirty || held) return;
        const snap = ctx.reducedMotion;
        let moving = false;
        for (let id = 0; id < n2; id++) {
          if (snap) {
            cur.h[id] = tgt.h[id]; cur.t[id] = tgt.t[id]; cur.d[id] = tgt.d[id];
          } else {
            cur.h[id] = damp(cur.h[id], tgt.h[id], 5, dt);
            cur.t[id] = damp(cur.t[id], tgt.t[id], 5, dt);
            cur.d[id] = damp(cur.d[id], tgt.d[id], 7, dt);
            if (Math.abs(cur.h[id] - tgt.h[id]) > 0.002 || Math.abs(cur.t[id] - tgt.t[id]) > 0.002 || Math.abs(cur.d[id] - tgt.d[id]) > 0.002) moving = true;
          }
          writeCell(id);
        }
        flush();
        placeTopLabels();
        if (hoverBox.visible) hoverBox.visible = false;
        if (!moving && dt > 0) {
          dirty = false;
          for (let id = 0; id < n2; id++) { cur.h[id] = tgt.h[id]; cur.t[id] = tgt.t[id]; cur.d[id] = tgt.d[id]; writeCell(id); }
          flush();
          placeTopLabels();
        }
      },
    };
  },
};
