// Chapter 3: who catches whom. A skyline of recall: six rows (the five judges, then the base blend
// before the GLM stage) by 18 columns (the models, grouped by family). A bar's height and colour
// are the share of that model's passages the row names correctly, out of fold. On the blend row a
// collar marks the best single judge for that model (a thin stem joins it to a bar that falls
// short). The camera looks down steeply so each row stays readable; panel buttons focus one row or
// sort the columns by the blend's recall. Numbers: data.js (members[*].recall,
// base_blend.plain.recall / .confusion / .ba, agreement, support, labels, families).
import * as THREE from 'three';
import { BLEND_COLOR, FAMILY_COLORS, FAMILY_NAMES, FAMILY_ORDER, INK, MEMBERS, SEQ, UNIT_BOX, clamp01, damp, ease, esc, flat, fmt, legend, mat, seqColor, signed, table, tip } from '../kit.js';

const H = 10; // bar height at recall 1.0
const PITCH = 2.4; // column pitch inside a family
const GAP = 1.4; // extra gap between families
const ROW_Z = 4.2; // row pitch
const BW = 1.35; // bar width (x)
const BD = 2.0; // bar depth (z)
const DIM = 0.8; // how far a dimmed row fades towards the background
const BLEND_GAP = 1.6; // extra space that sets the blend row apart from the five judges
// Column labels lean this many degrees. At 38 degrees neighbouring names sat 12.8 px apart on a
// 13.1 px line at 1024 x 768 (touching); at 45 they clear it.
const LABEL_DEG = 45;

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

export default {
  kicker: 'Per-model recall',
  title: 'Who catches whom: recall by judge and model',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const labels = data.labels;
    const K = labels.length;
    const blend = data.base_blend.plain;
    const rows = [
      ...MEMBERS.map((m) => ({ key: m.key, short: m.short, name: m.name, color: m.color, recall: data.members[m.key].recall, ba: data.members[m.key].ba })),
      { key: 'blend', short: 'Base blend', name: 'Base blend, before the GLM stage', color: BLEND_COLOR, recall: blend.recall, ba: blend.ba },
    ];
    const R = rows.length;
    const BLEND_ROW = R - 1;
    const nMembers = MEMBERS.length;

    // columns: models in family order, a gap between families
    const cols = [];
    FAMILY_ORDER.forEach((f) => labels.forEach((l, i) => { if (data.families[i] === f) cols.push(i); }));
    const famX = new Float32Array(K);
    {
      let x = 0;
      cols.forEach((li, c) => {
        if (c > 0 && data.families[li] !== data.families[cols[c - 1]]) x += GAP;
        famX[c] = x;
        x += PITCH;
      });
      const w = famX[K - 1];
      for (let c = 0; c < K; c++) famX[c] -= w / 2;
    }
    const halfW = famX[K - 1];
    // sorted layout: ascending blend recall (hardest on the left), evenly spread over the same width
    const order = cols.map((li, c) => c).sort((a, b) => blend.recall[cols[a]] - blend.recall[cols[b]]);
    const sortX = new Float32Array(K);
    order.forEach((c, rank) => { sortX[c] = -halfW + (rank * 2 * halfW) / (K - 1); });
    const colX = Float32Array.from(famX);
    // judges in front, then a wider gap, then the blend at the back
    const zRow = rows.map((_, r) => ((R - 1) / 2) * ROW_Z - r * ROW_Z + BLEND_GAP / 2 - (r === BLEND_ROW ? BLEND_GAP : 0));
    const zFront = zRow[0] + BD / 2;
    const zBack = zRow[BLEND_ROW] - BD / 2;
    const xLeft = -halfW - BW / 2;

    // derived facts (all computed from data.js)
    // best single judge per model; `all` lists every judge tied at the top (for example Q-Emb-8B and
    // WeMM-4B on gemini-3.1-pro-preview); the collar takes the first one's colour
    const bestOf = cols.map((li) => {
      let bi = 0;
      for (let r = 1; r < nMembers; r++) if (rows[r].recall[li] > rows[bi].recall[li]) bi = r;
      const v = rows[bi].recall[li];
      const all = [];
      for (let r = 0; r < nMembers; r++) if (Math.abs(rows[r].recall[li] - v) <= 1e-9) all.push(r);
      return { r: bi, v, all, names: all.map((r) => rows[r].short).join(' = ') };
    });
    const diffBest = cols.map((li, c) => blend.recall[li] - bestOf[c].v);
    const confusedWith = (li) => {
      const row = blend.confusion[li];
      let bj = -1;
      row.forEach((n, j) => { if (j !== li && (bj < 0 || n > row[bj])) bj = j; });
      return { j: bj, n: row[bj] };
    };

    // ------------------------------------------------------------------------------------------
    // Floor, back wall with recall gridlines
    // ------------------------------------------------------------------------------------------
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(2 * halfW + 12, zFront - zBack + 7), flat('#121a27', { opacity: 0.85 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(0, 0.01, (zFront + zBack) / 2 + 0.5);
    group.add(floor);
    const zWall = zBack - 0.9;
    const gridX0 = xLeft - 1;
    const gridX1 = halfW + BW / 2 + 1;
    // gridlines every 0.25; only 0.5 and 1.0 are labelled (the camera looks down, so the wall is short)
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      const ln = new THREE.Mesh(new THREE.BoxGeometry(gridX1 - gridX0, 0.04, 0.04), flat(v === 0 ? INK.axis : INK.muted, { opacity: v === 0 ? 1 : 0.45 }));
      ln.position.set((gridX0 + gridX1) / 2, v * H, zWall);
      group.add(ln);
      if (v === 0.5 || v === 1) {
        const l = ctx.label(v === 1 ? 'recall 1.0' : '0.5', { cls: 'small muted num' });
        l.center.set(1, 0.5);
        l.position.set(gridX0 - 0.4, v * H, zWall);
        group.add(l);
      }
    });
    // a faint rule on the floor between the judges and the blend
    const divider = new THREE.Mesh(new THREE.BoxGeometry(gridX1 - gridX0, 0.03, 0.08), flat(INK.ink2, { opacity: 0.35 }));
    divider.position.set((gridX0 + gridX1) / 2, 0.03, (zRow[BLEND_ROW - 1] + zRow[BLEND_ROW]) / 2);
    group.add(divider);
    const post = new THREE.Mesh(new THREE.BoxGeometry(0.05, H, 0.05).translate(0, H / 2, 0), flat(INK.muted, { opacity: 0.6 }));
    post.position.set(gridX0, 0, zWall);
    group.add(post);

    // ------------------------------------------------------------------------------------------
    // The 108 bars (one InstancedMesh). Colour = seqColor(recall); a little self-light keeps the
    // ramp readable in the dark scene.
    // ------------------------------------------------------------------------------------------
    const barMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, metalness: 0.05 });
    barMat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <emissivemap_fragment>',
        '#include <emissivemap_fragment>\n#ifdef USE_COLOR\n\ttotalEmissiveRadiance += vColor.rgb * 0.22;\n#endif',
      );
    };
    barMat.customProgramCacheKey = () => 'ntl3d-skyline-bars';
    const bars = new THREE.InstancedMesh(UNIT_BOX, barMat, R * K);
    const baseColor = [];
    for (let r = 0; r < R; r++) for (let c = 0; c < K; c++) baseColor.push(seqColor(rows[r].recall[cols[c]]));
    baseColor.forEach((col, id) => bars.setColorAt(id, col));
    group.add(bars);
    const grow = new Float32Array(R * K).fill(1);
    const m4 = new THREE.Matrix4();
    const vPos = new THREE.Vector3();
    const vScale = new THREE.Vector3();
    const qId = new THREE.Quaternion();
    const tmpC = new THREE.Color();
    const bgC = new THREE.Color(INK.bg);
    const writeBar = (r, c) => {
      const id = r * K + c;
      vPos.set(colX[c], 0, zRow[r]);
      vScale.set(BW, Math.max(1e-3, rows[r].recall[cols[c]] * H * grow[id]), BD);
      m4.compose(vPos, qId, vScale);
      bars.setMatrixAt(id, m4);
    };
    const writeAll = () => {
      for (let r = 0; r < R; r++) for (let c = 0; c < K; c++) writeBar(r, c);
      bars.instanceMatrix.needsUpdate = true;
    };
    writeAll();
    bars.computeBoundingSphere(); // full heights, all columns: valid for every later layout

    // collars on the blend row: the best single judge's recall for that model, in its colour. Where
    // the blend falls short of that judge, a thin stem joins the bar top to its floating collar.
    const collarMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 1 });
    const collars = new THREE.InstancedMesh(new THREE.BoxGeometry(BW + 0.55, 0.12, BD + 0.55), collarMat, K);
    bestOf.forEach((b, c) => collars.setColorAt(c, new THREE.Color(rows[b.r].color)));
    const stems = new THREE.InstancedMesh(UNIT_BOX, collarMat, K);
    bestOf.forEach((b, c) => stems.setColorAt(c, new THREE.Color(rows[b.r].color)));
    const writeCollar = (c) => {
      vPos.set(colX[c], bestOf[c].v * H, zRow[BLEND_ROW]);
      vScale.set(1, 1, 1);
      m4.compose(vPos, qId, vScale);
      collars.setMatrixAt(c, m4);
      const top = blend.recall[cols[c]] * H;
      const gap = Math.max(0, bestOf[c].v * H - top);
      vPos.set(colX[c], top, zRow[BLEND_ROW]);
      vScale.set(gap > 0 ? 0.12 : 1e-3, Math.max(1e-3, gap), gap > 0 ? 0.12 : 1e-3);
      m4.compose(vPos, qId, vScale);
      stems.setMatrixAt(c, m4);
    };
    for (let c = 0; c < K; c++) writeCollar(c);
    collars.instanceMatrix.needsUpdate = true;
    stems.instanceMatrix.needsUpdate = true;
    collars.computeBoundingSphere();
    stems.computeBoundingSphere();
    group.add(collars, stems);

    // hover outline
    const outline = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0)), new THREE.LineBasicMaterial({ color: INK.ink, transparent: true, opacity: 0.95 }));
    outline.visible = false;
    group.add(outline);
    let hoverId = -1;
    const placeOutline = () => {
      if (hoverId < 0) { outline.visible = false; return; }
      const r = Math.floor(hoverId / K);
      const c = hoverId % K;
      outline.visible = true;
      outline.position.set(colX[c], 0, zRow[r]);
      outline.scale.set(BW + 0.25, Math.max(0.05, rows[r].recall[cols[c]] * H * grow[hoverId]) + 0.12, BD + 0.25);
    };

    // ------------------------------------------------------------------------------------------
    // Row identity: a marker block in the row's colour and an ink label at the row start
    // ------------------------------------------------------------------------------------------
    const rowLabels = [];
    rows.forEach((row, r) => {
      const mk = new THREE.Mesh(UNIT_BOX, mat(row.color, { glow: r === BLEND_ROW ? 0.35 : 0.45 }));
      mk.scale.set(1.3, 1.3, 1.3);
      mk.position.set(xLeft - 1.6, 0, zRow[r]);
      group.add(mk);
      ctx.pickable(mk, {
        tip: () => tip(row.name, [['balanced accuracy', fmt(row.ba, 4)], ['lowest recall', (() => { let c0 = 0; cols.forEach((li, c) => { if (row.recall[li] < row.recall[cols[c0]]) c0 = c; }); return `${labels[cols[c0]]} ${fmt(row.recall[cols[c0]], 3)}`; })()], ['click', focus === r ? 'show all rows' : 'focus this row']]),
        onClick: () => setFocus(focus === r ? -1 : r),
      });
      const l = ctx.label(`${esc(row.short)} <span class="muted">BA ${fmt(row.ba, 3)}</span>`, { cls: 'num' });
      l.center.set(1, 0.5);
      l.position.set(xLeft - 2.7, 0.65, zRow[r]);
      group.add(l);
      rowLabels.push(l);
    });

    // ------------------------------------------------------------------------------------------
    // Column labels (model names, rotated so they never collide) and family headers at the back
    // ------------------------------------------------------------------------------------------
    const colLabels = cols.map((li, c) => {
      const f = data.families[li];
      const l = ctx.label(`<span style="display:inline-block;transform:rotate(-${LABEL_DEG}deg);transform-origin:100% 50%"><span class="dot" style="background:${FAMILY_COLORS[f]};border-radius:50%"></span>${esc(labels[li])}</span>`, { cls: 'small' });
      l.center.set(1, 0.5);
      l.position.set(colX[c] + 0.5, 0, zFront + 0.9);
      group.add(l);
      return l;
    });
    const famHeaders = [];
    const famRules = [];
    const ruleMats = [];
    let lift = 0; // one-model families sit side by side: lift every second one so names never touch
    FAMILY_ORDER.forEach((f) => {
      const cs = cols.map((li, c) => (data.families[li] === f ? c : -1)).filter((c) => c >= 0);
      if (!cs.length) return;
      lift = cs.length === 1 && lift === 0 && famHeaders.length && famHeaders[famHeaders.length - 1].userData.narrow ? 3.2 : 0;
      const x0 = famX[cs[0]] - BW / 2;
      const x1 = famX[cs[cs.length - 1]] + BW / 2;
      const rm = flat(FAMILY_COLORS[f], { opacity: 0.9 });
      ruleMats.push(rm);
      const rule = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, 0.1, 0.5), rm);
      rule.position.set((x0 + x1) / 2, 0.05, zBack - 0.35);
      group.add(rule);
      famRules.push(rule);
      ctx.pickable(rule, { tip: () => tip(`${FAMILY_NAMES[f]} family`, [['models', String(cs.length)], ['base blend recall', cs.map((c) => fmt(blend.recall[cols[c]], 2)).join(' · ')]]) });
      const l = ctx.label(`<span class="dot" style="background:${FAMILY_COLORS[f]};border-radius:50%"></span>${esc(FAMILY_NAMES[f])}`, {});
      l.position.set((x0 + x1) / 2, H + 2.2 + lift, zWall);
      l.userData.narrow = cs.length === 1;
      group.add(l);
      famHeaders.push(l);
    });

    // ------------------------------------------------------------------------------------------
    // Interaction: hover a bar, click to focus its row; panel toggles for focus and sorting
    // ------------------------------------------------------------------------------------------
    let focus = -1;
    let sorted = false;
    const dim = new Float32Array(R);
    let famFade = 0;
    let panelEl = null;
    let growing = false;
    let growT0 = -1;
    let layoutDirty = false;

    ctx.pickable(bars, {
      tip: (hit) => {
        const id = hit.instanceId;
        const r = Math.floor(id / K);
        const c = id % K;
        const li = cols[c];
        const rec = rows[r].recall[li];
        const sup = data.support[li];
        const out = [
          ['recall', fmt(rec, 3)],
          ['named correctly', `${Math.round(rec * sup)} of ${sup} passages`],
          ['family', FAMILY_NAMES[data.families[li]]],
        ];
        if (r === BLEND_ROW) {
          const b = bestOf[c];
          const cw = confusedWith(li);
          out.push(['best single judge', `${b.names} ${fmt(b.v, 3)}`]);
          out.push(['blend − best judge', signed(diffBest[c], 3)]);
          out.push(['most often called', `${labels[cw.j]} (${cw.n})`]);
        } else {
          out.push(['base blend', fmt(blend.recall[li], 3)]);
          out.push([`blend − ${rows[r].short}`, signed(blend.recall[li] - rec, 3)]);
          const b = bestOf[c];
          out.push(['best judge here', b.all.includes(r) ? (b.all.length > 1 ? `yes, tied (${b.names})` : 'yes') : b.names]);
        }
        return tip(`${rows[r].short} on ${labels[li]}`, out);
      },
      onHover: (hit) => { hoverId = hit ? hit.instanceId : -1; placeOutline(); },
      onClick: (hit) => { const r = Math.floor(hit.instanceId / K); setFocus(focus === r ? -1 : r); },
    });
    const collarTip = (hit) => {
      const c = hit.instanceId;
      const li = cols[c];
      const b = bestOf[c];
      return tip(`Best single judge on ${labels[li]}`, [[b.all.length > 1 ? 'judges (tied)' : 'judge', b.all.map((r) => rows[r].name).join(', ')], ['its recall', fmt(b.v, 3)], ['base blend', fmt(blend.recall[li], 3)], ['blend − best judge', signed(diffBest[c], 3)]]);
    };
    ctx.pickable(collars, { tip: collarTip });
    ctx.pickable(stems, { tip: collarTip });

    const syncButtons = () => {
      if (!panelEl) return;
      panelEl.querySelectorAll('[data-focus]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.focus) === focus)));
      const s = panelEl.querySelector('[data-sort]');
      if (s) s.setAttribute('aria-pressed', String(sorted));
    };
    function setFocus(r) {
      focus = r;
      syncButtons();
      ctx.announce(r < 0 ? 'All rows shown' : `Focused on ${rows[r].name}: balanced accuracy ${fmt(rows[r].ba, 3)}`);
    }
    const setSorted = (s) => {
      sorted = s;
      layoutDirty = true;
      syncButtons();
      ctx.announce(s ? 'Columns sorted by base-blend recall, lowest first' : 'Columns grouped by family');
    };

    // ------------------------------------------------------------------------------------------
    // Panel
    // ------------------------------------------------------------------------------------------
    const hardest = [...cols].sort((a, b) => blend.recall[a] - blend.recall[b]).slice(0, 3);
    const ak = data.agreement.keys;
    const am = data.agreement.matrix;
    const si = ak.indexOf('svm');
    const svmAgree = am[si].filter((_, j) => j !== si);
    const svmMean = svmAgree.reduce((a, b) => a + b, 0) / svmAgree.length;
    const pairs = [];
    for (let a = 0; a < ak.length; a++) for (let b = a + 1; b < ak.length; b++) if (a !== si && b !== si) pairs.push({ a, b, v: am[a][b] });
    pairs.sort((p, q) => p.v - q.v);
    const shortOf = (key) => MEMBERS.find((m) => m.key === key).short;
    const nAbove = diffBest.filter((d) => d > 1e-9).length;
    const nEqual = diffBest.filter((d) => Math.abs(d) <= 1e-9).length;
    const nBelow = K - nAbove - nEqual;
    let cGain = 0;
    let cLoss = 0;
    diffBest.forEach((d, c) => { if (d > diffBest[cGain]) cGain = c; if (d < diffBest[cLoss]) cLoss = c; });
    const svmBest = cols.filter((li, c) => bestOf[c].all.includes(0)).length;

    const swatchLegend = (items, round) => `<ul class="legend">${items.map((i) => `<li><i style="background:${i.color}${round ? ';border-radius:50%' : ''}"></i>${esc(i.label)}</li>`).join('')}</ul>`;
    const body = `
      <div class="btn-row" role="group" aria-label="Focus one row">
        ${rows.map((row, r) => `<button type="button" class="panel-btn" data-focus="${r}" aria-pressed="false">${esc(row.short)}</button>`).join('')}
        <button type="button" class="panel-btn" data-focus="-1" aria-pressed="true">All rows</button>
      </div>
      <div class="btn-row"><button type="button" class="panel-btn" data-sort aria-pressed="false">Sort columns by blend recall</button></div>
      <p class="muted" style="margin:0 0 2px">Rows (marker blocks)</p>
      ${legend(rows.map((row) => ({ label: row.short, color: row.color })))}
      <p class="muted" style="margin:0 0 2px">Families (round dots beside the model names)</p>
      ${swatchLegend(FAMILY_ORDER.map((f) => ({ label: FAMILY_NAMES[f], color: FAMILY_COLORS[f] })), true)}
      <p class="muted" style="margin:0 0 2px">Bar colour and height: recall</p>
      <div aria-hidden="true" style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);margin-bottom:8px"><span>0</span><span style="flex:1;height:10px;border-radius:3px;background:linear-gradient(90deg,${SEQ.join(',')})"></span><span>1</span></div>
      <h3>The hardest models</h3>
      <p>For the base blend the hardest are ${hardest.map((li) => { const cw = confusedWith(li); return `<strong>${esc(labels[li])}</strong> (${fmt(blend.recall[li], 3)}; most often called ${esc(labels[cw.j])}, ${cw.n} times)`; }).join(', ')}. The two GLM models are mostly mistaken for each other and for claude-fable-5, which is why chapter 5 scores the most GLM-like passages under GLM-5.3 itself.</p>
      <h3>Where the judges disagree</h3>
      <p>The SVM picks the same model as each other judge on only ${(100 * Math.min(...svmAgree)).toFixed(0)}-${(100 * Math.max(...svmAgree)).toFixed(0)}% of passages (mean ${(100 * svmMean).toFixed(0)}%); the four neural judges agree with each other on ${(100 * pairs[0].v).toFixed(0)}-${(100 * pairs[pairs.length - 1].v).toFixed(0)}%, most of all ${esc(shortOf(ak[pairs[pairs.length - 1].a]))} and ${esc(shortOf(ak[pairs[pairs.length - 1].b]))}. The SVM is the weakest judge alone (${fmt(rows[0].ba, 3)}) and ${svmBest ? `the best one on only ${svmBest} of 18 models` : 'the best one on none of the 18 models'}, but it reads different evidence, and different errors are what a blend can cancel.</p>
      <h3>The blend against its best judge</h3>
      <p>The collar on each back-row bar marks the best single judge for that model, in its colour; where the blend falls short of it, a thin stem rises from the bar to the collar. The blend clears it on <strong>${nAbove} of 18</strong> models${nEqual ? `, ties on ${nEqual}` : ''} and falls below it on ${nBelow}. The biggest lift is on ${esc(labels[cols[cGain]])} (${signed(diffBest[cGain], 3)}); the biggest shortfall on ${esc(labels[cols[cLoss]])} (${signed(diffBest[cLoss], 3)}).</p>
      <p class="muted">Every row is without prompt groups, so the two experts use their plain heads only. Hover a bar for its numbers; click a bar or a row marker to focus that row.</p>
      <p class="src">Sources: data.js: members[*].recall and base_blend.plain (recall, confusion, ba; no prompt groups), recomputed out of fold by gui3d/build_data.py with V18's weights and temperatures; agreement (same top pick, all ${data.n.toLocaleString('en')} passages); support.</p>`;

    const panel = {
      lede: `<p>Each bar is one judge's <strong>recall</strong> on one model: the share of that model's passages it names correctly, out of fold. The back row is the base blend before the GLM stage. Balanced accuracy is the mean of a row.</p>`,
      stats: [
        { label: 'hardest for the blend', value: fmt(blend.recall[hardest[0]], 3), note: labels[hardest[0]] },
        { label: 'SVM agrees with the rest', value: `${(100 * svmMean).toFixed(0)}%`, note: 'of passages, same pick' },
        { label: 'blend beats every judge', value: `${nAbove} / 18`, note: 'models' },
        { label: 'base blend', value: fmt(blend.ba, 4), note: 'balanced accuracy, no prompt groups' },
      ],
      body,
      table: table('Recall out of fold per model (judges: SVM, Qwen3-14B, ModernBERT, Q-Emb-8B, WeMM-4B; Blend = base blend before the GLM stage)', ['Model', 'SVM', '14B', 'MB', 'Q8', 'W4', 'Blend'], [
        ...cols.map((li) => [labels[li], ...rows.map((row) => fmt(row.recall[li], 3))]),
        ['Balanced accuracy', ...rows.map((row) => fmt(row.ba, 3))],
      ]),
    };

    // where the scene and its labels reach, for fitView (label sizes in px, measured at 1600 x 900)
    const anchors = [
      [xLeft, 0, zFront, 0, 0, 0, 0],
      [xLeft, H, zFront, 0, 0, 0, 0],
      [halfW + BW / 2, 0, zFront, 0, 0, 0, 0],
      [halfW + BW / 2, H, zFront, 0, 0, 0, 0],
      [halfW + BW / 2, H, zBack, 0, 0, 0, 0],
      [gridX0 - 0.4, H, zWall, 50, 0, 8, 8],
      ...rows.map((row, r) => [xLeft - 2.7, 0.65, zRow[r], 128, 0, 9, 9]),
      ...cols.map((li, c) => {
        const w = 14 + 5.6 * labels[li].length; // rotated -LABEL_DEG degrees about its right end
        const a = (LABEL_DEG * Math.PI) / 180;
        return [famX[c] + 0.5, 0, zFront + 0.9, Math.cos(a) * w, 4, 0, Math.sin(a) * w + 8];
      }),
      ...famHeaders.map((l) => [l.position.x, l.position.y, l.position.z, 28, 28, 10, 0]),
    ];

    const GROW_ROW = 0.09;
    const GROW_COL = 0.02;
    const GROW_DUR = 0.7;
    const GROW_END = GROW_ROW * (R - 1) + GROW_COL * (K - 1) + GROW_DUR;

    return {
      group,
      // a getter: the shell reads it on each arrival, so the framing follows the window's shape
      get view() { return fitView([-7.5, 59, 34], [-7.5, 3, -1], anchors); },
      panel,
      mount(el) {
        panelEl = el;
        el.querySelectorAll('[data-focus]').forEach((b) => b.addEventListener('click', () => setFocus(Number(b.dataset.focus))));
        el.querySelector('[data-sort]')?.addEventListener('click', () => setSorted(!sorted));
        syncButtons();
      },
      enter() {
        // hold the bars flat while the camera flies in; arrive() starts the grow
        if (ctx.reducedMotion) return;
        growing = false;
        grow.fill(0);
        writeAll();
        placeOutline();
      },
      arrive() {
        if (ctx.reducedMotion) return;
        growing = true;
        growT0 = -1;
      },
      exit() {
        hoverId = -1;
        outline.visible = false;
      },
      update(t, dt) {
        const snap = ctx.reducedMotion || dt === 0;
        // grow on arrival
        let matricesDirty = false;
        if (growing) {
          if (growT0 < 0) growT0 = t;
          const e = t - growT0;
          for (let r = 0; r < R; r++) {
            for (let c = 0; c < K; c++) grow[r * K + c] = ease.outCubic(clamp01((e - r * GROW_ROW - c * GROW_COL) / GROW_DUR));
          }
          if (e >= GROW_END) { grow.fill(1); growing = false; }
          matricesDirty = true;
        }
        // slide columns between the family layout and the sorted one
        if (layoutDirty) {
          let moving = false;
          for (let c = 0; c < K; c++) {
            const target = sorted ? sortX[c] : famX[c];
            const x = snap ? target : damp(colX[c], target, 5, dt);
            colX[c] = Math.abs(x - target) < 0.005 ? target : x;
            if (colX[c] !== target) moving = true;
            colLabels[c].position.x = colX[c] + 0.5;
            writeCollar(c);
          }
          collars.instanceMatrix.needsUpdate = true;
          stems.instanceMatrix.needsUpdate = true;
          matricesDirty = true;
          if (!moving) layoutDirty = false;
        }
        if (matricesDirty) { writeAll(); placeOutline(); }
        // family headers fade out while the columns are sorted
        const ft = sorted ? 1 : 0;
        if (famFade !== ft) {
          famFade = snap ? ft : damp(famFade, ft, 6, dt);
          if (Math.abs(famFade - ft) < 0.01) famFade = ft;
          famHeaders.forEach((l) => { l.userData.inner.style.opacity = String(1 - famFade); l.visible = famFade < 0.99; });
          ruleMats.forEach((m) => { m.opacity = 0.9 * (1 - famFade); });
          famRules.forEach((m) => { m.visible = famFade < 0.99; });
        }
        // dim every row but the focused one
        let colorsDirty = false;
        for (let r = 0; r < R; r++) {
          const target = focus >= 0 && r !== focus ? 1 : 0;
          if (dim[r] === target) continue;
          dim[r] = snap ? target : damp(dim[r], target, 8, dt);
          if (Math.abs(dim[r] - target) < 0.01) dim[r] = target;
          colorsDirty = true;
          rowLabels[r].userData.inner.style.opacity = String(1 - 0.65 * dim[r]);
          if (r === BLEND_ROW) collarMat.opacity = 1 - 0.85 * dim[r];
        }
        if (colorsDirty) {
          for (let id = 0; id < R * K; id++) {
            const r = Math.floor(id / K);
            tmpC.copy(baseColor[id]).lerp(bgC, DIM * dim[r]);
            bars.setColorAt(id, tmpC);
          }
          bars.instanceColor.needsUpdate = true;
        }
      },
    };
  },
};
