// Chapter 5: the GLM gate. A stream of passage dots (270, each about 10 of the 2,699) runs along the
// floor. At the gate, the 30% with the highest GLM probability mass climb a ramp into two likelihood
// engines (GLM-5.3-Flash, then GLM-5.3, token strips of at most 512 tokens), a fan of 115 PB-115
// features and a two-block head, then rejoin the stream; the other 70% pass underneath unchanged.
// Two gauges compare recall on the two GLM labels before the gate (base blend, recomputed) and after
// it (phase-1 report); they are different runs and are labelled so.
// Numbers: data.js (glm_stage from reports/phase1_pb115_sinkhorn.json; base_blend recomputed by
// build_data.py) and README.md (history, timing, drift). Token colours and bar lengths are illustrative.
import * as THREE from 'three';
import {
  BLEND_COLOR, GLM_COLOR, INK, UNIT_BOX, bar, clamp01, damp, ease, esc, flat, fmt, glowTexture,
  legend, lerp, line, mat, mulberry32, seqColor, slab, table, tip, tube,
} from '../kit.js';

const FY = 1.2; // floor lane: the 70% that bypass
const LY = 11; // raised lane: the 30% scored under GLM
const GATE_X = -25;
const E1_X = -11; // GLM-5.3-Flash engine (runs first)
const E2_X = -2.5; // GLM-5.3 engine
const ENG_L = 7;
const FAN_X = 9;
const HA_X = 18.5; // 3-way RBF-SVC block
const HB_X = 23; // 18-class LR block
const MERGE_X = 27;
const N_DOTS = 270; // each dot stands for about 10 of the 2,699 passages
const N_CELLS = 36; // token cells drawn per engine
const SEG = 60; // gauge segments over a half circle
const H_PER_W = 4; // head block height per unit of weight
const GAUGE_Y = 26.5; // the before/after gauges hang above the pipeline, between the engines and the fan
const GAUGE_Z = -6;
const G1_X = -9;
const G2_X = 5;
const CLOCK = new THREE.Vector3(-29, 18, -4);

const swatch = (hex) => `<span style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:${hex}"></span>`;

export default {
  kicker: 'The GLM gate',
  title: 'GLM-5.3 reads the passages that look like its own',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const G = data.glm_stage;
    const L = data.labels;
    const i53 = L.indexOf('glm-5.3');
    const iFl = L.indexOf('glm-5.3-flash');
    const iFable = L.indexOf('claude-fable-5');
    const base = data.base_blend.plain;
    const before53 = base.recall[i53];
    const beforeFl = base.recall[iFl];
    const beforeMean = (before53 + beforeFl) / 2;
    const after = G.glm_recall;
    const conf = base.confusion;
    const coverN = Math.round(G.cover * data.n);
    const state = { late: false };
    const view = { position: [1, 32, 78], target: [1, 16, 0] };
    const dummy = new THREE.Object3D();
    const v3 = (a) => new THREE.Vector3(...a);
    const hitMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });

    // ---------------------------------------------------------------------------------------
    // Paths: the floor lane and the raised GLM lane
    // ---------------------------------------------------------------------------------------
    const bypassCurve = new THREE.CatmullRomCurve3([[-40, FY, 0], [-20, FY, 0], [0, FY, 0], [20, FY, 0], [40, FY, 0]].map(v3));
    const raisedPts = [
      [-40, FY, 0], [-31, FY, 0], [-26.5, FY, 0], [-24, 2.8, 0], [-21.3, 6.6, 0], [-18.6, 10.1, 0],
      [-16, LY, 0], [-8, LY, 0], [0, LY, 0], [FAN_X, LY, 0], [17, LY, 0], [MERGE_X, LY, 0],
      [29.4, 9.6, 0], [31.9, 6, 0], [34, 2.6, 0], [36, FY, 0], [40, FY, 0],
    ];
    const raisedCurve = new THREE.CatmullRomCurve3(raisedPts.map(v3));
    const floorTube = tube(bypassCurve.points, 0.55, INK.ink2, { opacity: 0.14, glow: 0.2, segments: 120 });
    group.add(floorTube.mesh);
    const rampTube = tube(raisedPts.slice(2, -1), 0.42, GLM_COLOR, { opacity: 0.22, glow: 0.35, segments: 220 });
    group.add(rampTube.mesh);

    // ---------------------------------------------------------------------------------------
    // Passage dots: one Points cloud, 30% routed up the ramp
    // ---------------------------------------------------------------------------------------
    const rand = mulberry32(5);
    const u0 = new Float32Array(N_DOTS);
    const jy = new Float32Array(N_DOTS);
    const jz = new Float32Array(N_DOTS);
    const diverted = new Uint8Array(N_DOTS);
    for (let i = 0; i < N_DOTS; i++) {
      u0[i] = rand();
      jy[i] = (rand() - 0.5) * 0.7;
      jz[i] = (rand() - 0.5) * 0.9;
      diverted[i] = i % 10 < 3 ? 1 : 0; // 30%
    }
    const dotPos = new Float32Array(N_DOTS * 3);
    const dotCol = new Float32Array(N_DOTS * 3);
    const dotGeo = new THREE.BufferGeometry();
    dotGeo.setAttribute('position', new THREE.BufferAttribute(dotPos, 3));
    dotGeo.setAttribute('color', new THREE.BufferAttribute(dotCol, 3));
    dotGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 6, 0), 60);
    const dots = new THREE.Points(dotGeo, new THREE.PointsMaterial({
      map: glowTexture(), vertexColors: true, size: 1.25, sizeAttenuation: true, transparent: true, opacity: 0.95,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    dots.frustumCulled = false;
    group.add(dots);
    const cInk = new THREE.Color(BLEND_COLOR);
    const cGlm = new THREE.Color(GLM_COLOR);
    const lenB = bypassCurve.getLength();
    const lenR = raisedCurve.getLength();
    const SPEED = 4.5; // world units per second
    const pA = new THREE.Vector3();
    const pB = new THREE.Vector3();
    let late = 0; // 0: the GLM stage runs, 1: it is late and everything bypasses
    function placeDots(t) {
      for (let i = 0; i < N_DOTS; i++) {
        bypassCurve.getPointAt((u0[i] + (t * SPEED) / lenB) % 1, pA);
        let k = 0;
        if (diverted[i]) {
          raisedCurve.getPointAt((u0[i] + (t * SPEED) / lenR) % 1, pB);
          pA.lerp(pB, 1 - late);
          // violet while inside the GLM stage, a faint tint after rejoining, ink before the gate
          const x = pA.x;
          k = x < GATE_X ? 0 : x < 36 ? 1 : 0.35;
          k *= 1 - late;
        }
        dotPos[i * 3] = pA.x;
        dotPos[i * 3 + 1] = pA.y + jy[i];
        dotPos[i * 3 + 2] = pA.z + jz[i];
        const dim = diverted[i] ? 1 : 0.78;
        dotCol[i * 3] = lerp(cInk.r, cGlm.r, k) * dim;
        dotCol[i * 3 + 1] = lerp(cInk.g, cGlm.g, k) * dim;
        dotCol[i * 3 + 2] = lerp(cInk.b, cGlm.b, k) * dim;
      }
      dotGeo.attributes.position.needsUpdate = true;
      dotGeo.attributes.color.needsUpdate = true;
    }
    // The dots carry the lanes' tooltips (the lane tubes around them are not pickable, so a hover
    // on the stream reaches a dot).
    const coverPct = Math.round(100 * G.cover);
    ctx.pickable(dots, {
      tip: (hit) => {
        const d = diverted[hit.index];
        if (d && !state.late) {
          return tip('Passages (one dot ≈ 10)', [
            ['lane', `GLM lane: the top ${coverPct}% by GLM mass`],
            ['scored under', 'GLM-5.3-Flash, then GLM-5.3'],
            ['blend output', 'updated by the head, then rejoins'],
          ]);
        }
        return tip('Passages (one dot ≈ 10)', [
          ['lane', d ? 'floor: selected, but the GLM stage is late' : `floor: the other ${100 - coverPct}%`],
          ['GLM mass', d ? `top ${coverPct}%` : 'below the cut'],
          ['blend output', 'unchanged'],
        ]);
      },
    });
    const inLab = ctx.label(`${data.n.toLocaleString('en')} passages from the blend`, { cls: 'small' });
    inLab.center.set(0, 1);
    inLab.position.set(-40, FY + 1.4, 0);
    group.add(inLab);
    const outLab = ctx.label('to the verdict →', { cls: 'small' });
    outLab.center.set(1, 1);
    outLab.position.set(40, FY + 1.4, 0);
    group.add(outLab);
    const byLab = ctx.label(`${Math.round(100 * (1 - G.cover))}% bypass, unchanged`, { cls: 'small muted' });
    byLab.center.set(0.5, 1);
    byLab.position.set(-12, FY + 1.5, 0);
    group.add(byLab);
    const upLab = ctx.label(`${Math.round(100 * G.cover)}% scored`, { cls: 'small' });
    upLab.center.set(0, 0.5);
    upLab.position.set(-19.8, 6.2, 0);
    group.add(upLab);

    // ---------------------------------------------------------------------------------------
    // The gate
    // ---------------------------------------------------------------------------------------
    const gate = new THREE.Group();
    gate.position.set(GATE_X, 0, 0);
    group.add(gate);
    const posts = [-3.6, 3.6].map((z) => {
      const p = slab(0.9, 8.4, 0.9, GLM_COLOR, { glow: 0.3, radius: 0.2 });
      p.position.set(0, 0, z);
      gate.add(p);
      return p;
    });
    const lintel = bar(0.9, 0.6, 8.1, GLM_COLOR, { glow: 0.3 });
    lintel.position.set(0, 8.4, 0);
    gate.add(lintel);
    const scan = new THREE.Mesh(new THREE.PlaneGeometry(7.2, 8.4), flat(GLM_COLOR, { opacity: 0.09 }));
    scan.material.side = THREE.DoubleSide;
    scan.rotation.y = Math.PI / 2;
    scan.position.y = 4.2;
    gate.add(scan);
    const gateLab = ctx.label(`Gate · top ${Math.round(100 * G.cover)}% by GLM mass`, { cls: 'box' });
    gateLab.center.set(0.5, 1);
    gateLab.position.set(GATE_X, 9.5, 0);
    group.add(gateLab);
    const gateTip = () => tip('The gate', [
      ['GLM mass', 'p(glm-5.3) + p(glm-5.3-flash)'],
      ['selected', `top ${Math.round(100 * G.cover)}% of passages`],
      ['on train.csv', `about ${coverN.toLocaleString('en')} of ${data.n.toLocaleString('en')}`],
      ['OOF cut (recomputed)', `GLM mass ≥ ${fmt(base.glm_mass_cut_30, 3)}`],
      ['click', 'details'],
    ]);
    const gateHover = (hit) => { for (const p of posts) p.material.emissiveIntensity = hit ? 0.7 : 0.3; };
    for (const o of [scan, ...posts, lintel]) ctx.pickable(o, { tip: gateTip, onHover: gateHover, onClick: () => showDetail('gate') });

    // ---------------------------------------------------------------------------------------
    // The two likelihood engines and their token strips
    // ---------------------------------------------------------------------------------------
    const shellGeo = new THREE.BoxGeometry(ENG_L, 4.6, 4.6);
    const edgeGeo = new THREE.EdgesGeometry(shellGeo);
    const spokeGeo = new THREE.BoxGeometry(0.08, 3.5, 0.24);
    const edgeMat = new THREE.LineBasicMaterial({ color: GLM_COLOR, transparent: true, opacity: 0.75 });
    const cellHits = [];
    function engine(cx, name, key) {
      const g = new THREE.Group();
      g.position.set(cx, LY, 0);
      group.add(g);
      const shell = new THREE.Mesh(shellGeo, mat(GLM_COLOR, { glow: 0.25, opacity: 0.14 }));
      // The token strip sits inside the shell: a ray that reaches a token cell skips the shell, so
      // the strip keeps its own tooltip (picking only, never per frame).
      shell.raycast = (raycaster, intersects) => {
        cellHits.length = 0;
        cells.raycast(raycaster, cellHits);
        if (cellHits.length === 0) THREE.Mesh.prototype.raycast.call(shell, raycaster, intersects);
      };
      g.add(shell);
      g.add(new THREE.LineSegments(edgeGeo, edgeMat));
      const turbine = new THREE.Mesh(new THREE.TorusGeometry(1.9, 0.16, 8, 48), mat(GLM_COLOR, { glow: 0.65 }));
      turbine.rotation.y = Math.PI / 2;
      turbine.position.x = -ENG_L / 2;
      g.add(turbine);
      const spokes = new THREE.Group();
      spokes.position.x = -ENG_L / 2;
      const spokeMat = mat(GLM_COLOR, { glow: 0.45 });
      for (let k = 0; k < 6; k++) {
        const s = new THREE.Mesh(spokeGeo, spokeMat);
        s.rotation.x = (k * Math.PI) / 6;
        spokes.add(s);
      }
      g.add(spokes);
      const lab = ctx.label(esc(name), { cls: 'box' });
      lab.center.set(0.5, 1);
      lab.position.set(cx, LY + 2.7, 0);
      group.add(lab);
      ctx.pickable(shell, {
        tip: () => tip(name, key === 'glm53'
          ? [['scores', 'every token of the passage'], ['tokens', `full passage, capped at ${G.max_tokens}`], ['batch drift', 'per-token log-probs ~0.2 nats'], ['simulated cost', 'at most ~0.002 BA'], ['click', 'details']]
          : [['scores', 'every token of the passage'], ['tokens', `full passage, capped at ${G.max_tokens}`], ['batch drift', 'none measured'], ['click', 'details']]),
        onHover: (hit) => { shell.material.opacity = hit ? 0.3 : 0.14; turbine.material.emissiveIntensity = hit ? 0.95 : 0.65; },
        onClick: () => showDetail('engines'),
      });
      return { g, shell, turbine, spokes };
    }
    const engines = [engine(E1_X, 'GLM-5.3-Flash', 'flash'), engine(E2_X, 'GLM-5.3', 'glm53')];
    const capLab = ctx.label(`≤ ${G.max_tokens} tokens a passage, after the user-turn prefix`, { cls: 'small muted' });
    capLab.center.set(0.5, 0);
    capLab.position.set((E1_X + E2_X) / 2, LY - 2.7, 2.3);
    group.add(capLab);

    const cells = new THREE.InstancedMesh(new THREE.BoxGeometry(0.15, 0.6, 1.5), flat('#ffffff'), 2 * N_CELLS);
    const cellRand = mulberry32(13);
    for (let i = 0; i < 2 * N_CELLS; i++) cells.setColorAt(i, seqColor(0.15 + 0.85 * cellRand()));
    cells.instanceColor.needsUpdate = true;
    cells.frustumCulled = false;
    group.add(cells);
    const STRIP = ENG_L - 0.5;
    const CELL_SP = STRIP / N_CELLS;
    function placeCells(t) {
      const off = (t * 0.9) % STRIP;
      for (let e = 0; e < 2; e++) {
        const cx = e === 0 ? E1_X : E2_X;
        for (let i = 0; i < N_CELLS; i++) {
          const x = cx - STRIP / 2 + ((i * CELL_SP + off) % STRIP);
          // GLM-5.3's cells wobble: its scores move with the passages that share a batch
          const wob = e === 1 && !ctx.reducedMotion ? 0.16 * Math.sin(t * 6 + i * 1.7) : 0;
          dummy.position.set(x, LY - 1.45 + wob, 0);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          cells.setMatrixAt(e * N_CELLS + i, dummy.matrix);
        }
      }
      cells.instanceMatrix.needsUpdate = true;
    }
    placeCells(0);
    cells.computeBoundingSphere();
    ctx.pickable(cells, {
      tip: (hit) => tip(hit.instanceId >= N_CELLS ? 'GLM-5.3 token strip' : 'GLM-5.3-Flash token strip', [
        ['one cell', 'one token (illustration)'],
        ['shade', 'its log-prob (illustrative)'],
        ['per passage', `at most ${G.max_tokens} tokens`],
        ...(hit.instanceId >= N_CELLS ? [['wobble', 'batch drift (see panel)']] : []),
      ]),
    });

    // ---------------------------------------------------------------------------------------
    // PB-115: a fan of 115 feature bars (54 likelihood on top, 61 token-aligned below)
    // ---------------------------------------------------------------------------------------
    const N_LIK = 54;
    const N_TOK = G.features - N_LIK;
    const fan = new THREE.InstancedMesh(UNIT_BOX, flat('#ffffff', { opacity: 0.99 }), G.features);
    const fanTheta = new Float32Array(G.features);
    const fanLen = new Float32Array(G.features);
    const fanRand = mulberry32(21);
    for (let i = 0; i < G.features; i++) {
      const top = i < N_LIK;
      const f = top ? i / (N_LIK - 1) : (i - N_LIK) / (N_TOK - 1);
      const deg = top ? 164 - 148 * f : 196 + 148 * f;
      fanTheta[i] = (deg * Math.PI) / 180;
      fanLen[i] = 1.6 + 3.4 * fanRand();
      fan.setColorAt(i, cGlm);
    }
    const FAN_R0 = 1.4;
    function placeFan(t) {
      for (let i = 0; i < G.features; i++) {
        const th = fanTheta[i];
        const breathe = ctx.reducedMotion ? 1 : 1 + 0.07 * Math.sin(t * 1.6 + i * 0.37);
        dummy.position.set(FAN_X + Math.cos(th) * FAN_R0, LY + Math.sin(th) * FAN_R0, 0);
        dummy.rotation.set(0, 0, th - Math.PI / 2);
        dummy.scale.set(0.13, fanLen[i] * breathe, 0.13);
        dummy.updateMatrix();
        fan.setMatrixAt(i, dummy.matrix);
      }
      fan.instanceMatrix.needsUpdate = true;
    }
    placeFan(0);
    fan.computeBoundingSphere();
    group.add(fan);
    const hub = new THREE.Mesh(new THREE.SphereGeometry(0.95, 24, 16), mat(GLM_COLOR, { glow: 0.6 }));
    hub.position.set(FAN_X, LY, 0);
    group.add(hub);
    const fanLab = ctx.label(`PB-115 · ${G.features} features<br><span class="muted">↑ ${N_LIK} likelihood · ↓ ${N_TOK} token-aligned</span>`, { cls: 'box' });
    fanLab.center.set(0.5, 1);
    fanLab.position.set(FAN_X, LY + 7.2, 0);
    group.add(fanLab);
    let fanHover = -1;
    const cWhite = new THREE.Color(INK.ink);
    ctx.pickable(fan, {
      tip: (hit) => {
        const i = hit.instanceId;
        return i < N_LIK
          ? tip(`Feature ${i + 1} of ${G.features}`, [['group', `likelihood, ${N_LIK} features`], ['per model', 'log-prob, entropy, rank stats'], ['between models', 'Flash − GLM-5.3 differences'], ['bar length', 'illustrative']])
          : tip(`Feature ${i + 1} of ${G.features}`, [['group', `token-aligned, ${N_TOK} features`], ['from', 'both models’ per-token scores'], ['source', 'lumibee, token_features.py'], ['bar length', 'illustrative']]);
      },
      onHover: (hit) => {
        if (fanHover >= 0) fan.setColorAt(fanHover, cGlm);
        fanHover = hit ? hit.instanceId : -1;
        if (fanHover >= 0) fan.setColorAt(fanHover, cWhite);
        fan.instanceColor.needsUpdate = true;
      },
      onClick: () => showDetail('features'),
    });

    // ---------------------------------------------------------------------------------------
    // The hybrid head: block height ∝ weight, then the merge back into the blend
    // ---------------------------------------------------------------------------------------
    const hA = H_PER_W * G.glm_weight;
    const hB = H_PER_W * G.glm_w18;
    const blockA = slab(3.2, hA, 3.2, GLM_COLOR, { glow: 0.3, radius: 0.35, opacity: 0.85 });
    blockA.position.set(HA_X, LY - hA / 2, 0);
    group.add(blockA);
    const blockB = slab(3.2, hB, 3.2, GLM_COLOR, { glow: 0.3, radius: 0.35, opacity: 0.85 });
    blockB.position.set(HB_X, LY - hB / 2, 0);
    group.add(blockB);
    const labA = ctx.label(`3-way RBF-SVC × ${G.glm_weight}`, { cls: 'box num' });
    labA.center.set(0.5, 1);
    labA.position.set(HA_X, LY + hA / 2 + 0.5, 0);
    group.add(labA);
    const labB = ctx.label(`18-class LR × ${G.glm_w18}`, { cls: 'box num' });
    labB.center.set(0.5, 0);
    labB.position.set(HB_X, LY - hB / 2 - 0.5, 0);
    group.add(labB);
    ctx.pickable(blockA, {
      tip: () => tip('3-way RBF-SVC head', [['classes', 'other · glm-5.3 · glm-5.3-flash'], ['C', String(G.glm_c)], ['adds', `${G.glm_weight} × log-likelihood ratio`], ['16 other labels', 'same shift: odds kept'], ['click', 'the formula']]),
      onHover: (hit) => { blockA.material.emissiveIntensity = hit ? 0.7 : 0.3; },
      onClick: () => showDetail('head'),
    });
    ctx.pickable(blockB, {
      tip: () => tip('18-class logistic regression', [['C', String(G.glm_c18)], ['adds', `${G.glm_w18} × log p₁₈`], ['role', 'small label-specific term'], ['click', 'the formula']]),
      onHover: (hit) => { blockB.material.emissiveIntensity = hit ? 0.7 : 0.3; },
      onClick: () => showDetail('head'),
    });
    const merge = new THREE.Mesh(new THREE.SphereGeometry(0.85, 24, 16), mat(BLEND_COLOR, { glow: 0.6 }));
    merge.position.set(MERGE_X, LY, 0);
    group.add(merge);
    const mergeLab = ctx.label('ls(logp + Δ)', { cls: 'small num' });
    mergeLab.center.set(0, 1);
    mergeLab.position.set(MERGE_X + 0.7, LY + 1, 0);
    group.add(mergeLab);
    ctx.pickable(merge, {
      tip: () => tip('Back into the blend', [['update', 'logp ← ls(logp + Δ)'], ['applies to', 'the scored 30% only'], ['Sinkhorn', 'off (0.0)']]),
      onClick: () => showDetail('head'),
    });

    // ---------------------------------------------------------------------------------------
    // Deadline guard: a 9-hour clock with the 8.5 h stop, and the last pre-GLM submission file
    // ---------------------------------------------------------------------------------------
    const clock = new THREE.Group();
    clock.position.copy(CLOCK);
    group.add(clock);
    const CLOCK_SEG = 54; // 6 per hour over 9 hours
    const clockSegs = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), flat('#ffffff'), CLOCK_SEG);
    const cMuted = new THREE.Color(INK.muted);
    for (let i = 0; i < CLOCK_SEG; i++) {
      const a = Math.PI / 2 - (2 * Math.PI * (i + 0.5)) / CLOCK_SEG;
      dummy.position.set(Math.cos(a) * 2.3, Math.sin(a) * 2.3, 0);
      dummy.rotation.set(0, 0, a);
      dummy.scale.set(0.5, 0.18, 0.15);
      dummy.updateMatrix();
      clockSegs.setMatrixAt(i, dummy.matrix);
      clockSegs.setColorAt(i, (i + 0.5) / CLOCK_SEG * 9 < 8.5 ? cGlm : cMuted);
    }
    clock.add(clockSegs);
    const handA = Math.PI / 2 - (2 * Math.PI * 8.5) / 9;
    const hand = new THREE.Mesh(UNIT_BOX, flat(INK.ink));
    hand.rotation.z = handA - Math.PI / 2;
    hand.scale.set(0.12, 2.0, 0.12);
    clock.add(hand);
    const clockFace = new THREE.Mesh(new THREE.CircleGeometry(2.6, 48), hitMat);
    clock.add(clockFace);
    const clockLab = ctx.label('stops new GLM work at 8.5 h', { cls: 'small' });
    clockLab.center.set(0.5, 0);
    clockLab.position.set(CLOCK.x, CLOCK.y - 2.9, CLOCK.z);
    group.add(clockLab);
    ctx.pickable(clockFace, {
      tip: () => tip('The 8.5 h guard', [['Kaggle limit', '9 h'], ['DEADLINE_S', '8.5 h: no new GLM work after'], ['cost', '~25 min + ~5 s a passage'], ['click', 'details']]),
      onClick: () => showDetail('deadline'),
    });

    const chip = slab(3.4, 0.22, 2.3, INK.ink, { glow: 0.2, radius: 0.25 });
    chip.position.set(-29, 0.02, 7.5);
    group.add(chip);
    group.add(line([[-29, FY - 0.3, 0.6], [-29, 0.3, 6.3]], INK.muted, { opacity: 0.7, dashed: true }));
    const chipLab = ctx.label('submission without the GLM stage, written before it', { cls: 'small' });
    chipLab.center.set(0.5, 0);
    chipLab.position.set(-29, 0.3, 10.2);
    group.add(chipLab);
    ctx.pickable(chip, {
      tip: () => tip('submission.parquet (before the GLM stage)', [['written', 'after the base blend, rewritten after each expert'], ['holds', 'the blend with the Q-Emb-8B and WeMM-4B experts (any that ran)'], ['replaced', 'only if the GLM stage returns scores'], ['now', state.late ? 'this file is the submission' : 'overwritten with the GLM update']]),
      onHover: (hit) => { chip.userData.hovered = !!hit; chip.material.emissiveIntensity = hit ? 0.7 : 0.2 + 0.4 * late; },
      onClick: () => showDetail('deadline'),
    });

    // ---------------------------------------------------------------------------------------
    // Gauges: recall on the two GLM labels, before the gate and after it
    // ---------------------------------------------------------------------------------------
    const segGeo = new THREE.BoxGeometry(1, 1, 1);
    const trackMat = flat(INK.axis);
    function arc(parent, rIn, rOut, hex, n) {
      const m = new THREE.InstancedMesh(segGeo, hex ? flat(hex, { opacity: 0.99 }) : trackMat, SEG);
      const r = (rIn + rOut) / 2;
      for (let i = 0; i < SEG; i++) {
        const a = Math.PI - ((i + 0.5) * Math.PI) / SEG;
        dummy.position.set(Math.cos(a) * r, Math.sin(a) * r, 0);
        dummy.rotation.set(0, 0, a);
        dummy.scale.set(rOut - rIn, ((r * Math.PI) / SEG) * 0.7, 0.2);
        dummy.updateMatrix();
        m.setMatrixAt(i, dummy.matrix);
      }
      m.computeBoundingSphere();
      m.count = n;
      parent.add(m);
      return m;
    }
    function needle(parent, value, rIn, rOut) {
      const a = Math.PI * (1 - value);
      const nd = new THREE.Mesh(UNIT_BOX, flat(INK.ink));
      nd.position.set(Math.cos(a) * (rIn - 0.25), Math.sin(a) * (rIn - 0.25), 0.12);
      nd.rotation.z = a - Math.PI / 2;
      nd.scale.set(0.09, rOut - rIn + 0.5, 0.09);
      parent.add(nd);
      return nd;
    }
    const facing = (g) => {
      const dx = view.position[0] - g.position.x;
      const dy = view.position[1] - g.position.y;
      const dz = view.position[2] - g.position.z;
      g.rotation.order = 'YXZ';
      g.rotation.y = Math.atan2(dx, dz);
      g.rotation.x = -Math.atan2(dy, Math.hypot(dx, dz)) * 0.6;
    };
    const g1 = new THREE.Group();
    g1.position.set(G1_X, GAUGE_Y, GAUGE_Z);
    g1.scale.setScalar(1.2);
    facing(g1);
    group.add(g1);
    const g2 = new THREE.Group();
    g2.position.set(G2_X, GAUGE_Y, GAUGE_Z);
    g2.scale.setScalar(1.2);
    facing(g2);
    group.add(g2);
    arc(g1, 2.95, 3.55, null, SEG);
    arc(g1, 2.1, 2.7, null, SEG);
    const fill53 = arc(g1, 2.95, 3.55, BLEND_COLOR, 0);
    const fillFl = arc(g1, 2.1, 2.7, BLEND_COLOR, 0);
    needle(g1, before53, 2.95, 3.55);
    needle(g1, beforeFl, 2.1, 2.7);
    arc(g2, 2.1, 3.55, null, SEG);
    const fillAfter = arc(g2, 2.1, 3.55, GLM_COLOR, 0);
    needle(g2, after, 2.1, 3.55);
    const fillTargets = [[fill53, before53], [fillFl, beforeFl], [fillAfter, after]];

    const gTitle = ctx.label('Recall on the two GLM labels', { cls: 'box' });
    gTitle.center.set(0.5, 1);
    gTitle.position.set((G1_X + G2_X) / 2, GAUGE_Y + 6.2, GAUGE_Z);
    group.add(gTitle);
    const gArrow = ctx.label('→', { cls: 'big' });
    gArrow.position.set((G1_X + G2_X) / 2, GAUGE_Y + 1.2, GAUGE_Z);
    group.add(gArrow);
    const v1 = ctx.label(fmt(beforeMean, 3), { cls: 'big num' });
    v1.center.set(0.5, 1);
    v1.position.set(G1_X, GAUGE_Y + 0.3, GAUGE_Z);
    group.add(v1);
    const v2 = ctx.label(fmt(after, 3), { cls: 'big num' });
    v2.center.set(0.5, 1);
    v2.position.set(G2_X, GAUGE_Y + 0.3, GAUGE_Z);
    group.add(v2);
    // captions hang below each gauge's base line (center y = 0: the anchor is the label's top edge)
    const c1 = ctx.label(`<strong>before the gate</strong> · mean<br>outer glm-5.3 ${fmt(before53, 3)} · inner flash ${fmt(beforeFl, 3)}<br><span class="muted">V18 base blend, recomputed</span>`, { cls: 'small num' });
    c1.center.set(0.5, 0);
    c1.position.set(G1_X, GAUGE_Y - 0.5, GAUGE_Z);
    group.add(c1);
    const c2 = ctx.label('<strong>after the gate</strong> · mean<br>of the two GLM labels<br><span class="muted">phase-1 report (V16 base)</span>', { cls: 'small num' });
    c2.center.set(0.5, 0);
    c2.position.set(G2_X, GAUGE_Y - 0.5, GAUGE_Z);
    group.add(c2);
    const gHit1 = new THREE.Mesh(new THREE.CircleGeometry(3.7, 40, 0, Math.PI), hitMat);
    g1.add(gHit1);
    const gHit2 = new THREE.Mesh(new THREE.CircleGeometry(3.7, 40, 0, Math.PI), hitMat);
    g2.add(gHit2);
    ctx.pickable(gHit1, {
      tip: () => tip('Before the gate (base blend)', [
        ['glm-5.3 recall', fmt(before53, 4)],
        ['glm-5.3-flash recall', fmt(beforeFl, 4)],
        ['mean of the two', fmt(beforeMean, 4)],
        ['measured', 'V18 members, recomputed'],
        ['click', 'how to compare'],
      ]),
      onClick: () => showDetail('gauges'),
    });
    ctx.pickable(gHit2, {
      tip: () => tip('After the gate (hybrid head)', [
        ['mean GLM recall', fmt(after, 3)],
        ['V16 3-way head', fmt(G.v16_glm_recall, 3)],
        ['claude-fable-5 recall', fmt(G.claude_fable_5_recall, 3)],
        ['measured', 'phase-1 run, V16 base blend'],
        ['now', state.late ? 'late: not applied' : 'applied'],
      ]),
      onClick: () => showDetail('gauges'),
    });

    // ---------------------------------------------------------------------------------------
    // Details shown on click
    // ---------------------------------------------------------------------------------------
    const DETAIL = {
      gate: `<h3>${swatch(GLM_COLOR)}The gate</h3>
        <p>For every passage the blend gives a probability to each of the 18 labels. The gate adds the two GLM labels’ probabilities and sends the ${Math.round(100 * G.cover)}% of passages with the highest sum to the likelihood engines, about ${coverN.toLocaleString('en')} of the ${data.n.toLocaleString('en')} train.csv passages. On the recomputed out-of-fold blend that cut falls at a GLM mass of only ${fmt(base.glm_mass_cut_30, 3)}: a passage gets the second opinion even when the blend gives it about a ${Math.round(100 * base.glm_mass_cut_30)}% chance of being GLM. A GLM passage the gate misses cannot be rescued by the stage.</p>
        <p class="src">Source: data.base_blend.plain.glm_mass_cut_30 (recomputed); cover from the V18 notebook.</p>`,
      engines: `<h3>${swatch(GLM_COLOR)}Scoring under the real weights</h3>
        <p>José Padilla’s <code>ntl-segrun</code>, a llama.cpp patch, runs GLM-5.3-Flash, then GLM-5.3, one layer segment at a time on the two T4s and records, for every token, its log-probability, the entropy and the rank. Each selected passage is scored in full, capped at ${G.max_tokens} tokens.</p>
        <p>Before the passage both models see a user turn that asks for one paragraph of about as many words as the passage has, under <code>Reasoning Effort: Low</code> (prvsiyan’s idea). Scored that way, a GLM passage reads like the model’s own answer to that request.</p>
        <p><strong>Batch drift.</strong> GLM-5.3’s sparse attention depends on which passages share a batch: the same passages one batch position later gave per-token log-probs about 0.2 nats apart. Flash does not drift. Simulated on the out-of-fold blend the drift costs at most about 0.002, so it is left as it is.</p>
        <p class="src">Source: README.md; reports/glm_drift_sim.csv.</p>`,
      features: `<h3>${swatch(GLM_COLOR)}PB-115: 115 features a passage</h3>
        <p>lumibee’s PB-115 inputs: ${N_LIK} likelihood features (each model’s log-prob, entropy and rank statistics, plus Flash − GLM-5.3 differences) and ${N_TOK} token-aligned features from the two models’ per-token scores: Flash − GLM-5.3 differences token by token, plus each model’s head and tail of the passage, high- and low-entropy tokens and z-score quantiles. The head is fitted on his train features, <code>lumibee/ntl-prefixb-full-115</code>.</p>
        <p class="src">Bar lengths are illustrative. Source: V18 notebook; name_that_llm/glm_ll/token_features.py.</p>`,
      head: `<h3>${swatch(GLM_COLOR)}The hybrid head</h3>
        <p><code style="display:block;white-space:pre-wrap;line-height:1.55;padding:6px 8px">Δ = ${G.glm_weight} · LLR₃(x) + ${G.glm_w18} · log p₁₈(x)\nLLR₃ = log p_svc(c | x) − log prior(c)\nlogp ← ls(logp + Δ)</code></p>
        <p>The 3-way RBF-SVC (C = ${G.glm_c}) sorts a passage into other / glm-5.3 / glm-5.3-flash. Its log-likelihood ratio gives all 16 non-GLM labels the same shift, so their odds relative to each other are kept. The small 18-class logistic regression (C = ${G.glm_c18}) adds a little label-specific information. Block heights here are proportional to the two weights.</p>
        <p class="src">Source: name_that_llm/glm_member.py (glm_log_delta); settings from data.glm_stage.</p>`,
      deadline: `<h3>${swatch(GLM_COLOR)}The 8.5 h guard</h3>
        <p>Kaggle stops a submission at 9 h. The notebook writes <code>submission.parquet</code> after the base blend and rewrites it after each expert, so before the GLM stage starts it holds the blend with both experts. It then scores as many of the selected passages as fit before <code>DEADLINE_S</code> = 8.5 h (about 25 min to start plus about 5 s a passage). When time is short it scores fewer; if none fit, or the stage fails in the hidden-test rerun, that pre-GLM file is the submission.</p>
        <p class="src">Source: README.md; V18 notebook.</p>`,
      gauges: `<h3>${swatch(GLM_COLOR)}Reading the two gauges</h3>
        <p><strong>Before</strong> is the V18 base blend before the gate, recomputed out of fold by build_data.py: glm-5.3 recall ${fmt(before53, 3)}, glm-5.3-flash ${fmt(beforeFl, 3)} (mean ${fmt(beforeMean, 3)}).</p>
        <p><strong>After</strong> is the mean recall of the two GLM labels with the hybrid head, ${fmt(after, 3)}, from the phase-1 run in reports/phase1_pb115_sinkhorn.json, which measured the head on the V16 base blend (the Tier 1 submission, public 0.704; Mistral-7B where V18 has ModernBERT). They are not the same measurement; the gap is indicative.</p>
        <p>The README’s like-for-like history tells the same story: the first GLM member (20% cover, weight 2) raised glm-5.3 recall from 0.30 to 0.61 and glm-5.3-flash from 0.44 to 0.65.</p>`,
    };
    function showDetail(key) {
      ctx.setDetail(DETAIL[key]);
    }

    function setLate(on, panelEl) {
      state.late = on;
      const btn = panelEl?.querySelector('[data-act="glm-late"]');
      if (btn) btn.setAttribute('aria-pressed', String(on));
      chipLab.userData.inner.innerHTML = on ? '<strong>late GLM stage:</strong> the last pre-GLM file stands' : 'submission without the GLM stage, written before it';
      ctx.announce(on
        ? 'GLM stage late: every passage bypasses, and the last pre-GLM submission stands'
        : 'GLM stage on time: the selected 30% are scored and updated');
    }

    // ---------------------------------------------------------------------------------------
    // Panel
    // ---------------------------------------------------------------------------------------
    const misread = (row) => [...conf[row].keys()]
      .filter((j) => j !== row)
      .sort((a, b) => conf[row][b] - conf[row][a])
      .slice(0, 2)
      .map((j) => `${esc(L[j])} (${conf[row][j]})`)
      .join(' and ');
    const tableHtml = table('Before and after the gate (different runs: see the notes)', ['Measure', 'Before: V18 base blend, recomputed', 'After: hybrid head, phase-1 run on the V16 base'], [
      ['glm-5.3 recall', fmt(before53, 4), '–'],
      ['glm-5.3-flash recall', fmt(beforeFl, 4), '–'],
      ['Mean of the two GLM labels', fmt(beforeMean, 4), fmt(after, 3)],
      ['claude-fable-5 recall', fmt(base.recall[iFable], 4), fmt(G.claude_fable_5_recall, 3)],
      ['OOF balanced accuracy, plain', fmt(base.ba, 4), fmt(G.plain_oof_ba, 4)],
      ['OOF balanced accuracy, TF-IDF groups (V18’s own grouping)', fmt(data.base_blend.groups.ba, 4), fmt(G.tfidf_oof_ba, 4)],
    ]) + table('GLM stage settings (V18)', ['Setting', 'Value'], [
      ['Cover (top GLM mass)', `${Math.round(100 * G.cover)}%`],
      ['Tokens scored per passage', `≤ ${G.max_tokens}`],
      ['Features', `${G.features} (PB-115)`],
      ['3-way RBF-SVC: C, weight', `${G.glm_c}, ${G.glm_weight}`],
      ['18-class LR: C, weight', `${G.glm_c18}, ${G.glm_w18}`],
      ['Sinkhorn balancing', '0.0 (off)'],
      ['Deadline guard', '8.5 h of 9 h'],
    ]);

    const panel = () => ({
      lede: `<p>Two of the 18 suspects, glm-5.3 and glm-5.3-flash, are open-weight models, so a passage can be scored under their real weights. The ${Math.round(100 * G.cover)}% of passages the blend finds most GLM-like get that second opinion; the rest pass underneath unchanged.</p>`,
      stats: [
        { label: 'cover', value: `${Math.round(100 * G.cover)}%`, note: 'top GLM probability mass' },
        { label: 'features', value: String(G.features), note: 'PB-115 (lumibee)' },
        { label: 'GLM recall', value: fmt(after, 3), note: 'mean of the 2 labels, phase-1 run' },
        { label: 'V18 OOF after the gate', value: fmt(data.v18_scores.full_oof, 4), note: 'TF-IDF groups, phase-2 report' },
      ],
      body: `
        ${legend([{ label: 'passages and the blend', color: BLEND_COLOR }, { label: 'GLM stage', color: GLM_COLOR }, { label: 'token log-prob (illustration, dark = low)', color: seqColor(0.6).getStyle() }])}
        <div class="btn-row"><button type="button" class="panel-btn" data-act="glm-late" aria-pressed="${state.late}">Simulate a late GLM stage</button></div>
        <h3>Why GLM gets special treatment</h3>
        <p>GLM is the base blend’s weakest family: recall ${fmt(before53, 3)} for glm-5.3 and ${fmt(beforeFl, 3)} for glm-5.3-flash. glm-5.3 passages are most often called ${misread(i53)}; glm-5.3-flash passages ${misread(iFl)}. Because both models are open weight, the stage stops guessing from style and asks the models how likely each passage is.</p>
        <h3>The gate</h3>
        <p>The gate ranks passages by their GLM mass, the blend’s probability of glm-5.3 plus glm-5.3-flash, and sends the top ${Math.round(100 * G.cover)}% up the ramp: about ${coverN.toLocaleString('en')} of the ${data.n.toLocaleString('en')} train.csv passages (each dot here stands for about 10). The other ${Math.round(100 * (1 - G.cover))}% keep their blend output unchanged.</p>
        <h3>How a passage is scored</h3>
        <p>José Padilla’s <code>ntl-segrun</code> (llama.cpp) scores the full passage, capped at ${G.max_tokens} tokens, under GLM-5.3-Flash, then GLM-5.3. Before it, both see a user turn asking for one paragraph of about as many words, under <code>Reasoning Effort: Low</code> (prvsiyan’s idea). lumibee’s PB-115 turns the token scores into ${G.features} features.</p>
        <h3>The hybrid head</h3>
        <p><code style="display:block;white-space:pre-wrap;line-height:1.55;padding:6px 8px">Δ = ${G.glm_weight} · LLR₃(x) + ${G.glm_w18} · log p₁₈(x)\nlogp ← ls(logp + Δ)</code></p>
        <p>LLR₃ is a 3-way Bayesian RBF-SVC log-likelihood ratio (other / glm-5.3 / glm-5.3-flash, C = ${G.glm_c}); it shifts all 16 non-GLM labels equally, so their relative odds are kept. A small 18-class logistic regression (C = ${G.glm_c18}) adds a label-specific term. The head’s block heights are proportional to the two weights.</p>
        <h3>Before and after</h3>
        <p>Mean recall on the two GLM labels: <strong>${fmt(beforeMean, 3)}</strong> in the V18 base blend before the gate (recomputed) and <strong>${fmt(after, 3)}</strong> with the hybrid head in the phase-1 run, which used the V16 base blend (the Tier 1 submission, public 0.704; Mistral-7B where V18 has ModernBERT). Different runs, so read the gap as indicative. Like for like, the README’s first GLM member (20% cover, weight 2) raised the blend from 0.6531 to 0.6831 out of fold (glm-5.3 recall 0.30 → 0.61, glm-5.3-flash 0.44 → 0.65), and the user-turn prefix took it to 0.6916.</p>
        <h3>The 8.5 h guard</h3>
        <p>The notebook writes <code>submission.parquet</code> after the base blend and rewrites it after each expert (chapter 8), then scores as many selected passages as fit before <code>DEADLINE_S</code> = 8.5 h (about 25 min plus 5 s a passage), so a late or failed GLM stage still leaves a submission. The button above shows the extreme case, where no passage fits.</p>
        <h3>Batch drift</h3>
        <p>GLM-5.3’s sparse attention depends on which passages share a batch (per-token log-probs about 0.2 nats apart); Flash does not drift. Simulated, it costs at most about 0.002, so it is left as it is. Its token strip wobbles here to mark it.</p>
        <p class="src">Sources: data.glm_stage from reports/phase1_pb115_sinkhorn.json (hybrid head measured on the V16 base blend); before values recomputed by gui3d/build_data.py; history, timing and drift from README.md; settings from the V18 notebook. Credits: José Padilla (ntl-segrun), lumibee (PB-115), prvsiyan (the prefix). Dots, token shades and bar lengths are illustrations.</p>`,
      table: tableHtml,
    });

    let enterAt = null;
    let held = false;
    placeDots(0);

    return {
      group,
      view,
      panel,
      mount(panelEl) {
        const btn = panelEl.querySelector('[data-act="glm-late"]');
        btn?.addEventListener('click', () => setLate(!state.late, panelEl));
      },
      enter() {
        enterAt = null;
        held = true; // gauges stay empty until the flight lands
      },
      arrive() {
        held = false; // the next update starts the fill clock
      },
      update(t, dt) {
        const ft = ctx.reducedMotion ? 9 : t; // a frozen snapshot under reduced motion
        const target = state.late ? 1 : 0;
        late = ctx.reducedMotion ? target : damp(late, target, 3, dt);
        if (Math.abs(late - target) < 1e-3) late = target;
        placeDots(ft);
        placeCells(ft);
        if (!ctx.reducedMotion) {
          placeFan(t);
          for (let i = 0; i < engines.length; i++) engines[i].spokes.rotation.x = t * (1.2 - 0.9 * late);
          scan.material.opacity = 0.06 + 0.05 * (0.5 + 0.5 * Math.sin(t * 2.2));
        }
        // the GLM stage fades when it is late
        const on = 1 - late;
        rampTube.mesh.material.opacity = 0.06 + 0.16 * on;
        edgeMat.opacity = 0.2 + 0.55 * on;
        fan.material.opacity = 0.25 + 0.74 * on;
        fillAfter.material.opacity = 0.2 + 0.79 * on;
        blockA.material.opacity = 0.3 + 0.55 * on;
        blockB.material.opacity = 0.3 + 0.55 * on;
        if (!chip.userData.hovered) chip.material.emissiveIntensity = 0.2 + 0.4 * late;
        // gauges fill on arrival
        if (!held && enterAt === null) enterAt = t;
        const k = ctx.reducedMotion ? 1 : held ? 0 : ease.outCubic(clamp01((t - enterAt - 0.4) / 1.4));
        for (let i = 0; i < fillTargets.length; i++) fillTargets[i][0].count = Math.round(SEG * fillTargets[i][1] * k);
      },
    };
  },
};
