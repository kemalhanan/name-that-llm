// Chapter 1: the question. Eighteen suspects stand in a ring, grouped by family; one passage
// floats in the middle with a thread to each of them. Numbers: data.js (support, labels).
import * as THREE from 'three';
import { FAMILY_COLORS, FAMILY_NAMES, FAMILY_ORDER, INK, esc, familyOf, flat, glow, legend, line, mat, mulberry32, slab, table, tip } from '../kit.js';

export default {
  kicker: 'The question',
  title: 'Which of 18 LLMs wrote this passage?',
  build(ctx) {
    const { data } = ctx;
    const group = new THREE.Group();
    const R = 20;
    const labels = data.labels;
    const fams = labels.map(familyOf);

    // ring layout: one slot per model plus a one-slot gap between families
    const slots = [];
    let s = 0;
    FAMILY_ORDER.forEach((f, fi) => {
      labels.forEach((l, i) => { if (fams[i] === f) slots.push({ i, slot: s++ }); });
      if (fi < FAMILY_ORDER.length - 1) s++;
    });
    const nSlots = s + 1;
    const angleOf = (slot) => Math.PI / 2 + (slot / nSlots) * Math.PI * 2;

    const pillars = [];
    const maxSupport = Math.max(...data.support);
    for (const { i, slot } of slots) {
      const a = angleOf(slot);
      const x = Math.cos(a) * R;
      const z = Math.sin(a) * R;
      const f = fams[i];
      const h = 3 + 5 * (data.support[i] / maxSupport);
      const p = slab(1.5, h, 1.5, FAMILY_COLORS[f], { glow: 0.3, radius: 0.3 });
      p.position.set(x, 0, z);
      group.add(p);
      const cap = glow(FAMILY_COLORS[f], 2.6, 0.55);
      cap.position.set(x, h + 0.4, z);
      group.add(cap);
      const lab = ctx.label(esc(labels[i]), { cls: 'small' });
      lab.position.set(x * 1.13, h + 1.6, z * 1.13);
      group.add(lab);
      ctx.pickable(p, {
        tip: () => tip(labels[i], [['family', FAMILY_NAMES[f]], ['passages in train.csv', String(data.support[i])]]),
        onHover: (hit) => { p.material.emissiveIntensity = hit ? 0.75 : 0.3; },
      });
      pillars.push({ mesh: p, i, x, z, h, a });
    }

    // family names, outside the ring at the middle of each family arc
    FAMILY_ORDER.forEach((f) => {
      const mine = pillars.filter((p) => fams[p.i] === f);
      const a = mine.reduce((acc, p) => acc + p.a, 0) / mine.length;
      const lab = ctx.label(`<span class="dot" style="background:${FAMILY_COLORS[f]}"></span>${FAMILY_NAMES[f]} · ${mine.length}`, { cls: 'big' });
      lab.position.set(Math.cos(a) * (R + 7), 0.5, Math.sin(a) * (R + 7));
      group.add(lab);
    });

    // the passage: a pale card with lines of "text", floating at the centre
    const card = new THREE.Group();
    const paper = slab(7, 0.25, 9, '#dfe6f2', { glow: 0.35, radius: 0.4 });
    paper.rotation.x = Math.PI / 2;
    card.add(paper);
    const rand = mulberry32(3);
    for (let r = 0; r < 12; r++) {
      const w = r === 11 ? 2.4 : 4.2 + rand() * 1.4;
      const ln = new THREE.Mesh(new THREE.PlaneGeometry(w, 0.22), flat('#4a5568'));
      ln.position.set(-2.9 + w / 2, 3.6 - r * 0.62, 0.27);
      card.add(ln);
    }
    card.position.set(0, 9, 0);
    group.add(card);
    const halo = glow('#cfe0ff', 16, 0.18);
    halo.position.copy(card.position);
    group.add(halo);
    ctx.pickable(paper, { tip: () => tip('One passage', [['passages in train.csv', data.n.toLocaleString('en')], ['prompts', String(data.n_prompts)], ['authors to choose from', '18']]) });
    const q = ctx.label('?', { cls: 'title' });
    q.position.set(0, 15.2, 0);
    group.add(q);

    // threads from the passage to every suspect
    const threads = pillars.map((p) => {
      const l = line([[0, 9, 0], [p.x * 0.55, 7.5, p.z * 0.55], [p.x, p.h + 0.2, p.z]], FAMILY_COLORS[fams[p.i]], { opacity: 0.18 });
      group.add(l);
      return l;
    });

    // floor disc
    const disc = new THREE.Mesh(new THREE.CircleGeometry(R + 10, 96), flat('#121a27', { opacity: 0.85 }));
    disc.rotation.x = -Math.PI / 2;
    disc.position.y = 0.01;
    group.add(disc);
    const rim = new THREE.Mesh(new THREE.RingGeometry(R - 0.1, R + 0.1, 128), flat(INK.axis, { opacity: 0.9 }));
    rim.rotation.x = -Math.PI / 2;
    rim.position.y = 0.03;
    group.add(rim);

    const famCounts = FAMILY_ORDER.map((f) => ({ label: `${FAMILY_NAMES[f]} (${fams.filter((x) => x === f).length})`, color: FAMILY_COLORS[f] }));

    return {
      group,
      view: { position: [0, 34, 56], target: [0, 5, 0] },
      panel: {
        lede: `<p>Every passage in the competition was written by one of 18 LLMs from six families. The model reads the text and names the author.</p>`,
        stats: [
          { label: 'suspects', value: '18', note: 'six families' },
          { label: 'labelled passages', value: data.n.toLocaleString('en'), note: `${data.n_prompts} prompts` },
          { label: 'chance', value: (1 / 18).toFixed(3), note: 'one in 18' },
          { label: 'public LB (V18)', value: '0.705', note: 'balanced accuracy' },
        ],
        body: `
          ${legend(famCounts)}
          <p>The score is <strong>balanced accuracy</strong>: the recall of each of the 18 models, averaged. Getting a rare-sounding model right counts as much as getting a common-sounding one right.</p>
          <p>Every model answered every prompt, so <code>train.csv</code> is a grid of ${data.n_prompts} prompts × 18 models (${data.n.toLocaleString('en')} passages; one cell is empty). That grid shapes how the model is validated (chapter 7).</p>
          <h3>The path through this world</h3>
          <p>Five judges read the passage (2, 3) → their votes are blended (4) → passages that look GLM-written get a second opinion from GLM-5.3 itself (5) → the verdict (6). Then how it was measured (7), the hardware it runs on (8), and how the score got here (9).</p>
          <p class="src">Pillar height: passages per model in train.csv. Hover a pillar for its numbers.</p>`,
        table: table('Passages per model in train.csv', ['Model', 'Family', 'Passages'], labels.map((l, i) => [l, FAMILY_NAMES[fams[i]], data.support[i]])),
      },
      update(t, dt) {
        const spin = ctx.reducedMotion ? 0 : 1;
        card.rotation.y = Math.sin(t * 0.35) * 0.5 * spin;
        card.position.y = 9 + Math.sin(t * 0.9) * 0.35 * spin;
        halo.material.opacity = 0.16 + 0.05 * Math.sin(t * 1.3) * spin;
        threads.forEach((l, k) => { l.material.opacity = 0.12 + 0.12 * (0.5 + 0.5 * Math.sin(t * 1.6 - k * 0.6)) * spin; });
      },
    };
  },
};
