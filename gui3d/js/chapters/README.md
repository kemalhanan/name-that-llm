# Chapter contract

Each chapter is one ES module, `js/chapters/<id>.js`. The shell (`js/main.js`) imports it, calls
`build(ctx)` once, adds the returned group at the chapter's origin (chapters sit 150 units apart
along x), and flies the camera to its view when the reader opens it. A chapter that throws is
replaced by a red placeholder and its error shows in the panel and in `window.__ntl3d.errors`.

```js
import * as THREE from 'three';
import { MEMBERS, mat, bar, tip, table } from '../kit.js';

export default {
  kicker: 'The judges',            // small caps line above the title
  title: 'Five judges read every passage',
  build(ctx) {
    const group = new THREE.Group();
    // ... build the scene around (0, 0, 0); the floor is y = 0
    return {
      group,                                            // required
      view: { position: [0, 30, 60], target: [0, 6, 0] }, // required, relative to the chapter origin
      panel: { lede, stats, body, table },              // required (object, or a function returning one)
      update(t, dt, active) {},                         // optional: every frame while shown
      enter() {},   // optional: the flight to this chapter starts; reset to the start state here
      arrive() {},  // optional: that flight landed (or at once, with no flight); start entrance animations here
      exit() {},    // optional: on departure
      mount(panelEl) {},                                // optional: after the panel HTML is rendered
    };
  },
};
```

## `ctx`

| Field | What it is |
|---|---|
| `ctx.data` | `window.NTL3D` from `data.js` (built by `build_data.py`; see its docstring) |
| `ctx.label(html, {cls})` | a CSS2D label (crisp DOM text). Add it to your group and set `.position`. `cls`: `small`, `big`, `title`, `box`, `muted`, `num`. Labels fade in only while the chapter is open. Set `label.visible = false` to hide one. |
| `ctx.pickable(obj, {tip, onClick, onHover})` | hover tooltip / click / hover callbacks. Each gets the raycast hit (`hit.instanceId` for `InstancedMesh`, `hit.index` for `Points`). `tip` returns HTML; use `kit.tip(title, rows)`. |
| `ctx.setDetail(html)` | show an HTML block under the panel body (null clears it). Use it for click details. A detail set by a click scrolls into view; one restored from `mount` does not, so a reader arriving at the chapter starts at the top. |
| `ctx.refreshPanel()` | re-render the panel (when `panel` is a function whose output changed). |
| `ctx.flyTo(view, seconds)` | move the camera to another view of this chapter (instant under reduced motion). The shell re-reads `view` on every resize unless the reader has moved the camera, so a chapter that flies elsewhere keeps `view` (a getter or a reassigned property) pointing at the view it last flew to. |
| `ctx.cancelFlight()` | stop the current flight where it is and hand the camera back to the reader. |
| `ctx.reducedMotion` | true when the reader asked for reduced motion: freeze ambient animation. |
| `ctx.announce(text)` | polite screen-reader announcement. |

`panel` fields: `lede` (HTML, 1-2 sentences), `stats` (`[{label, value, note}]`, at most 4),
`body` (HTML), `table` (HTML from `kit.table(...)`: the numbers behind the 3D marks). Panel
buttons go in `body`; wire them in `mount(panelEl)` with `panelEl.querySelector(...)`. Use
`class="panel-btn"` and `aria-pressed` for toggles, wrapped in `<div class="btn-row">`. A toggle with
`aria-pressed` keeps a fixed label; a play/pause control changes its label instead and has no
`aria-pressed`. `mount` runs on every panel render: attach listeners to the freshly rendered
elements. When a control that has focus is disabled or removed, move focus to a neighbour.

## Rules

- **Numbers come from `ctx.data`, `reports/*.json`, the README or the code**, never invented. If a
  number is not available, show the idea without it. Each panel names its sources in a
  `<p class="src">` line.
- **Space:** keep the chapter within x, z in [-45, 45] and y in [0, 40] of its origin, so neighbours
  never overlap. Choose `view` so the whole chapter fits a 16:9 screen with the panel on the left
  (the shell already centres the view right of the panel).
- **Colour:** only `kit` colours. Families: `FAMILY_COLORS`; members: `MEMBERS[i].color`; the GLM
  stage: `GLM_COLOR`; magnitudes: `seqColor(t)` (dark = low, light = high). Text is never coloured:
  labels stay in ink, a coloured dot or mark beside them carries identity. Every view with two or
  more colours gets a legend (`kit.legend`) in the panel body.
- **Glow:** `kit.mat(hex, {glow})`. The bloom pass catches glow above ~0.6: reserve it for small
  highlights; large surfaces stay at 0.2-0.35.
- **Performance:** more than ~100 similar objects -> one `InstancedMesh`. Allocate nothing per frame
  inside `update` (reuse vectors). Shared geometries (`kit.UNIT_BOX`) must not be disposed.
- **Motion:** gentle and continuous at most; respect `ctx.reducedMotion`. A chapter may run a short
  scripted animation on `enter()` (for example a flow of particles), restarting each time.
- **Accessibility:** everything a reader learns from the 3D view must also be in the panel text or
  its table.
- **No new dependencies or external assets.** `three` and `three/addons/...` only.
