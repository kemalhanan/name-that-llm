# V27 ws13: the public 0.752–0.754 pipeline, and three routes past 0.720 (2026-12-19)

Sources: the four public notebooks and their `kernel-metadata.json` in `data/external/v27_public_nb/`.
I read them as JSON data with `python -I` from the scratchpad and never ran their code. The file sizes
come from the notebooks' own `MOUNT_FILES` table and from `kaggle datasets files` listings, which return
metadata only. Machine-readable version: `reports/v27_ws13_public_pipeline.json`. Scores are the
authors' claims, except that the three forks agree with each other.

## 1. What separates the four notebooks

All four run one code base: lightningv08's V65 (0.743, Apache-2.0), plus Paysis's integration of the
public Qwen3.8-27B NF4 reader.

| Notebook | Public | Exact difference |
|---|---|---|
| paysis/ntl-743-pub27lp20 (parent, not downloaded) | 0.752 | V65 with ATLAS at 0.44 (dennis6886), plus the 27B `e162` reader at log weight **2.0**, GSQ3 share 0 |
| **kozykappa** lb-0-754 | **0.754** | r27 weight 2.0 → **2.2**. Nothing else |
| **sanpier** 0-752 | **0.752** | One changed line against kozykappa: r27 weight **3.0** |
| **ozertuu** dual-svc-residual-apex | **0.754** | kozykappa verbatim. It adds an HTML header and a plotting cell that runs only in the preview. Despite the title there is no new SVC: the "dual SVC / residual" is the existing `svc4` prefit core and lumibee's Residual |
| **aikhmelnytskyy** beauty-r27w22-tiebreak | **0.754** | The same base (prvsiyan's "beauty in residual voices" = V65 + r27 2.2 + ATLAS 0.44 patched in at runtime) plus four changes. (a) One 8.75 h stage deadline with timeouts on Kimi and ATLAS. (b) The ATLAS review cap goes from 1% to 2%. (c) `HOUSE_ZERO='off'`. (d) A late sibling tie-break by its own LoRA24 (OLMo-2-7B 0.4, Gemma-3-4B 0.4, Llama-3.2-3B 0.2; 5-fold OOF 0.60) and cl5 (4 small models, OOF 0.639), mixed 0.3/0.7. The tie-break applies only where the stack's top-2 gap is < 0.2 and its own probability is ≥ 0.69, and only within the Claude, GPT and Gemini families |

So 0.744 → 0.752 comes from the 27B reader at weight 2.0 (+0.008). 0.752 → 0.754 comes from weight 2.2.
Weight 3.0 drops back to 0.752. The residual SVC and the tie-break add nothing visible. The lineage
before that (all from the public board): 0.729 (V57) → 0.737 (soft adaptive prompt groups, ATLAS 0.40)
→ 0.738 (banany338, exact+approximate posterior mixed from 6) → 0.741 (kozykappa, prompt-matched family
contrasts) → 0.743 (V65: 27B GSQ3, Kimi margin handoff, paired ATLAS) → 0.744 (ATLAS 0.44).

**Public-LB tuning.** The ws02 transfer fit is public ≈ 0.91 × plain OOF + 0.03, with SE ≈ 0.013 for one
public score. By that fit, 0.754 corresponds to a plain OOF of about 0.796. tbn12321 publishes a public
stack OOF of 0.797 (`tbn12321/ntl-stack-oof`), which matches. So the **level** (~0.75) looks real. Every
knob after 0.737, however, was chosen on the public board, and the steps are each under 1 SE apart:
r27 2.0/2.2/3.0, ATLAS 0.30/0.40/0.44, review caps. Expect those last ~0.002–0.01 not to carry over to
the private board, while the ~0.04 gap over V25 should. Our plain-OOF gate cannot reproduce the 0.754
choices: it would need plain ≈ 0.789–0.796, and we cannot compute OOF for the whole stack (§4).

## 2. The pipeline map (kozykappa = ozertuu; sanpier only differs in r27 = 3.0)

**Base blend** (`infer.py`). Every member's weighted log-softmax terms are summed and divided by the
number of active terms, then passed through a softmax. The decision is
`0.70·log P + 0.30·log Sinkhorn(P)`, where the Sinkhorn target is 0.65 × the predicted class mix plus
0.35 × the train prior. After that, CHEN Han's Q8 is mixed in at **share 0.40** in log space, fold by
fold, each fold re-decided and the probabilities averaged. Prompt groups are Qwen3-Embedding-8B cosine
clusters (sim 0.70, cap 18). They feed "twin" centred heads (0.35 × the member weight) and Kirill
Tymchishin's Gaussian prompt-DP heads (exact posterior up to 5 passages, an exact/approximate mixture
from 6 to 18).

| Member | What it is | Weight | OOF on train public? |
|---|---|---|---|
| svc4 / tfidf / distort | lightningv08 prefit linear models (190,588 pool rows) | 12.0 / 0.25 / 0.10 | no |
| q14v5 | Qwen3-14B-Base, 27 layers, L24 multi-depth LoRA, 5 folds + full (dhruvtibarewal) | 3.0, twin 0.35, gauss 0.70 | **yes** (kaushikkaushik; we hold it) |
| q8v5 | Qwen3-8B-Base L24 | 2.0, twin, gauss 0.44 | **yes** (we hold it) |
| ll8v5 | Llama-3.1-8B L24 | 1.0, twin | **yes** (we hold it) |
| n14b_clean | Qwen3-14B, nuridudak q14-lora-v4 0.72 + nishantdahal 0.28 | 2.5, twin | no |
| q25_14 | Qwen2.5-14B LoRA (nishantdahal / vnton37nguyn) | 1.0, twin | no |
| **r27** | Qwen3.8-27B NF4 (nischaydnk shards) + `e162` SEQ_CLS LoRA (nischaydnk/tbn12321). Last-token head, 512 tokens, layers split 0–29 / 30–63 over the two T4s, transformers 5.14.1 in a subprocess. **1.15 h cap; rows it does not reach get uniform logits** | **2.2** | no (one adapter; its training rows are unknown) |
| deb | DeBERTa-v3-large + linear head (nishantdahal, Lucas Boesen) | 1.0 | no |
| GSQ3 27B | lightningv08's GSQ3 reader | 0.0 (was 3.25%) | n/a |
| native Q8 | CHEN Han, 5-fold Qwen3-Embedding-8B (**the same asset as ours**) | share 0.40, group-centred | yes (we hold it) |

**Stages after the blend.** Each stage writes a new file only after its own checks pass. The times
are aikhmelnytskyy's practice run (2×T4, 4,000 passages); the answers each stage changed are in brackets.

1. **GLM pair**, ends at 5.61 h (151). GLM-5.3 from rameshln's **INT4 g64 store**, streamed layer by
   layer in PyTorch (siddhantrajhans' `glm_reader`). Flash runs from jinghengwu's IQ3_XXS segments under
   José Padilla's `ntl-segrun`. Both use the user-turn prefix. The head is lumibee's PB-115 LR+LightGBM
   18-class model with a 3-way marginal (hybrid α 0.55, +0.10 ramp at the end of the queue). The queue is
   ordered by GLM mass and capped at **184,000 tokens** (max cover 40%), 512 tokens a passage. The stage
   aborts if more than 25% of answers change. dennis6886's guarded Fable return is kept.
2. **Sibling residual, sibling odds, typography** (24 changed). lumibee's Apex Residual is a logistic
   regression per family (C 0.03) on 52 style features, gated at strength 0.10 when the in-family gap is
   < 0.65. ranjeet258's Sibling Odds adds 0.55 × the family-centred GLM delta when the top-2 gap is < 0.8.
   Three hard typography rules follow. A spaced em-dash is allowed only for claude-opus-4-6, claude-opus-5
   and the two GLMs. Curly quotes rule out Claude and GLM. Any em-dash rules out Gemini.
3. **Kimi-K3 probe**, ends at 6.65 h (34). andy2709's int3 weights (94 shards, 1.19 TB) are streamed over
   both T4s for **104,000 token positions**. A layer-69 pooled-state probe (siddhantrajhans' weights,
   marumarukun's method) votes at weight 0.10, together with a Kimi/GLM likelihood contrast. It only
   reads rows where kimi-k3 ranks in the top 3 with a margin < 2, or where the top-2 gap is < 1, and it
   only votes between the top two classes (plus Kimi as a challenger). It aborts above 25% of the rows it
   read or 8% of all rows. The updated margin is handed to ATLAS (Kaliden Aiarys).
4. **Class-tagged GPT LM**, ends at 6.72 h (38). sanpier's (Saner Turhaner's) Qwen3-4B + LoRA reads each
   routed passage under 4 tags and adds 0.60 × log p to gpt-5.5, luna, sol and terra.
5. **Paired ATLAS duel**, ends at 6.74 h (25). Harshita Kumari's single ATLAS-4B adapter (CC BY-SA 4.0)
   scores the top-2 classes. Each ordered pair's likelihood ratio is calibrated on the bundle's
   **archived train OOF likelihoods**. The duel runs when the gap is < 1.75, flips when gap − 0.44 × vote
   < 0, and skips GLM, GPT and Kimi pairs. For Claude and Gemini pairs within ±0.35, kozykappa's
   prompt-matched 3-feature contrast decides. The whole review is cancelled if it would change more than
   1% of rows.

The base ensemble ends at **4.39 h**; the last stage ends at **6.74 h**, 121 min before the 8.75 h
deadline. The other runtime constants in the code: r27 is capped at 1.15 h, and the GLM cost model is
638 s + 0.0117 s/row for Flash and 1,326 s + 0.0195 s/row for GLM-5.3. The notebooks mount **2.19 TB**:
Kimi 1,189 GB, the GLM INT4 store 434 GB, the GLM/Flash IQ3 segments 396 GB, and the 27B shards
15.1 GB. `FAST_COMMIT` runs only a TF-IDF format check on the 3 visible rows, so a normal commit never
exercises the scoring path.

## 3. Compared with V25

- **Shared with V25:** CHEN Han's Q8 (the same files), lumibee's PB-115, José Padilla's `ntl-segrun` and
  the user-turn prefix (prvsiyan), jinghengwu's Flash IQ3 segments, `capped_agglo`, a 14B LoRA, a 4B
  ATLAS, and a TF-IDF/style SVM. Our `reports/honest_readers_v18.json` already measured their
  q14v5/q8v5/ll8v5 on our V18. They gave +0.0026 [0.0007, 0.0048], −0.0011 and −0.0019, and all three
  together −0.0004. **Their reader layer is largely redundant with ours.** The gap lies in the 27B reader
  and the stages after the blend.
- **Only the public pipeline has:** the 27B e162 reader, the Kimi-K3 probe, the class-tagged GPT LM,
  GLM-5.3 INT4 at up to 40% cover, the soft prompt-group posterior with twin and Gaussian heads,
  Sinkhorn 0.30, Residual + Sibling Odds + typography rules, the paired ATLAS with sibling contrast,
  n14b_clean, Qwen2.5-14B, DeBERTa and the 190k-row prefit SVC.
  - Their prompt-group evidence is **soft**. Ours lost on the board because it was hard (one model per
    passage −0.021) or centred (−0.006). aikhmelnytskyy's lab reproduces this: one author per group
    gained 14 points on the train layout and lost 12.5 on the board.
- **Only V25 has:** CHEN Han's WeMM4, ModernBERT-large (0.6157), the Gemma 4 12B soup (0.6305), our
  5-fold 14B soup, our 5-fold ATLAS-4B (clipped_ll, top4/40), the RBF-SVC PB-115 hybrid head, and
  nested-CV calibration.

## 4. Routes

**A. Add r27 (and/or Kimi) to V25.**
- *Validation:* none possible as things stand. e162 has no OOF and its training data is unknown. Two
  ways to get evidence, both needing GPU approval:
  1. Score the 2,699 train passages with e162 (about 1 h on 2×T4). A train BA near 1 would show it was
     trained on train.csv.
  2. Build a proxy OOF from takasuh168's five fold adapters (`fold0..4_e3`, 435 MB each, no OOF file).
     That is about 1 h if their README gives prompt-grouped folds, or about 4 h if the folds have to be
     recovered the way `honest_readers` did.
- *Time:* r27 costs about 80 min (69 min cap + load). That leaves about 24 min of mid headroom, below
  ws07's 30 min safety line. Dropping ModernBERT brings it back to about 44. Kimi (about 62 min, and it
  reuses the INT4 GLM queue) does not fit as well.
- *Gate:* needs plain OOF ≥ +0.012 (ws02).
- *Expected public:* 0.712–0.728.

**B. Fork the public 0.754 pipeline and add our most orthogonal members.**
- *Validation:* whole-stack OOF is impossible. Seven members or stages have no OOF: r27, n14b_clean,
  q25_14, deb, the prefit core, the Kimi probe and the CLM. A proxy gate can be built from the pieces we
  can get:
  - the honest L24 OOF, Q8 OOF and PB-115 features, which we hold;
  - Harshita's `oof_all.parquet`, to download;
  - tbn12321's `stack_oof.npz`, to download; its composition and folds are unknown until the README is
    read.
- *Time:* about 120 min are free after 6.74 h.
  - Fits: the Gemma 4 soup (7.5 min), our 14B soup (8), ModernBERT (20), and the SVM (14, CPU, can
    overlap).
  - WeMM4 (50) or ATLAS-4B (45) fit only one at a time.
- *Evidence on additions:* aikhmelnytskyy's two reader groups (OOF 0.60–0.64), added as a late
  tie-break, stayed at 0.754.
- *Expected public:* 0.750–0.756 unchanged, 0.748–0.758 with additions.

**C. Late blend of the two pipelines' final probabilities.**
- *Time:* does not fit. About 6.7 h (public, practice run) + about 6.3 h (V25 pre-GLM 230 min + GLM
  147 min) is more than 9 h.
- *Validation:* the public pipeline's final output is labels edited by rule stages. Its last
  probabilities are `FINAL_LOGITS`, from before the GLM stage, so any reduced form of C is really B.

**Shared risks.** The board tuning described in §1. A fork is mostly other people's work: credit every
author by handle, and respect the licences (Apache-2.0 for V65's code; CC BY-SA 4.0 for the ATLAS-derived
comparisons; the Kimi K3, GLM-5.3, Llama 3.1 and Qwen licences). A hidden run of about 7 h works
through fixed queues, the 27B cap leaves unreached rows uniform, and GLM drift applies.

## 5. Recommendation

1. **B0 first:** the public pipeline unchanged, built through a builder (not hand-edited), with a
   practice or rehearsal check, as one submission. Expected 0.750–0.756 public; on the private board
   probably 0.74–0.75 after the board-tuned knobs fade. It is the only route with evidence of clearing
   0.720: three forks of identical code.
2. **B1 only behind a proxy gate:** at most one of our members, either the Gemma 4 soup or WeMM4,
   inserted as a base-blend term, and only if the tbn12321 + ATLAS-OOF proxy gate passes. Do not tune
   r27 or ATLAS weights on the board.
3. **Route A only to keep the solution our own.** Run the e162 train-scoring diagnostic first.

**Needs the user's approval:**
- Downloads, all of them small:
  - `tbn12321/ntl-stack-oof` (272,700 + 1,755 B);
  - `harshitakumari256/ntl-atlas-bundle` `oof_all.parquet` (~0.6 MB);
  - takasuh168's `fold0_e3/README.md` (5,156 B) and e162's `adapter_config.json` (1,362 B);
  - optionally pulls of kirilltym's vote-ablation notebook, lightningv08's 0.753 and paysis's 0.752
    (about 0.5 MB each).
- Kaggle GPU: a run of about 7 h for B0, and about 1 h of e162 train scoring for A.
- The submission itself.
- Whether a public-fork submission fits the user's goals. It reaches the 0.754 band (about rank 186 on
  ws10's snapshot), not the top 10 (≥ 0.80).

## Credits (Kaggle handles)

lightningv08 (Vladislav Lavrentev), paysis, kozykappa (Kydyrbek Kozykorpesh), sanpier (Saner Turhaner),
ozertuu (Ertuğrul Özer), aikhmelnytskyy, prvsiyan, nischaydnk, tbn12321, takasuh168, kirilltym (Kirill
Tymchishin), banany338, dennis6886, kalidenaiarys (Kaliden Aiarys), harshitakumari256 (Harshita Kumari),
siddhantrajhans (Siddhant Rajhans), marumarukun, andy2709, rameshln, jinghengwu, estopadilla (José
Padilla), lumibee, ranjeet258, zayd88903, mathleteutd, goodpjw, teddybrown414, concyclics (CHEN Han),
dhruvtibarewal, kaushikkaushik, nuridudak, nishantdahal, vnton37nguyn, lucasboesen, crtproduction,
alexchilton, romanrozen, areebbb.
