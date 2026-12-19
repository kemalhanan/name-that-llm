# Academic Literature Solutions for Breaking the 0.705 → 0.800 Ceiling (2026-12-14)

Synthesis of **2024–2026 academic literature** researched across five specialized tracks on **2026-12-14**, filtered strictly against `name-that-llm` constraints, empirical closed doors ([SPECS.md §6.3](../SPECS.md#L532-L542), [2026-12-14-major-error-clusters-plan-discussion.md](2026-12-14-major-error-clusters-plan-discussion.md)), and **Turing SM 7.5 (`2× T4`, 15 GB VRAM/GPU, no BF16/FP8 Tensor Cores, no FlashAttention-2, 8.5 h budget)**.

Every paper cited below was verified via web search during this session and carries its exact primary URL. Papers evaluated only on binary detection (*Human vs. AI*) are explicitly distinguished from those evaluated on multi-LLM attribution / version shifts.

---

## Executive Context

- **Baseline:** **V18 (`0.705` public LB)** — `0.7361` plain OOF (`712` errors / `2,699` passages; `0.7320` nested-CV refitted; `0.7513` TF-IDF grouped OOF; `0.7418` mean drifted `testlike`).
- **Measured saturation:** A nested-CV blend of all **17 local models** across 8 backbones caps at **`0.7309` plain OOF** (`0.7487` TF-IDF centered), with **`169 / 712` (`23.7%`) errors missed by every single model + GLM**.
- **Error clusters:** `GPT within-family` (`177`, `151` in `5.5/luna/sol/terra`), `Gemini within-family` (`165`, `89` in `3.7 ↔ 3.8`), `Claude ↔ GLM` (`122`, `76.2% < 100w`), `Claude within-family` (`101`, `claude-fable-5` `0.497`), `Kimi` cross-family (`85`, `kimi-k3` `0.633`, `24` missed by all 17 models), `Remainder` (`62`).

---

## 1. Top Ranked Literature-Backed Solutions (Cross-Cutting Priority Table)

| Rank | Solution & Core Papers | Target Bottleneck / Cluster | Data Requirement | `name_that_llm/` Touchpoints | T4 Inference Delta | Acceptance Gate ([SPECS.md §6.3](../SPECS.md#L532-L542)) |
|---:|---|---|---|---|---|---|
| **1** | **Shared-Backbone Batched `LoRA-Ensemble`** (`arXiv:2405.14438`) | 9 h 2× T4 inference wall (frees `~130–150 min` across `14B` + `Gemma 4` + `Q8`) | Public-data only (uses existing checkpoints) | `lora.py`, `kaggle_notebook.py`, `native_q8.py`, `native_wemm4.py` | **−130 to −150 min** (3.8–4.8× faster; exact FP16 math) | `REPLAY OK` (`≥95%` top-1, `mean_prob_diff ≤ 0.02`, zero OOF loss) |
| **2** | **Zero-Cost Short-Text GLM Features + Length-Binned Calibration** (`ATLAS` clipping `arXiv:2610.19583`, `FourierGPT` `arXiv:2406.19874`, `Lastde` `arXiv:2410.06072`, `arXiv:2611.10901`, `Exons-Detect` `arXiv:2603.24981`) | `Claude ↔ GLM` (`122` errors, `76.2% < 100w`) | Public-data only (`scores.npz` already saved) | `glm_ll/token_features.py`, `glm_member.py`, `kaggle_notebook.py` | **~0 s GPU** (`<1 s` CPU NumPy) | Post-GLM NLL 95% CI `< 0` vs `const_nll_control` + `≥0` across all 3 drifted `testlike` checks |
| **3** | **Standardized `GDKD` + `LoCa` + Cross-Prompt `SupCon` Offline Distillation** (`arXiv:2403.01427`, `arXiv:2512.04625`, `arXiv:2409.04778`, `arXiv:2602.01064`, `arXiv:2407.21264`) | `0.630` single-model ceiling + `169` shared misses + prompt overfitting | Public-data first; **multiplied by private matched data** | `lora_ddp.py`, `modernbert_ddp.py`, `remote_train.py` | **0 s extra** (serves fast `ModernBERT` / `4B–8B` students) | `Stage-1/2`: beats old recipe in refitted V18 post-GLM NLL (`95% CI < 0`) + 3 drifted `testlike` checks |
| **4** | **Depth-Decayed `OLOR` + `OPLoRA` + Patch/Opening Pooling + `DeTeCtive` Contrastive + `CILA`** (`arXiv:2401.10962`, `arXiv:2510.13003`, `arXiv:2605.19908`, `arXiv:2410.20964`, `arXiv:2502.12150`, `arXiv:2610.27728`) | Stage-2 forgetting/overfitting on `2,699` rows + mean-pool `<100w` bottleneck (`GPT` 177, `Claude` 101) | Public-data first; **stronger with private matched panels** | `lora.py`, `lora_ddp.py`, `modernbert.py`, `modeling/stage2_tests.py` | **0 s to <1% FLOPs** | `Stage-2`: 2 seeds vs 2 plain `≥ 2× luck SE` & `≥ +0.005` BA (`SPECS §6.3`) |
| **5** | **Prior-Shift-Safe Transductive Refinement (`LEIP` / `FMAPLS` + `DART` + Inverse-Prior Prototype/Ridge)** (`arXiv:2604.01651`, `arXiv:2511.18615`, `arXiv:2411.15204`) | Unequal/unknown hidden-test priors (replaces falsified uniform Sinkhorn) | Public-data only (operates on test logits/embeddings) | `modeling/postprocess.py`, `modeling/testlike.py`, `kaggle_notebook.py` | **<5 s CPU** | Must strictly beat `strength=0` across all Dirichlet `testlike` concentrations without per-class collapse |
| **6** | **Copy-Free Structural Prompt Inversion (`IPAD`) + `GLM-5.3-Flash` `Q4_K_M` + Router Logits** (`arXiv:2502.15902`, `arXiv:2403.20127`, `arXiv:2611.23388`, `arXiv:2608.11212`, OpenReview ICLR 2027 `#52092`) | `Claude ↔ GLM` `<100w` prefix mismatch & 3-bit `IQ3_XXS` MoE route flips | Public-data only (requires re-scoring `train.csv` on T4×2) | `glm_ll/segrun/`, `kaggle_glm_features.py`, `glm_member.py` | **0 to +15 min** (or −30 min if paired with `MoE-Lightning` pipelining) | `<100w` GLM-vs-Claude AUC pilot CI `> 0`, `glm_compare.py` parity, refitted NLL + `testlike` gate |
| **7** | **Top-$K$ Gated `ATLAS` Source-Conditioned Likelihood Reranker** (`arXiv:2610.19583`) | Closed-weight sibling errors (`GPT 4-way`, `Claude 5-way`; `88.2%` Top-2) | Public-data testable; **needs private host-matched panels to avoid pool shift** | New `atlas_member.py` + `kaggle_notebook.py` (`--late-lora` window) | **+20–35 min** (only ~1,600 uncertain/short passages × Top-4) | `REPLAY OK`, refitted post-GLM NLL `95% CI < 0` + 3 drifted `testlike` checks |
| **8** | **Expanded `StyloMetrix` + Markdown Skeleton (`SSLA`) + `BiScope` / Surrogate Signals** (`arXiv:2507.00838`, `ACL 2026 Findings`, `NeurIPS 2024 BiScope`, `arXiv:2401.12070`) | `GPT ↔ Kimi` (`45` errors) & `<100w` cross-family boundaries | Public-data only | `features.py`, `modernbert.py`, optional surrogate probe | **+1–2 min CPU** (`style_features`), **+6–15 min** if 1.7B–4B surrogate | Nested-CV post-GLM NLL CI `< 0` + `testlike` gate |
| **9** | **Offline `AutoRound (SignRoundV2)` + `SpinQuant` `W4A16` Trunk + `MoE-Lightning` Async Streaming** (`arXiv:2512.04746`, `arXiv:2405.16406`, `arXiv:2408.11743`, `arXiv:2411.11217`, `arXiv:2611.10219`) | Un-splits `14B`/`12B` onto 1× T4 for 2-GPU parallelism; speeds up `glm_ll` `1.5–2.5×` | Public-data only | `lora.py`, `glm_ll/segrun/`, `kaggle_notebook.py` | **2× GPU concurrency** / **−60–100 min** on GLM | Must pass OOF BA + `testlike` + `REPLAY OK` (KLD alone is insufficient per `arXiv:2606.19558`) |

> **Strategic reality check on `0.800` LB:** Academic literature reinforces the repository's diagnosis: **M4GT-Bench** (`ACL 2024`) and **ATLAS** (`arXiv:2610.19583`) document **9–33 pp** collapses under domain/version shift, and **Janga & Zhan** (`arXiv:2611.10901`) prove a statistical ceiling below `200` tokens for zero-shot detectors. Methods **1–6 & 8–9** can realistically push a public-data-only pipeline from **`0.705` toward `~0.75–0.77`**, while breaking **`0.800` reliably** still depends on closing the Open Pool distribution shift on the thin/weakest classes (`gpt-5.5/5.6`, `claude-fable-5`, `kimi-k3` high-reasoning, `qwen3.8-max`, Vertex `gemini-3.7-flash`) via **host-matched private data** or **teaming before Jan 6**.

---

## 2. Track 1: Fine-Grained Multi-LLM Attribution & Short Text (`<100` Words)

### Verified Papers

| Paper | Authors, Venue & Year | URL | Evaluation Scope | Core Mechanism & Reported Results |
|---|---|---|---|---|
| **Who's Behind the Text? Robust Model Authorship Attribution (ATLAS & MAABench)** | Ko et al., arXiv (Oct 2026) | https://arxiv.org/abs/2610.19583 | **Multi-class MAA** (`5` families × `4` sequential versions = 20 models) + OpenTuringBench | Replaces discriminative classification with source-conditioned causal LM (`Qwen2.5-7B` + LoRA + learned source control tokens) + **token-level clipped likelihood aggregation**. Hits **74.27%** under joint domain+version OOD shift (**+9.00 pp** over baseline), **+12.32 pp** version-only shift, **95.71%** on OpenTuringBench (**+33.52 pp**). |
| **Idiosyncrasies in Large Language Models** | Sun et al., **ICML 2025** | https://arxiv.org/abs/2502.12150 | **Multi-class 5-way** (GPT-4o, Claude, Grok, Gemini, DeepSeek) | `LLM2Vec` hits **97.1%**; uni/bi-gram TF-IDF+LR **85.5%**; **Markdown skeleton alone** **73%–77%**. Signal starts at **~50% on token 1 alone**, saturates ~256 tokens, and holds under `"single paragraph, <=100w, no markdown"` constraints. |
| **DeTeCtive: Detecting AI-generated Text via Multi-Level Contrastive Learning** | Guo et al., **NeurIPS 2024** | https://arxiv.org/abs/2410.20964 | **20-class TuringBench** (19 LLMs + human) & binary OOD | Hierarchical multi-level contrastive learning (human/AI → family → specific model) + dense k-NN. Hits **82.75% acc / 83.05% F1** on 20-class TuringBench (beating RoBERTa-Multinomial **81.73%** & BertAA **78.12%**). |
| **Synergizing Stylometrics with Semantics (SSLA)** | Lu et al., **Findings of ACL 2026** | https://aclanthology.org/2026.findings-acl.1855/ | **Multi-class 6-family** attribution + binary | Dual-path attention fusion of lexical/syntactic/structural stylometric fingerprints with semantic encoder embeddings. Hits **95.6% Macro-F1** on Wikipedia 6-family attribution. |
| **OpenTuringBench (OTBDetector)** | La Cava & Tagarelli, **EMNLP 2025** | https://aclanthology.org/2025.emnlp-main.1354/ | **Multi-class OLLM** attribution | Longformer + triplet contrastive learning + cosine Nearest Centroid Classifier; **0.996 F1** in-domain (drops under OOD domain/version shift in `ATLAS`). |
| **Stylometry recognizes human and LLM-generated texts in short samples** | Przystalski et al., arXiv / *ESWA* (2025) | https://arxiv.org/abs/2507.00838 | **7-way multiclass** & binary on **short 10-sentence samples** | LightGBM over `StyloMetrix` (function-word diversity, lemma TTR, words/narrative sentence, noun-phrase density) + n-grams. Up to **0.87 MCC** on 7-way short-sample attribution. |
| **BiScope** | Guo et al., **NeurIPS 2024** | https://openreview.net/forum?id=Hew2JSDycr | **Binary detection ONLY** (5 commercial LLMs) | Combines forward CE (`logits_t` vs `x_{t+1}`) and **backward CE** (`logits_t` vs `x_{t-1}`) from a surrogate LM; **>0.95 F1** avg across 5 datasets. |
| **Binoculars** | Hans et al., **ICML 2024** | https://arxiv.org/abs/2401.12070 | **Binary detection ONLY** | `PPL(observer) / X-PPL(observer, performer)` cancels prompt/topic difficulty; **>90%** TPR at **0.01% FPR**. |

### Concrete Implementations for `name-that-llm`

1. **Hierarchical Multi-Level Contrastive + Prefix-Aware Pooling (`lora.py`, `modernbert.py`):**
   - `lora.py:212` explicitly zeros out the first token (`m[:, 0] = 0 # the first token is an attention sink; leave it out of the mean`). Given *Idiosyncrasies* (`arXiv:2502.12150`: ~50% 5-way signal from token 1 alone), test adding an explicit **opening-tokens readout** (first 1–8 tokens / BOS-adjacent pool) alongside mean pooling on `<100w` passages.
   - Add `DeTeCtive`'s **2-level hierarchical contrastive loss** (`L_CE + λ₁ L_family + λ₂ L_model`) in `lora_ddp.py` / `modernbert_ddp.py` (using the 6 families and 18 models) without hard routing—zero extra T4 inference cost.
2. **StyloMetrix Function-Word & Structural Skeleton Expansion (`features.py`):**
   - Add closed-class function-word densities (prepositions, auxiliaries, determiners, conjunctions via lightweight regex word lists), first-40-word length-invariant TTR, line-break/paragraph/list/header skeleton counts, and opening-1-to-3-word n-grams to `style_features()` (~1–2 min CPU overhead).
3. **Top-$K$ Gated `ATLAS` Source-Conditioned Reranker (`atlas_member.py`):**
   - Fine-tune `Qwen3-4B-Base` (or `1.7B`) offline with 18 learned source control prefix tokens (`c_1..c_18`) under clipped conditional token likelihood (`-sum clip(log P(x_t | c_m, x_{<t}))`).
   - At Kaggle inference, run **only** on passages with base top-1 prob `< 0.65` or `< 120` words (~40% of test) across only their **Top-4 base-blend candidates** (`~20–35 min` on 2× T4), applying a Bayesian LLR update over those 4 classes so relative odds of the other 14 classes stay intact.

---

## 3. Track 2: White-Box Likelihood, Prefix Conditioning & Quantization Distortion

### Verified Papers

| Paper | Authors, Venue & Year | URL | Core Mechanism & Reported Results |
|---|---|---|---|
| **How Short Is Too Short? Length-Conditional Calibration and Abstention** | Janga & Zhan, arXiv (Nov 2026) | https://arxiv.org/abs/2611.10901 | Derives closed-form length drift: a 5% FPR threshold calibrated at 200 tokens drifts to **29% FPR at 10 tokens** on Binoculars. Length-binned conformal calibration restores **exact 5.0% FPR** across 10–200 tokens. **Statistical ceiling:** across all zero-shot detectors at $\le 200$ tokens, **none reached 80% TPR** (Binoculars peaked at **59% TPR**). |
| **The Impact of Prompts on Zero-Shot Detection of AI-Generated Text** | Taguchi, Gu & Sakurai, arXiv (Mar 2024) | https://arxiv.org/abs/2403.20127 | Conditioning white-box scoring on the true prompt + completion improves **AUC by $\ge +0.10$** over prompt-blind scoring across all tested zero-shot detectors. |
| **IPAD: Inverse Prompt for AI Detection** | Chen et al., arXiv (Feb 2025) | https://arxiv.org/abs/2502.15902 | **Prompt Inverter** predicts an abstract latent user instruction from the text, then scores alignment/consistency without verbatim copying. Gains **+9.05% Recall** ID, **+12.93% rel. AUROC** OOD, **97.13% AUROC** under paraphrase attacks. |
| **FourierGPT: Spectrum of Relative Likelihood** | Xu et al., **EMNLP 2024** | https://arxiv.org/abs/2406.19874 | Applies **FFT** to per-token relative likelihood sequences to capture short-text periodicity/spectral signatures; reaches **0.9133** on short PubMedQA GPT-4 (vs. **0.8503** Fast-DetectGPT). |
| **Lastde / Lastde++: Mining Token Probability Sequences** | Xu et al., **ICLR 2025** | https://arxiv.org/abs/2410.06072 | Models token probability sequences as time series via multi-scale local diversity entropy; beats Fast-DetectGPT by **+4.5% to +5.2% AUROC** cross-lingually and holds stronger AUROC on **30–50 word** texts. |
| **Exons-Detect** | Zhu et al., **ACL 2026** | https://aclanthology.org/2026.acl-long.1211/ | Reweights informative "exonic" tokens (filtering uninformative boilerplate) for **+2.2% rel. AUROC** on DetectRL, strongest on short texts. |
| **MoE Routing Responses Are Strong Signals for AI-Generated Text Detection** | Anonymous, **ICLR 2027 Sub #52092** (OpenReview 2026) | https://openreview.net/forum?id=52092 *(search verified)* | Averages frozen MoE **router logits** across tokens per layer and fits a **769-param linear head** (500 pairs on GPT-OSS-20B); reaches **0.9663–0.9937 AUROC** on MIRAGE. |
| **QDA: Closed-Loop LLM Quantization Design with Agents** (+ *Route Flips* `arXiv:2608.11212`, *ExpertQuant* `OpenReview:kPgLp47bJf`) | Li, Zhao, Han & Zhu (MIT/NVIDIA), arXiv (Nov 2026) | https://arxiv.org/abs/2611.23388 / https://arxiv.org/abs/2608.11212 / https://openreview.net/forum?id=kPgLp47bJf | Explicitly benchmarks **GLM-5.3-Flash (320B MoE)**; shows **3-bit (`W3A16`)** triggers discontinuous near-neighbor MoE router rank flips and much larger KL/accuracy loss (**+2.2 pp** gap) than **4-bit** (**+0.9 pp** gap; QDA hits **98.3%** FP8 retention on GLM-5.3-Flash). `2608.11212` proves ~50/50 random sign on route flips—post-hoc token repair fails. |

### Concrete Implementations for `name-that-llm`

1. **Zero-GPU-Cost Token-Trajectory Upgrades (`glm_ll/token_features.py`, `glm_member.py`):**
   - `ntl-segrun` already dumps per-token `(lp, H, m2, rk)` into `{tag}_scores.npz`. Without changing `glm_ll/` binaries or re-scoring GGUFs, add to a companion feature extractor (keeping third-party `token_features.py` intact per `AGENTS.md` / `SPECS.md`):
     - **Winsorized / clipped token LLR & `fdg`** (`clip(dlp, -2, 2)`, `clip(z, -3, 3)`) per `ATLAS` + **entropy-filtered exonic means** (`0.5 < H < 4.0`, `rk > 0`).
     - **4 normalized FFT spectral band ratios** (`np.fft.rfft(x - x.mean())`) on `z_t` and `dlp_t` (`FourierGPT`) + **sliding-window (`w=8`) std & lag-1 autocorrelation** (`Lastde`, with safe short-sequence fallbacks for $n < 16$).
     - **Length-conditional interaction / binned calibration (`arXiv:2611.10901`):** Feed `log1p(n_tok)` and `1 / sqrt(n_tok)` feature interactions or length-bucketed OOF prior/temperature calibration (`<60w`, `60–100w`, `>=100w`) in `glm_member.py` (instead of raw LLR damping, which failed).
2. **Copy-Free Structural Prompt Inverter (`kaggle_glm_features.py`, custom driver calling `ntl-segrun`):**
   - Replace the single generic `user-turn` template with a lightweight local classifier mapping each passage to **8–12 copy-free structural archetypes** (`concise_qa`, `code_or_markup`, `list`, `technical_note`, `dialogue`, `narrative`) + `{n_words}`—never copying passage words (avoiding self-priming leakage), **0% extra test-time GPU**. Requires re-scoring `train.csv` once on Kaggle T4×2 (`~4.9 h` for 512 tokens).
3. **4-Bit `GLM-5.3-Flash` (`Q4_K_M`) + Native MoE Router-Logit Dump:**
   - Upgrade 6-segment Flash (`IQ3_XXS` → `Q4_K_M`, ~8 segments) to eliminate 3-bit MoE route flips on the Flash anchor, and patch `ntl-segrun` to dump token-averaged MoE router logits (`~23 KB/passage`) for a heavily L2-regularized linear readout in `glm_member.py`.

---

## 4. Track 3: Anti-Forgetting Two-Stage Fine-Tuning, Topic Invariance & Prior-Shift Losses

### Verified Papers

| Paper | Authors, Venue & Year | URL | Core Mechanism & Reported Results |
|---|---|---|---|
| **OPLoRA: Orthogonal Projection LoRA** | Xiong & Xie, arXiv (Oct 2025) | https://arxiv.org/abs/2510.13003 | SVD-projects LoRA updates into the orthogonal complement of $W_0$'s top-$k$ singular subspaces ($P_L = I - U_k U_k^\top$, $P_R = I - V_k V_k^\top$). Tops Qwen2.5-7B MATH (**47.34%**) / GSM8K (**83.70%**) with subspace leakage $\rho_k < 1.4 \times 10^{-5}$ ($k \le 64$). |
| **One Step Learning, One Step Review (OLOR)** | Huang et al., **AAAI 2024** | https://arxiv.org/abs/2401.10962 | Optimizer-step weight rollback toward $\theta_0$ with **layer-wise penalty decay** (stronger on early layers, near-zero on upper layers/head). Beats L2-SP by up to **+6.47%** ID and **+2.57% to +7.38%** OOD. |
| **Can Muon Fine-tune Adam-Pretrained Models?** | Qu, Huang & Horvath, **ICML 2026** | https://arxiv.org/abs/2605.10468 | Proves full-FT Muon shifts weights **5.6×–7.4×** further from Adam-pretrained weights (heavy forgetting), whereas **LoRA + Muon** ($r \le 64$) shrinks distance to **0.2×–0.8×** of Adam while matching/beating LoRA-Adam. |
| **LoRA vs Full FT: An Illusion of Equivalence** (+ `arXiv:2603.09684`) | Shuttleworth et al. (2024); Ahmad et al. (2026) | https://arxiv.org/abs/2410.21228 / https://arxiv.org/abs/2603.09684 | LoRA creates high-rank "intruder dimensions" driving forgetting ($\rho = 0.971$); downscaling top intruder SVD cuts forgetting drop to **0.0%**. Companion `2603.09684` finds **PiSSA** causes the **worst forgetting** at low ranks. |
| **Where Does Authorship Signal Emerge in Encoder-Based LMs?** (+ *HALvest-Contrastive*) | Kulumba et al., **BlackboxNLP / EMNLP 2026** | https://arxiv.org/abs/2605.19908 / https://aclanthology.org/2026.emnlp-main.2660/ | Proves **mean pooling** bottlenecks stylistic information flow (forcing premature consolidation at layer 10) vs. **Patch-level Late Interaction (PLI)**, causing up to a **4× Recall@20** gap on the exact same backbone/data/loss. |
| **Domain Generalization with Supervised Contrastive Learning** (+ *EAVAE*, ACL 2026) | Beigi et al., **IEEE DSAA 2024**; Man et al., **ACL 2026** | https://arxiv.org/abs/2407.21264 / https://aclanthology.org/2026.acl-long.2018/ | Cross-prompt **SupCon** (`2407.21264`) pulls same-LLM outputs together across prompt styles; **EAVAE** (`2026.acl-long.2018`) separates style vs. content encoders with an adversarial author discriminator, hitting SOTA MRR / R@8 across PAN21/M4. |
| **FMAPLS: Bayesian Online Label Shift with Dynamic Dirichlet Priors** (+ *LEIP*) | Hu & Barria (Nov 2025); Zhang et al., **SDM 2025** | https://arxiv.org/abs/2511.18615 / https://arxiv.org/abs/2604.01651 | **FMAPLS** jointly optimizes a **Dirichlet hyperprior** over test class priors $\pi_t$ and EM updates, cutting prior KL divergence by **up to 40%** vs MAPLS/BBSE/RLLS across randomized Dirichlet draws. **LEIP** (`2604.01651`) incrementally updates priors under weaker calibration conditions. |
| **CILA: Confusion-based Instance-wise Logit Adjustment** | Lim & Lee, arXiv (2026) | https://arxiv.org/abs/2610.27728 | Fixes static Logit Adjustment's Non-Target Logit Over-Suppression on confusing pairs via confusion-based instance adjustments + batch noise; lifts CIFAR-100-LT tail accuracy **27.5% → 30.0% (+2.5 pp)**. |

### Concrete Implementations for `name-that-llm`

1. **Stage-1 Merge + Depth-Decayed `OLOR` + `OPLoRA` (`lora_ddp.py`, `modeling/stage2_tests.py`):**
   - Fixes `2c`'s bug (`p.lerp_(p0, 0.002)` pulled uniformly regardless of `lr_t` and erased Stage-2 learning on `norms`/`head`). Use **`lr_t * γ_l`** depth-decayed rollback (strong on early layers, `0` on `norms`/`head`) + test **Stage-1 LoRA merge** into $W_1$ before Stage 2 (`OPLoRA` orthogonal projection on fresh Stage-2 LoRA, or **WiSE-FT** interpolation $\theta(\alpha) = (1-\alpha)\theta_{\text{S1}} + \alpha\theta_{\text{S2}}$). **0 s extra T4 inference.**
2. **Cross-Prompt Hard-Positive `SupCon` + Multi-Query Patch Pooling + `CILA` (`lora.py`, `lora_ddp.py`, `modernbert.py`):**
   - Sample `prompts_per_step = 4` in Stage 2 (`prompt_batches` in `lora_ddp.py`) solely for training loss (zero test-time prompt grouping!): positives are `same model, different prompt_id`; hard negatives are `different model, same prompt_id`.
   - Break the mean-pooling bottleneck (`arXiv:2605.19908`) on the top 1–2 depths by adding **$M=4$ learned attention-pooling queries** alongside global mean pooling (`<1%` FLOPs, `<5 MB` VRAM on T4).
3. **`FMAPLS` / `LEIP` Prior-Aware Post-Processing (`modeling/postprocess.py`, `modeling/testlike.py`):**
   - Replace uniform `sinkhorn()` (`n / k` target mass) with **FMAPLS** Dirichlet-EM / **LEIP** incremental prior estimation of $\hat{\pi}_{\text{test}}$, applying a damped prior offset and gating strictly across extreme Dirichlet concentration sweeps (`1, 3, 5, 10`) in `postprocess.py` and `testlike.py`.

---

## 5. Track 4: Offline-Teacher Distillation, Targeted Data & Prior-Shift-Safe TTA

### Verified Papers

| Paper | Authors, Venue & Year | URL | Core Mechanism & Reported Results |
|---|---|---|---|
| **Rethinking Decoupled Knowledge Distillation (GDKD)** | Zheng & Cheng, arXiv (Dec 2025) | https://arxiv.org/abs/2512.04625 | Generalizes DKD by partitioning logits around **top-$k$ predicted classes** and upweighting non-top dark knowledge to preserve multimodal inter-class geometry. Beats DKD by **+0.22% to +1.12%** (CIFAR-100) and **+0.57% to +1.20%** (ImageNet). |
| **Logit Standardization in Knowledge Distillation** | Sun et al., **CVPR 2024** | https://arxiv.org/abs/2403.01427 | Per-sample Z-score standardization of teacher and student logits before softmax/KL, acting as adaptive temperature without capacity/scale mismatch. |
| **LoCa: Logit Calibration for Knowledge Distillation** | Yang, Wu & Yang, **ECAI 2024** | https://arxiv.org/abs/2409.04778 | Calibrates teacher logits using gold labels when teacher argmax disagrees ("mis-instruction"), keeping relative non-target sibling odds intact; **+0.42% to +0.49%** over KD across vision & text tasks. |
| **Knowledge Purification in Multi-Teacher KD for LLMs** | Jin et al., arXiv (Feb 2026) | https://arxiv.org/abs/2602.01064 | Resolves heterogeneous teacher disagreement via instance-level teacher routing/purification rather than uniform averaging; **+4.5% to +6.9%** over baselines when distilling into compact FLAN-T5 models. |
| **Performance-Guided LLM KD (PGKD)** | Di Palo, Singhi et al., **EMNLP 2024** | https://arxiv.org/abs/2411.05045 | Validation-confusion-driven active loop + **hard-negative boundary mining** to curate minimal synthetic/pool data only on unresolved boundaries; **130× faster / 25× cheaper** than monolithic LLMs. |
| **Label Distribution Shift-Aware Prediction Refinement (DART)** | Jang & Chung, arXiv (Nov 2024) | https://arxiv.org/abs/2411.15204 | Trains a lightweight residual logit refiner on train OOF batches drawn with **Dirichlet-skewed class proportions**; detects test skew at inference and corrects confusion patterns for **+5% to +18%** under label shift. |
| **Channel-Selective Normalization (`arXiv:2402.04958`) / `DeYO` (`arXiv:2403.07366`) / `TRIBE` (`arXiv:2309.14949`)** | Vianna et al. (2024); Lee et al. (**ICLR 2024**); Su et al. (**AAAI 2024**) | https://arxiv.org/abs/2402.04958 / https://arxiv.org/abs/2403.07366 / https://arxiv.org/abs/2309.14949 | Document severe TTA collapse under label shift / spurious confidence (BN/TENT/LAME amplify majority classes; entropy alone harvests spurious cues without factor-robust PLPD or balanced/anchored regularization). |

### Concrete Implementations for `name-that-llm`

1. **Standardized `GDKD` + `LoCa` Offline Teacher Distillation (`lora_ddp.py`, `modernbert_ddp.py`):**
   - Train oversized offline teachers on rented A100/H100 (`27B–32B` LoRAs + full-depth `14B`/`Gemma 4` + `Q8`/`WeMM4`) strictly per `GroupKFold(5)` fold; save OOF logits on `train.csv` and ensemble logits on the `~206k` pool.
   - Distill into fast T4 students (`ModernBERT-large` 22 min, `Qwen3-4B/8B` INT8) using **per-sample Z-score standardized `GDKD`** (`arXiv:2403.01427` + `arXiv:2512.04625`) on Stage 1, and **`LoCa`** (`arXiv:2409.04778`) on clean gold `train.csv` Stage 2 so students never copy teacher errors (`169/712`) while absorbing full sibling dark knowledge. **0 s extra T4 inference.**
2. **PGKD Hard-Boundary Mining (`step4_pool.py`):**
   - Weight/curate Stage-1 samples specifically around `<100w` passages and the `GPT 4-way`, `Claude 5-way`, and `kimi-k3` boundary confusions rather than uniform 200k pool scaling.
3. **Prior-Shift-Safe Frozen-Embedding Adaptation (`DART` + `LEIP`-Weighted Prototype/Ridge in `kaggle_notebook.py`):**
   - Estimate $\hat{p}_{\text{test}}$ via `LEIP`/`FMAPLS`, run an **inverse-prior-weighted** (`1 / \hat{p}_{\text{test}}(c)`) anchored prototype/ridge update on frozen `Q8 + WeMM4 + ModernBERT` features (with `-log \hat{p}_{\text{test}}(c)` adjustment), and/or fit a `DART` residual refiner directly on `testlike.py` Dirichlet-skewed OOF draws (**<5 s CPU**). Keep pre-TTA `submission.parquet` saved first as fallback.

---

## 6. Track 5: Turing SM 7.5 (`2× T4`) Quantized Serving, Multi-LoRA & MoE Layer Streaming

### Verified Papers & SM 7.5 Audit

| Paper | Authors, Venue & Year | URL | SM 7.5 (T4) Compatibility | Core Mechanism & Reported Results |
|---|---|---|---|---|
| **LoRA-Ensemble** | Mühlematter et al., **TMLR 2026** | https://arxiv.org/abs/2405.14438 | **100% compatible** (standard PyTorch FP16 cuBLAS; zero SM 8.0+ ops) | Evaluates $K$ LoRA adapters in parallel over a **single shared frozen backbone pass**; matches deep-ensemble accuracy & lowers ECE at ~1× backbone compute. |
| **MARLIN: Mixed-Precision Inference** | Frantar et al., arXiv (2024) | https://arxiv.org/abs/2408.11743 | **Supported (`sm_75`, `--dtype float16` only)**; 64 KiB shared-mem limit | `W4A16` register-level GEMM kernel: **3.87×–4×** faster in decode (`bs=16–32`), dropping to **~1.5×** at `bs=128` (compute-bound). Main T4 value for prefill classifiers: **4× VRAM compression**. |
| **SignRound / AutoRound & SignRoundV2** | Cheng et al., **Findings EMNLP 2024** / arXiv (Dec 2025) | https://arxiv.org/abs/2309.05516 / https://arxiv.org/abs/2512.04746 | **100% compatible** (exports standard `GPTQ`/`AWQ` `W4A16`) | Block-wise SignSGD PTQ; `SignRoundV2` adds `DeltaLoss` mixed-bit allocation: **~1% variance** at 4.5-bit avg, **+1% to +3%** at 4-bit over RTN/GPTQ. |
| **SpinQuant** (+ *QuaRot*) | Liu et al., **ICLR 2025** / Ashkboos et al. (2024) | https://arxiv.org/abs/2405.16406 / https://arxiv.org/abs/2404.00456 | **Partial:** offline `R1/R2` weight rotations 100% SM 7.5 safe; online `W4A4`/`W8A8` requires **SM 8.0+** | Fuses Cayley-SGD orthogonal rotations into weights to crush outliers; cuts LLaMA-3 8B quantization gap by **up to 45.1% vs QuaRot**. |
| **Displacement Is Not Direction** | Nikolic et al., **EMNLP Industry 2026** | https://arxiv.org/abs/2606.19558 | Methodology (all GPUs) | Proves token KLD/PPL correlates with task accuracy in the Lossy Zone ($\rho \approx -0.72$ to $-0.86$), **but collapses completely ($\rho \approx 0.00$ to $-0.24$) in the Silent Zone ($\ge 99\%$ quality)**. |
| **S-LoRA / Punica** | Sheng et al. (**MLSys 2024**); Chen et al. (2023) | https://arxiv.org/abs/2311.03285 / https://arxiv.org/abs/2310.18547 | **Incompatible on T4:** Punica `SGMV`/`BGMV` requires **SM 8.0+**; SGLang FlashInfer crashes on `sm_75` | Paged multi-LoRA serving (4×–30× throughput), **but unusable on T4** and incompatible with `lora.py`'s multi-depth hidden-state pooling. |
| **MoE-Lightning** (+ *AdaOffload*) | Cao et al. (**ASPLOS 2025**); Zheng et al. (Nov 2026) | https://arxiv.org/abs/2411.11217 / https://arxiv.org/abs/2611.10219 | **Verified & benchmarked on T4 (SM 7.5)** | `CGOPipe` async CPU-GPU-I/O pipelining + `AdaOffload` multi-GPU HTP expert sharding: **up to 10.3×** throughput on 1× T4 (Mixtral 8x7B), **1.9×–15.5×** multi-GPU on 284B–753B MoEs. |
| **REAP** (+ *HOPE*) | Lasby et al. (**ICLR 2026**); Tseng et al. (Sep 2026) | https://arxiv.org/abs/2510.13999 / https://arxiv.org/abs/2609.18916 | **100% compatible** (offline structural pruning) | Router-weighted expert activation pruning retains **~97.6%** coding at 50% pruning (`HOPE` adds **+6.1%** agentic). Shifts exact GLM token log-probs, so requires re-scoring `train.csv`. |

### Concrete Implementations for `name-that-llm`

1. **Pure PyTorch `LoRA-Ensemble` for `14B`, `Gemma 4`, `Q8` & `WeMM4` (`lora.py`, `native_q8.py`, `native_wemm4.py`, `kaggle_notebook.py`):**
   - Instead of looping sequentially over `5–6` fold adapters (running the frozen trunk `5–6×` per model), stack `[K, r, in]` and `[K, out, r]` tensors in `MultiLoRALinear` (adding `~0.6 GiB` VRAM), compute the frozen base projection once, and evaluate `K` LoRA branches + `K` depth `LayerNorm`s + `K` heads in parallel (`bs=8`).
   - **Projected T4 Savings:** `Qwen3-14B` drops **`~67 min → ~14–18 min`**, `Gemma 4 12B` **`~57 min → ~13–17 min`**, `Q8` **`~70 min → ~15–20 min`**—freeing **`~130–150 min`** with **zero quantization drift** (`replay_probes` stays near-exact).
2. **`AutoRound` (`SignRoundV2`) + `SpinQuant` (`R1/R2`) `W4A16` for 2-GPU Data Parallelism:**
   - Compresses `Qwen3-14B` 24L from `16.2 GiB → ~4.5 GiB` so `14B` runs on `cuda:0` concurrently with `Q8` or `Gemma 4` on `cuda:1` (halving wall-clock time via 2-GPU process parallelism, NOT via decode-only Marlin speedups). Must calibrate/fine-tune Stage 2 on quantized weights or pass full OOF BA + `testlike` + `REPLAY OK` (never trust KLD alone per `arXiv:2606.19558`).
3. **`MoE-Lightning` Async Pipelining for `glm_ll` (`ntl-segrun`):**
   - Pinned `cudaHostAlloc` double-buffered `cudaMemcpyAsync` overlapping segment $s+1$ PCIe transfer with segment $s$ compute + 2-GPU HTP sharding cuts the `176 min` GLM stage by `~1.5×–2.5×`, enabling either `0.50+` GLM cover or `Q4_K_M` Flash scoring inside 8.5 h.

---

## 7. Literature Warnings & Dead Ends to Avoid

1. **Do NOT deploy `vLLM` Punica multi-LoRA, `W8A8` (`SmoothQuant`), `FlashAttention-2`, or `FlashInfer` on Kaggle T4:** All require **SM 8.0+ (Ampere+)** and crash or lack kernels on Turing `sm_75`. Also, standard causal-LM vLLM cannot read multi-depth hidden states from our current `lora.py` checkpoints.
2. **Do NOT expect `W4A16` Marlin to give 4× compute speedup on classification prefill:** `arXiv:2408.11743` shows Marlin drops from `~4×` (memory-bound decode) to `~1.5×` at `bs=128` tokens; our `bs=16 × 512 = 8,192` tokens/step is strictly compute-bound. Use `W4A16` only to fit models onto 1 T4 for 2-GPU parallelism.
3. **Do NOT trust output KLD / PPL alone to approve quantized trunks:** `arXiv:2606.19558` proves KLD correlation with downstream task accuracy collapses ($\rho \approx 0.00$ to $-0.24$) in the high-retention Silent Zone.
4. **Do NOT use `TENT`, `BN-TTA`, unweighted `LAME`, or unweighted entropy pseudo-labeling:** `arXiv:2402.04958`, `arXiv:2403.07366`, and `arXiv:2309.14949` show severe collapse under skewed test class priors and spurious topic cues.
5. **Do NOT use `PiSSA` in Stage 2 or switch full-FT `ModernBERT` to `Muon`:** `arXiv:2603.09684` identifies PiSSA as having the worst low-rank forgetting, and `arXiv:2605.10468` proves Muon full-FT causes `5.6×–7.4×` weight drift on Adam-pretrained models (`Muon` is safe only on LoRA `r ≤ 64`).
6. **Do NOT use static frequency-only Logit Adjustment (`LA`) or naive random-batch `SupCon`:** Static LA triggers Non-Target Logit Over-Suppression on sibling pairs (`arXiv:2610.27728`), and ungrouped SupCon leaks prompt topic (`arXiv:2510.13302`).
7. **Do NOT expect zero-shot scalar likelihoods alone to solve `<60w` passages:** `arXiv:2611.10901` and `ACL 2025 Findings` (`https://aclanthology.org/2025.findings-acl.194/`) + `arXiv:2604.16607` establish a statistical power ceiling under `~200` tokens (`Binoculars` peaks at 59% TPR; short texts drop to `≤0.60` AUROC).

---

## 8. Recommended Cheapest-First Validation Sequence

1. **Local CPU (`~0 GPU-h`, Day 1):**
   - Implement **short-text GLM features** (`ATLAS` clipped `dlp`/`z`, `FourierGPT` FFT quartiles, `Lastde` window=8 dynamics, `log1p(n_tok)`/`1/sqrt(n_tok)` interactions) on existing `data/external/pb115` / `scores.npz` and test via `glm_member.py` + `calibrated_blend.py` + `testlike.py` (`const_nll_control` + all 3 drifted structures).
   - Benchmark **`FMAPLS` / `LEIP` + `DART`** in `modeling/postprocess.py` and `modeling/testlike.py` across Dirichlet concentrations `1, 3, 5, 10`, inspecting **per-class recall** (not just mean BA) against `strength=0`.
   - Prototype **StyloMetrix function-word + Markdown skeleton features** in `features.py` and verify refitted V18 post-GLM NLL + drifted `testlike`.
2. **Local Smoke Test + 2× T4 Benchmark (`~1–2 Kaggle GPU-h`):**
   - Implement **`LoRA-Ensemble` batched multi-adapter scoring** in `lora.py` + `kaggle_notebook.py`, verify CPU smoke test (`tiny_qwen3`), then benchmark `14B` / `Gemma 4` speed and `REPLAY OK` parity on Kaggle 2× T4 (`--replay-rows 24`). Immediately frees `~100–150 min` of submission budget.
3. **2-Seed Stage-2 / 4B Pilot on Rented A100 (`~2–4 A100-h`, ~\$4–\$10):**
   - Run `modeling/stage2_tests.py` (2 seeds vs 2 plain) for: (a) **depth-decayed `OLOR` + Stage-1 merge + `OPLoRA`**, and (b) **Cross-Prompt `SupCon` + multi-query patch pooling + `DeTeCtive` 2-level contrastive loss + `CILA`**. Promote only winners passing `SPECS.md §6.3`.
4. **Full-Scale Offline Teacher → `GDKD`/`LoCa` Student Distillation (`~10–20 A100/H100-h`):**
   - Train full-depth `27B–32B` + `14B` + `Gemma 4` teachers strictly per `GroupKFold(5)` fold (incorporating any newly generated host-matched private panels on `GPT-5.5/5.6`, `Claude`, `kimi-k3` high, `qwen3.8-max`, Vertex `3.7`), then distill via **Z-score standardized `GDKD` + `LoCa`** into fast T4 students (`ModernBERT-large`, full-depth `Qwen3-Embedding-4B/8B`).
5. **GLM Pilot & Kaggle T4×2 Verification:**
   - Run the 400-passage `<100w` pilot for **copy-free structural prompt inversion (`IPAD`)** and **`Q4_K_M` Flash + router-logit dump**; promote to the `~4.9 h` full `train.csv` pass and `glm_compare.py` parity check only if the `<100w` AUC interval stays strictly above zero.
   - Ship **one validated change per Kaggle submission** with explicit user approval.
