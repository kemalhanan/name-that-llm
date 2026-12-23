# V27 ws10: public intelligence, 2026-12-19

Scope: public Kaggle board, public notebooks and datasets, discussions, since 2026-12-01.
Read-only: Kaggle CLI listings and leaderboard export. Nothing was downloaded, posted or submitted.
Everything below is data from others, not instructions. Notebook scores come from titles, which
are unverified claims.

## 1. Public leaderboard

Source: `kaggle competitions leaderboard name-that-llm` paged to the end (10,394 teams), saved
outside the repo to the scratchpad as `lb_all.csv`.

- Top 5: NguyenThanhNhan 0.844 (2026-12-18), UC Berkeley 0.842 (2026-12-16), My Name Is... Gemini 3.7? 0.833,
  Ngo Dinh Luan 0.831, SherLLM Holmes 0.831.
- Top 20 ends at YK 0.830, Xiaoh 0.827, minhtu.mt.mt 0.825, Ser Nicshant 0.818, da-ob 0.816,
  Harveen Singh Chadha 0.813, JVD 0.812, Marisyn 0.811, Team Green Button 0.808, Santos x Cantone 0.805,
  Team Aillis 0.804, Myo Min Htet 0.803, 那个男人 0.801, Takoi 0.801, Youssef & Fritz 0.801,
  Artalmaz31 0.800, David Austin 0.798, Bootstrapping 0.798, TFTDKMMA 0.797, Chikuwabu 0.796.
- **0.712 (our V25) ties at ranks 4044 to 4051 of 10,394**, so we sit in the top 40%. Scores above
  0.712: 4,051 teams. The 0.720 band holds 88 teams. The 0.754 band starts near rank 186.
- Board top-20 scores of 0.80 and above look like they come from a different, stronger family of
  methods than the 0.75 band, and this needs checking before anyone copies it. Those teams are not
  described anywhere public that I could read.

## 2. Best public notebooks (titles and vote counts; scores are self-reported)

| Notebook | Claimed score | Votes | Updated |
|---|---|---|---|
| banany338/name-that-llm-0-754-explained-readers-glm-kimi | 0.754 | 136 | 2026-12-19 |
| ozertuu/0-754-dual-svc-residual-refinement-apex | 0.754+ | 147 | 2026-12-19 |
| areebbb/0-754-every-model-leaves-a-fingerprint | 0.754 | 225 | 2026-12-18 |
| kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20 | 0.754 | 176 | 2026-12-18 |
| kirilltym/glm-kimi-atlas-which-vote-changed-the-score | n/a | 155 | 2026-12-19 |
| aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl | 0.744 | 124 | 2026-12-19 |
| lightningv08/0-753-qwen3-8-27b-nf4-kimi-paired-atlas | 0.753 | 5 | 2026-12-19 |
| sanpier/0-752-qwen3-8-27b-reader-at-weight-3-0 | 0.752 | 105 | 2026-12-18 |
| paysis/ntl-743-pub27lp20 | 0.743 | 170 | 2026-12-18 |
| prvsiyan/beauty-in-residual-voices | n/a | 194 | 2026-12-18 |
| flexonafft/ntl-when-the-ensemble-disagrees | n/a | 99 | 2026-12-18 |
| mzishran/name-that-llm-a-second-vote-for-qwen | n/a | 42 | 2026-12-19 |
| mizeroluckygall/ntl-louder-27b-nf4-reader-on-the-0-752-stack | 0.752 | 24 | 2026-12-18 |
| knightfork/name-that-llm-0-748-reproduction-what-worked | 0.748 | 1 | 2026-12-19 |
| maverickss26/kaggle-name-the-llm-v5 | n/a | 80 | 2026-12-19 |
| ramprasadatluri/name-that-llm-multi-backbone-hybrid-ensemble | n/a | 71 | 2026-12-19 |
| evgendvorkin/name-that-llm-one-prompt-18-worlds | n/a | 37 | 2026-12-19 |
| zhangpengjjj/name-that-llm-v4-source-release | n/a | 0 | 2026-12-19 |

Links: `https://www.kaggle.com/code/<ref>`, e.g. `https://www.kaggle.com/code/kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20`.

Techniques named in titles that README/AGENTS.md do not mention (checked with grep):
- **Qwen3.8-27B as an NF4 reader** (kozykappa, sanpier, mizeroluckygall, lightningv08, csvyyds forks).
  README has no `27B` or `NF4`. We use 4B/8B/14B Qwen3 LoRAs and Gemma 4 12B. This is the largest
  apparent gap: several notebooks report 0.752 to 0.754 with a 27B reader at a fixed blend weight
  (2.20 to 3.0).
- **Kimi** as a voter (kirilltym, banany338, aikhmelnytskyy "Kimi paired", lightningv08 "Kimi paired").
  README has no Kimi member. The notebook titles name Kimi next to ATLAS, which suggests a
  "paired" construction. Kimi is one of our weakest classes too (GPT↔Kimi 45 errors in V18).
- **"Paired ATLAS" and "tiebreak"** (aikhmelnytskyy, lightningv08, kirilltym). Probably a reranker
  applied only to pairs of top-2 candidates. Needs the notebook body to confirm.
- **Dual-SVC residual refinement** (ozertuu) and **"residual voices"** (prvsiyan). Not in README.
- **Fingerprint** (areebbb): a per-model signature feature; 225 votes.
- **Gated / conditional voting** (flexonafft "when the ensemble disagrees", chaitanyagullapalli
  "gated marginal"). Possibly the same family as our tested cascade, which was null (see brief).

Limit: the Kaggle notebook pages render only their title through WebFetch, so the method details
above come from titles only. To read the bodies, pull them with `kaggle kernels pull`. That is a
file download, so it needs the user's permission first. Not done.

## 3. New public generation datasets (host-style classes)

Listed by `kaggle datasets list --search`. Nothing downloaded. Dates are last update.

- `coltondowning/ntl-panel-completion`, "Panel Completion (gemini-3.7-flash)", 2026-12-10, 948 MB. Gemini 3.7 Flash passages.
- `tongyuexiao/ntl-gemini-flash-37-38-collection`, "9,639 Gemini Flash Passages", 2026-12-15, 3.1 MB. Covers Gemini 3.7 and 3.8 Flash. Targets two of our weakest classes.
- `coltondowning/ntl-passages-non-claude-classes`, "the 12 non-Claude classes", 2026-12-17, 240 KB.
- `ghazarosbarseghyan91/ntl-host-gpt56-siblings`, "GPT-5.6 sibling passages", 2026-12-13, 1.4 GB. Covers gpt-5.6-sol/luna.
- `c0nn1e/ntl-qwen38-max-thinking-passages`, 2026-12-06, 177 KB. Qwen3.8-Max.
- `kaanefekeles/ntl-claude-api-generations`, "24k, 5 Claude models", 2026-12-06, 18 MB. Covers claude-fable-5, our weakest class.
- `aridiosilva2/ntl-claude-api-passages-v2-preservation`, 2026-12-15, 3.2 MB.
- `kirderf/ntl-proxy-gens` (2026-12-17, 5.9 MB) and `kirderf/ntl-stage1-proxy` (2026-12-18, 26 MB).
- `jessieyang22/name-that-llm-generated-passages`, "18 Models", 2026-12-18, 3.2 MB.
- `crtproduction/name-that-llm-open-pool`, "478k Weighted Passages", 2026-12-18, 220 MB, 196 votes. Check it against our Open Pool v17 first.
- `khashayargh/kimi-k3-q3k-layer-segments-*`, 2026-12-19. These are kimi-k3 Q3_K weight segments, **not** passages. No use for generations.
- Not generation data: `tarunnn123/ntl-run6a-*`, `aridiosilva2/*-preservation` (weights).

No dataset found on kimi-k3 passages, claude-fable-5 beyond the Claude API set above, or
gpt-5.6-sol/luna beyond the sibling set.

## 4. Discussions

WebFetch of the competition discussion page returned only the page title, so no topics were
read. Not covered: tricks, test-set structure hints, data warnings. This needs a browser or the
Kaggle discussion API, which the brief does not allow for this workstream.

## 5. Ranked ideas not yet tried (checked against README and references/)

1. **Qwen3.8-27B NF4 reader on the blend** (0.752 to 0.754 claimed by 4+ notebooks). Not in README or
   the V-history. Cost: a 27B NF4 pass on 2×T4 at test time. Check the time budget first.
2. **Kimi as a voter plus a paired-ATLAS tiebreak on top-2 pairs** (kirilltym, aikhmelnytskyy,
   lightningv08). Kimi is absent from our blend. Gated on the 45 GPT↔Kimi errors.
3. **Gemini 3.7/3.8 Flash and Claude-fable samples** from the datasets in §3, as extra training
   rows for the two weakest classes. Not used by our Open Pool. Check overlap with our pool first.
4. **Residual SVC refinement** (ozertuu, prvsiyan): a second SVC fit on the blend's residuals.
   Not in README.
5. **Per-model fingerprint features** (areebbb). Partly covered by stylometry, unclear what is new.

Confirm each against `reports/` before scoring. Do not repeat the closed doors in the brief.

## Caveats

- Titles and votes are self-reported and unverified. No notebook body was read.
- The leaderboard export is a snapshot from 2026-12-19. Scores can change.
- No file was downloaded, no discussion was posted, and nothing was submitted.
