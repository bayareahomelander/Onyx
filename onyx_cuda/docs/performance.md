# Onyx CUDA performance

The [README](../README.md#measured-performance) summarizes the
[December 15 rerun](#december-15-rerun-readme-figures). This page gives the
method, both recovery modes, earlier measurements, and validation.

## September 28 comparison

On a Linux RTX 2080 Ti reporting 22 GiB, the September 28, 2026 comparison
covered 48 cases with one warmup and three measured runs per mode. Aggregates sum
per-case median generation times, excluding model loading and graph setup:

| Mode | Aggregate speedup over target-only |
| --- | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.370x |
| Fixed gamma 3, draft graphs, graph recovery (default on this GPU) | **1.492x** |

The same comparison by workload category, as labeled in
[benchmark_corpus.py](../src/onyx_cuda/benchmark_corpus.py):

| Category | Cases | Prompts | Graph recovery | Scalar recovery |
| --- | ---: | --- | ---: | ---: |
| Code | 6 | Python, TypeScript, and JavaScript functions and a SQL query | 2.439x | 2.438x |
| JSON | 4 | JSON Schema: a boolean, an enum, an object, a 12-integer array | 2.112x | 2.110x |
| Regex | 4 | Regex: a year, 32 digits, a product code, repeated words | 2.071x | 2.070x |
| Extraction | 6 | Emails, dates, names, quantities, and CSV from given text | 1.852x | 1.849x |
| Text | 9 | The original nine prompts, one regex- and one JSON-constrained | 1.621x | 1.619x |
| Changing | 3 | Repetitive output that switches to free text, or the reverse | 1.392x | 1.213x |
| Prose | 8 | Explanations, stories, and other short prose, plus a long-context summary | 1.220x | 1.097x |
| Short | 8 | Answers of a number or a few words | 1.133x | 1.132x |

Each baseline uses the same target model, prompt, precision, and output budget.
Regex and JSON baselines enforce the same constraints; these figures measure
the benefit of speculation over already-constrained target-only generation.
The two recovery modes differ only where numerical recovery ran: four times in
the prose prompts and once in the changing prompts. Category results describe
the tested cases and do not guarantee a speedup for every request.

Every output in every mode matched target-only tokens and finish reasons. Nine
cases remain slower than target-only: six with very short outputs (at most 21 ms
slower) and three longer requests that needed numerical recovery.

## December 7 rerun

On December 7 the same benchmark, run with the 0.2.0 code, measured 1.478x with
graph recovery and 1.356x with scalar recovery, and every output again matched
target-only. JSON cases measured 2.146x, up from 2.112x. Every other category
was about 1-2% lower than on September 28, including ones the 0.2.0 changes do
not touch; other work on the machine used about one CPU core during the run.

## December 9 rerun

On December 9 the benchmark ran again with the changes made since 0.2.0,
including the shared grammar engine and compiling each request's grammar once.
It measured 1.476x with graph recovery and 1.357x with scalar recovery. Every
total was within 0.1% of December 7, every output matched December 7's token
for token, and acceptance and recovery counts were unchanged. Regex and JSON
requests took 2-4 ms less each, which shows only in the shortest cases.

## December 12 Windows RTX 4050 check (1.5B + 0.5B)

On Windows 11 with a 6 GiB RTX 4050 Laptop GPU (`sm_89`), the default FP16
`Qwen3-8B` target (16.18 GiB weights alone) does not fit in VRAM, so the
48-case benchmark ran against the pinned `Qwen/Qwen2.5-1.5B-Instruct` target
and `Qwen/Qwen2.5-0.5B-Instruct` draft (3.80 GiB FP16 weights, 1 warmup + 3
measured runs, draft graphs active):

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 0.972x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `stage` graph recovery (default `auto`) | **1.117x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **1.624x** | 47 / 48 |

On Ada Lovelace (`sm_89`), tiled `bmm` does not match scalar `F.linear`
bitwise, so startup self-qualification automatically selects the exact `M=1`
per-layer `stage` graph strategy (13.7 s setup, 4.22 GiB peak allocated VRAM
vs. 4.17 GiB target-only). Across 21 FP16 near-tie recoveries (1,450 chunked
history tokens, 0 fallbacks), `stage` graphs cut total generation latency by
12.9% vs. scalar recovery and lifted every non-short category above 1.0x (code
0.866x to 1.067x, prose 0.992x to 1.083x, changing 0.945x to 1.062x). Opt-in
`ONYX_REPLAY_BACKEND=off` skipped those replays for 1.624x aggregate (1.907x on
code, 1.737x on JSON, 1.630x on regex), with 47/48 exact matches (`cache_long`
diverged at a 1-ULP tie). Because a 1.5B target is only 3x larger than the 0.5B
draft (vs. 16x for 8B), replay-free speedups are lower than on 8B and 2-5 token
short replies remain ~0.84x-0.88x.

On Windows, draft CUDA graphs cut draft decode time from 23.2-27.4 ms/proposal
(eager) to 2.9-7.8 ms/proposal (3x-9x faster draft) with 4.3-4.8 s setup,
reducing replay-free total latency by 46%-53%.

## December 14 RTX 2080 Ti verification (8B + 0.5B)

On December 14, a clean-environment verification at `153b433` reran the 48-case
benchmark (`--include-no-recovery`, 1 warmup + 3 measured runs) on the 22 GiB
Linux RTX 2080 Ti (`sm_75`) against the default `Qwen/Qwen3-8B` target and
`Qwen/Qwen2.5-0.5B-Instruct` draft:

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.358x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `bmm` graph recovery (default `auto`) | **1.477x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **1.746x** | 47 / 48 |

Startup self-qualification confirmed tiled `bmm` matches scalar `F.linear`
bitwise on `sm_75` and automatically selected `active: "graph"`,
`strategy: "bmm"` (52.2 s setup; draft graphs 4.9 s). Exact-mode totals were
within 0.1% of December 9 (`1.477x` vs. `1.476x` graph, `1.358x` vs. `1.357x`
scalar), all 48 outputs matched December 9 token for token (`2,592` total
tokens), speculation counters were unchanged (`8,844` proposed, `4,740`
accepted / 53.6%, `15` recoveries across three measured runs, `0` graph
fallbacks), and peak allocated VRAM stayed at 17.31 GiB (17.17 GiB target-only
and recovery-off). Opt-in `ONYX_REPLAY_BACKEND=off` skipped those recoveries
for 1.746x aggregate (2.418x code, 2.174x JSON, 2.034x regex, 1.861x changing,
1.497x prose), with 47/48 exact matches (`comparison` diverged at a 1-ULP tie).

## December 15 batch-1 CUDA speedup verification

Batch 1 unified `bmm` and `stage` graph recovery onto per-layer stage CUDA
graphs (with `bmm` width gating, full-width end-to-end startup bitwise
verification including `width=16`, long-context SDPA probing up to
`_MAX_GRAPH_CONTEXT`, in-place `extend_verified` for unconstrained and
grammar-constrained history recovery, and `inference_mode`-safe all-ones mask
tracking), skipped unused `lm_head` projections on draft and non-final prefill
chunks, added `last_only` and no-clone `extend_token` (with per-step EOS/stop
checking) on draft graphs, fused verification argmax + ambiguity checking into a
single `topk(2)` sync, and cached native grammar vocabularies with reusable
in-place mask buffers.

### Linux RTX 2080 Ti (8B + 0.5B)

On the 22 GiB Linux RTX 2080 Ti (`sm_75`) against the default `Qwen/Qwen3-8B`
target and `Qwen/Qwen2.5-0.5B-Instruct` draft (`--include-no-recovery`, 1 warmup
+ 3 measured runs):

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.359x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `bmm` graph recovery (default `auto`) | **1.512x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **1.747x** | 47 / 48 |

Startup self-qualification verified tiled `bmm` across all four widths
`(2, 3, 8, 16)` and `_sdpa_mode="fp32_bmm"` up to 6,144 context, cutting `bmm`
graph setup from 52.2 s to **21.6 s** (2.4x faster; draft graphs 4.8 s) and peak
allocated VRAM from 17.31 GiB to **17.04 GiB** (16.89 GiB target-only and
recovery-off). Exact `bmm` graph recovery rose from 1.477x to **1.512x**
(10.1% latency reduction vs. scalar, up from 8.1%), improving every non-short
category (`code` 2.414x, `json` 2.200x, `regex` 2.066x, `extraction` 1.831x,
`text` 1.604x, `changing` 1.432x, `prose` 1.243x) while holding `short` at
1.113x (1.118x off). All 48 exact outputs matched target-only and December 9
token for token (`2,592` total tokens, `8,844` proposed, `4,740` accepted /
53.6%, `15` recoveries across three measured runs, `1,269` chunked history
tokens, `0` graph fallbacks, `0` leaks). Opt-in `ONYX_REPLAY_BACKEND=off`
reached 1.747x with 47/48 exact matches (`comparison` diverged at a 1-ULP tie).

### Windows RTX 4050 (1.5B + 0.5B)

On Windows 11 with the 6 GiB RTX 4050 Laptop GPU (`sm_89`) against
`Qwen/Qwen2.5-1.5B-Instruct` + `Qwen/Qwen2.5-0.5B-Instruct`
(`--include-no-recovery`, 1 warmup + 3 measured runs, unthrottled clocks):

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.019x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `stage` graph recovery (default `auto`) | **1.235x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **1.719x** | 47 / 48 |

Self-qualification selected `strategy: "stage"`, widths `(2, 3, 8, 16)`, and
`_sdpa_mode="fp32_bmm"` (15.1 s setup; draft graphs 4.5 s; 4.21 GiB peak
allocated VRAM vs. 4.16 GiB target-only). Exact `stage` graph recovery rose from
1.151x (`153b433`) to **1.235x** (17.4% latency reduction vs. scalar; `json`
1.849x, `regex` 1.689x, `extraction` 1.574x, `text` 1.536x, `code` 1.217x,
`prose` 1.172x, `changing` 1.153x, `short` 0.871x), with 48/48 exact parity
(`3,697` total tokens, `10,584` proposed, `7,476` accepted / 70.6%, `63`
recoveries across three measured runs, `4,350` chunked history tokens, `0` graph
fallbacks, `0` leaks). Opt-in `ONYX_REPLAY_BACKEND=off` measured 1.719x with
47/48 exact matches (`cache_long` diverged at a 1-ULP tie). Checking EOS/stop
after each `extend_token` step avoided post-EOS draft steps that had briefly
dipped `short` to 0.785x-0.800x on 1.5B and 1.045x on 8B during batch-1
development.

## December 15 batch-2 CUDA speedup verification

Batch 2 added three groups of optimizations while preserving 48/48 exact greedy
parity and keeping public defaults (`DEFAULT_DRAFT_MODEL`, `DEFAULT_GAMMA`,
`REMOVED_SETTINGS`) unchanged:

1. **Draft graph generalization & fused kernels (`draft_backend.py`,
   `_draft_triton.py`)**: Extended `GraphDraftBackend` to `Qwen3ForCausalLM`
   (supporting `Qwen/Qwen3-0.6B` with VRAM-aware static KV capacity so 8,192
   context fits inside 22 GiB alongside `Qwen3-8B`), added optional fused QKV
   projection copies without mutating model weights, added Linux Triton fused
   kernels captured inside CUDA graphs (fused RMSNorm+QKV, QK-norm+RoPE+KV
   write, split-K GQA decode + vectorized reduction, fused `o_proj`+residual,
   fused RMSNorm+Gate/Up+SiLU\*up, and graphed fused `lm_head` argmax+max-prob
   reduction without materializing full logits) with transparent pure-PyTorch
   fallback on Windows, added sparse `lm_head` projection on tight grammar
   states (`<= 512` valid tokens), and added a pinned-memory short-sequence fast
   path. On the RTX 2080 Ti, `Qwen2.5-0.5B-Instruct` draft step time dropped
   from 4.13 ms to **2.43–2.56 ms** (`1.79 ms` body + `0.50 ms` graphed
   `lm_head` stats, 71%–90% of HBM bandwidth); `Qwen3-0.6B` dropped from
   6.13 ms pure-PyTorch to **3.28 ms**.
2. **Zero-lag drafting (`speculative.py`, `masking.py`, `generation.py`,
   `numerics.py`)**: Added cumulative draft-confidence stopping (`threshold=0.35`,
   `max_gamma=23`, empirically verified optimal on both GPUs across
   `0.15–0.50`), `max_tokens <= 2` speculation skipping (zero draft prefill),
   grammar forced-token skipping with deferred draft KV catch-up and trailing
   terminal omission (skipping the final target forward when a forced token
   completes the grammar), an O(1) incremental `_NgramIndex` for high-precision
   pre-draft prompt lookup (`min_n=5`, grammar-checked when constrained), and
   `confirmed_prefix` proposal chunking in `GreedyCheckpoint.replay()`.
3. **Bitwise-exact replay optimization (`replay_backend.py`)**: Replaced
   full per-token RMSNorm loops inside `GraphReplayBackend` with bitwise-exact
   `_hybrid_norm` (per-token `mean(-1)` with batched cast/square/rsqrt/scale),
   adopted adaptive `_tiled_linear` L2 tiling (`tile=128` for `in_features >
   4096`, `256` otherwise), and expanded FP32 `bmm` SDPA views without
   `repeat_interleave`, cutting `Qwen3-8B` `w=16` replay from 290.4 ms to
   ~239 ms while keeping `max_diff == 0.0`.

### Linux RTX 2080 Ti (8B + 0.5B, default pair)

On the 22 GiB Linux RTX 2080 Ti (`sm_75`) against `Qwen/Qwen3-8B` +
`Qwen/Qwen2.5-0.5B-Instruct` (`--include-no-recovery`, 1 warmup + 3 measured
runs, `validation/speedups_2080ti_8b_20261215_batch2.json`):

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.679x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `bmm` graph recovery (default `auto`) | **1.969x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **2.335x** | 47 / 48 |

Every workload category improved substantially over batch 1 (`eda5c84`), with
zero regressions and **zero long cases slower than target-only** (only five
2–5 token short/boolean cases remain slightly slower):

| Category | Batch 1 `bmm` | Batch 2 `bmm` | Batch 2 scalar | Batch 2 `off` |
| --- | ---: | ---: | ---: | ---: |
| Code | 2.414x | **4.698x** | 4.706x | 4.723x |
| JSON | 2.200x | **3.863x** | 3.834x | 3.850x |
| Regex | 2.066x | **3.494x** | 3.474x | 3.465x |
| Extraction | 1.831x | **2.437x** | 2.430x | 2.437x |
| Text | 1.604x | **1.969x** | 1.956x | 1.975x |
| Changing | 1.432x | **1.944x** | 1.496x | 2.644x |
| Prose | 1.243x | **1.464x** | 1.221x | 1.793x |
| Short | 1.113x | **1.142x** | 1.137x | 1.147x |
| **All 48 cases** | **1.512x** | **1.969x** | **1.679x** | **2.335x** |

All 48 exact outputs matched target-only, batch 1, and December 9 token for
token (`2,592` total tokens, `8,901` proposed, `5,409` accepted / 60.8%, `2,349`
speculative iterations across three measured runs, `18` recoveries, `1,287`
chunked history tokens, `0` graph fallbacks, `0` leaks). Peak allocated VRAM
held at **17.04 GiB** (`16.90 GiB` target-only and `off`), with `22.9 s` `bmm`
replay setup and `5.2 s` draft setup (`8192` capacity). Opt-in
`ONYX_REPLAY_BACKEND=off` rose from 1.747x to **2.335x** with 47/48 parity
(`comparison` diverged at a 1-ULP tie). In 1-rep ablations from the `eda5c84`
baseline (`1.512x`), kernel + replay optimizations alone (fixed gamma 3) lifted
exact speedup to `1.679x`, and adding confidence stopping + forced-token
skipping + pre-draft lookup lifted it to `1.972x` (`1.969x` median of 3).

### Linux RTX 2080 Ti paired `Qwen3-0.6B` draft comparison

Running the identical 3-rep benchmark with `ONYX_DRAFT_MODEL=Qwen/Qwen3-0.6B`
(`validation/speedups_2080ti_8b_qwen3_0p6b_20261215_batch2.json`) confirmed
`Qwen3ForCausalLM` draft graph support with 48/48 exact parity and zero
fallbacks:

| Draft model (on `Qwen3-8B`) | Exact `bmm` | Scalar | Opt-in `off` | Peak VRAM | Draft capacity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-0.5B-Instruct` (default) | **1.969x** | 1.679x | **2.335x** | **17.04 GiB** | **8,192** |
| `Qwen/Qwen3-0.6B` | **1.974x** | **1.686x** | 2.318x | 17.80 GiB | 4,608 |

`Qwen3-0.6B` cut verification rounds from `2,349` to `2,127` (`5,634 / 9,996`
accepted, `15` recoveries, `1,260` chunked history tokens, `0` fallbacks,
`3.3 s` draft setup) and edged `0.5B` in exact mode (`1.974x` vs. `1.969x`;
`short` `1.192x`, `prose` `1.484x`, `extraction` `2.525x`, `regex` `3.606x`),
while trailing slightly in `code` (`4.456x` vs. `4.698x`), `json` (`3.595x` vs.
`3.863x`), recovery-off (`2.318x` vs. `2.335x`), peak VRAM (`+0.76 GiB`), and
static draft graph capacity (`4,608` vs. `8,192` under the 512 MiB / `free//6`
VRAM cap). Both drafts passed 8,192-context `validate_model` within 22 GiB
(`17.71 GiB` peak allocated for `0.5B`, `18.46 GiB` for `Qwen3-0.6B`, `0.0` max
replay diff). `DEFAULT_DRAFT_MODEL` remains `Qwen/Qwen2.5-0.5B-Instruct`.

### Canonical `bmm` verification and rejected candidates

- **Canonical `bmm` target verification (`sm_75`)**: Measured bitwise-exact
  across widths `(2..32)`, but `w=4` took `86.35 ms` vs. `33.41 ms` eager
  (`2.58x` slower) because tiled `bmm` executes `w` independent `M=1` GEMVs
  rather than one Tensor-Core GEMM. Not adopted; eager verification plus
  margin-guarded exact `bmm` recovery remains far faster.
- **Other ablated & rejected ideas**: `F.rms_norm` and contiguous SDPA in draft
  graphs, fused Gate+Up weight copies, a custom Triton `down_proj` residual
  kernel (regressed `2.56 ms -> 2.67 ms` vs. cuBLAS `addmm`), append-only
  `min_n=3` prompt lookup (diluted acceptance and added a recovery), batched
  RMSNorm/QK-norm or batched `M=1` FP32 `bmm` SDPA in `GraphReplayBackend`
  (broke 36-layer bitwise parity on `Qwen3-8B`), pre-allocated shared `var_buf`
  in `_hybrid_norm` (WAR graph serialization), L2-tiled `_loop_exact_linear` on
  `sm_89` (broke bitwise parity), and confidence thresholds below or above
  `0.35`.

### Windows RTX 4050 (1.5B + 0.5B)

On Windows 11 with the 6 GiB RTX 4050 Laptop GPU (`sm_89`) against
`Qwen/Qwen2.5-1.5B-Instruct` + `Qwen/Qwen2.5-0.5B-Instruct`
(`--include-no-recovery`, 1 warmup + 3 measured runs,
`validation/speedups_rtx4050_1p5b_20261215_batch2.json`):

| Mode | Aggregate speedup over target-only | Parity vs. target-only |
| --- | ---: | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.030x | 48 / 48 |
| Fixed gamma 3, draft graphs, self-qualifying `stage` graph recovery (default `auto`) | **1.283x** | 48 / 48 |
| Fixed gamma 3, draft graphs, recovery disabled (`ONYX_REPLAY_BACKEND=off`, opt-in) | **1.855x** | 47 / 48 |

Exact `stage` graph recovery rose from 1.235x (batch 1) to **1.283x** (`19.7%`
latency reduction vs. scalar, up from `17.4%`; `15.6 s` replay setup, `4.6 s`
draft setup, `4.22 GiB` peak allocated vs. `4.17 GiB` target-only), and opt-in
`off` rose from 1.719x to **1.855x** (`47/48` parity; `cache_long` diverged at
a 1-ULP tie). Six of eight categories gained strongly (`json` `1.849x -> 2.482x`,
`regex` `1.689x -> 2.216x`, `changing` `1.153x -> 1.289x`, `code`
`1.217x -> 1.289x`, `extraction` `1.574x -> 1.655x`, `text`
`1.536x -> 1.626x`), while `prose` `stage` moved `1.172x -> 1.130x` as one
recovery shifted earlier onto `queue`/`story` (total recoveries unchanged at
`63` across three reps, `4,641` chunked history tokens, `0` fallbacks, while
`prose` `off` rose `1.459x -> 1.524x`) and `short` moved `0.871x -> 0.810x`
(`+38 ms` across all 8 short prompts combined, `0.835x` `off`). All 48 exact
outputs matched target-only token for token (`3,697` total tokens, `12,861`
proposed, `8,586` accepted / 66.8%, `2,481` iterations down from `3,579`, `0`
fallbacks, `0` leaks).

## December 15 rerun (README figures)

Later on December 15, a fresh deployment of commit `0b131f8` (batch 2) reran the
benchmark with its default settings (one warmup and three measured runs per
mode, without `--include-no-recovery`) on the same Linux RTX 2080 Ti and the
default `Qwen/Qwen3-8B` + `Qwen/Qwen2.5-0.5B-Instruct` pair:

| Category | Cases | Graph recovery (default) | Scalar recovery |
| --- | ---: | ---: | ---: |
| Code | 6 | 4.715x | 4.706x |
| JSON | 4 | 3.866x | 3.830x |
| Regex | 4 | 3.478x | 3.499x |
| Extraction | 6 | 2.431x | 2.429x |
| Text | 9 | 1.965x | 1.963x |
| Changing | 3 | 1.951x | 1.500x |
| Prose | 8 | 1.468x | 1.223x |
| Short | 8 | 1.150x | 1.154x |
| **All cases** | **48** | **1.973x** | **1.682x** |

Target-only time was unchanged from December 9 (93.64 s vs. 93.51 s, summing
per-case medians), while speculative generation took 47.45 s with graph recovery
(63.37 s on December 9, 25% less) and 55.65 s with scalar recovery (68.91 s, 19%
less). All 48 outputs matched target-only and December 9 token for token, with
2,349 speculative rounds, 5,409 of 8,901 proposed tokens accepted (60.8%), 18
recoveries, and no graph fallbacks across the three measured runs. Five cases
stayed slower than target-only, all replies of one to three tokens, by at most
20 ms. Graph recovery setup took 21.2 s, with `bmm` qualified at all four widths
`(2, 3, 8, 16)`, and draft graph setup 5.3 s; peak allocated VRAM was 17.04 GiB.
Both aggregates are within 0.3% of the batch-2 verification above.

Measured separately on the same GPU, one `Qwen2.5-0.5B-Instruct` draft step
through the production proposal path took 8.7-8.9 ms eager, 4.2-4.6 ms with the
pure-PyTorch draft graphs that Windows uses, and 2.5-2.7 ms with the default
Linux Triton graphs, at 46- and 3,037-token prompts.

## Earlier measurements

Earlier on September 28, before draft catch-up steps were folded into the next
draft step (2.1% less time), gamma 3 measured 1.346x / 1.462x and the previous
default, gamma 2, 1.292x / 1.397x. Gamma 3 improved or held every workload
category over gamma 2 and needed no additional numerical recoveries. The
September 25 comparison, which also timed the ordinary draft forward, measured
1.130x and 1.211x at gamma 2 without draft graphs; draft graphs reduced total
generation time by 12.6% and 13.4%.

## Time to first token

Speculative requests reach their first token as quickly as target-only requests:
the draft prefills the prompt only after the target has selected the first token,
and not at all when generation ends there. Across the 48 cases, speculation adds
0.3 ms in total to time to first token, down from 637 ms on September 27.

## Draft graphs and memory

Before the December 15 changes, draft graphs cut draft cost from about 7.5-9.8 ms
to 4.1-4.4 ms per token and added about 4 seconds of startup; graph recovery
preparation added about 45 seconds. Peak memory in the comparison was 17.31 GiB
allocated. On September 27, forced recoveries with 5,000 to 8,000 prompt tokens
and both graph sets loaded matched target-only output and peaked at 19.54 GiB
allocated. The [December 15 rerun](#december-15-rerun-readme-figures) has current
figures.

## Long constrained outputs

Constrained generation caches each grammar state's valid tokens and reuses them
as GPU masks, so long text inside a JSON string no longer rescans the vocabulary
at every token. In a separate September 27 check of four long-text requests (a
JSON summary, JSON records with descriptions, code in a JSON string, and a broad
regex), speculation measured 0.74x-2.01x against target-only, up from
0.49x-0.99x before the cache, with identical output. The JSON summary stayed
slower because its one numerical recovery ran in scalar steps: graph recovery did
not yet apply to constrained requests.

## Validation

On December 7 the full CUDA suite passed all 1339 tests with gamma 3, draft graphs,
and default graph recovery. September 22 checks matched full logits and KV
caches bitwise through 8192 tokens with graph recovery, and the API completed a
4096-prompt/4096-output capacity test. If a graph block still exhausts GPU
memory, that recovery continues with scalar steps and later requests keep the
graphs. The CUDA test suite separates general GPU tests—runnable on smaller
GPUs with `--target-model` / `--draft-model` pytest options—from
`gpu_8b`-marked release-gate tests targeting the default 8B pair on 22+ GiB
GPUs. Draft CUDA graphs and self-qualifying `stage` graph recovery were
validated on Windows 11 (RTX 4050 6 GiB) on December 12-14, 2026 across
`ONYX_VRAM_GUARD` fail-fast on default 8B (`0 B` allocated), the 29 decoupled
general GPU tests (`2` `gpu_8b` skipped), `validate_model` (8192 context), live
Uvicorn API/SSE checks (`stage` and `off`), and the 48-case `1.5B + 0.5B`
benchmark (December 14 fresh rerun: `1.012x` scalar, `1.151x` `stage`, `1.683x`
`off`, `48/48` exact parity, `47/48` `off` parity, `0` leaks). On December 14,
a clean-environment run on the Linux RTX 2080 Ti (22 GiB) passed all 91 Rust
tests, 1,345 non-GPU Python tests, 30/31 GPU tests (including both `gpu_8b`
release gates; the small-GPU VRAM guard test skipped with 21.04 GiB free),
`validate_model` (8192 context, 17.97 GiB peak allocated), live Uvicorn API/SSE
checks (`bmm` and `off`), and the 48-case `Qwen3-8B` benchmark with zero CUDA
memory leaks. On December 15, batch-1 CUDA speedup verification passed all 93
Rust workspace tests, 1,365 non-GPU Python tests, 29 decoupled RTX 4050 GPU
tests (`2` `gpu_8b` skipped) plus the 48-case `1.5B + 0.5B` benchmark
(`1.235x` `stage`, `1.019x` scalar, `1.719x` `off`), and on the Linux RTX 2080
Ti passed 30/31 GPU tests (including both `gpu_8b` release gates),
`validate_model` (8192 context, 17.70 GiB peak allocated), `bmm`
self-qualification across widths `(2, 3, 8, 16)` (21.6 s setup), and the 48-case
`Qwen3-8B` benchmark (`1.512x` `bmm`, `1.359x` scalar, `1.747x` `off`, 48/48
exact parity, `0` fallbacks, `0` leaks). Batch-2 CUDA speedup verification on
December 15 passed all 93 Rust workspace tests (`89` `onyx-grammar`, `2`
`onyx_cuda_rust`, `2` `onyx_rust`), `cargo check --workspace`, and 1,373 non-GPU
Python tests on both machines; on Windows 11 RTX 4050 passed all 30 decoupled
general GPU tests (`2` `gpu_8b` skipped) and the 48-case `1.5B + 0.5B`
benchmark (`1.283x` `stage`, `1.030x` scalar, `1.855x` `off`, 48/48 exact
parity, `0` fallbacks, `0` leaks); and on Linux RTX 2080 Ti passed 31/32 GPU
tests (including both `gpu_8b` release gates; small-GPU VRAM guard skipped),
both 8,192-context `validate_model` runs (`17.71 GiB` peak allocated for `0.5B`,
`18.46 GiB` for `Qwen3-0.6B`, `0.0` max replay diff), and both paired 48-case
`Qwen3-8B` benchmarks (`1.969x` `bmm` / `2.335x` `off` with `0.5B`, and
`1.974x` `bmm` / `2.318x` `off` with `Qwen3-0.6B`, 48/48 exact parity, `0`
fallbacks, `0` leaks).

## Reproducing

To reproduce the comparison on your GPU, use a new output filename for each run:

```sh
python -m onyx_cuda.benchmark --output validation/speedups.json
```

One interleaved run times target-only and default gamma 3 generation (whose
draft keeps proposing, up to 23 tokens a round, while it stays confident), and
adds a graph-recovery mode when the target passes startup bitwise self-qualification
(`bmm` strategy where tiled `bmm` matches scalar `F.linear` bitwise, or `stage`
strategy otherwise). `--gamma 2 3` compares several gammas in the same run, and
`--include-no-recovery` also times `ONYX_REPLAY_BACKEND=off` and reports its
exact-match parity against target-only. Every mode uses the configured draft
backend, draft graphs by default. Every exact speculative mode must match
target-only generation token for token. The report records which modes ran,
which recovery strategy was selected, and why a graph backend was unavailable.
Each speculative run also records its proposal, acceptance, and recovery
counts, and a graph mode fails if any of its recoveries fell back to scalar
steps.
