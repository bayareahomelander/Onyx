# Onyx CUDA performance

The [README](../README.md#measured-performance) summarizes these results. This
page gives the method, both recovery modes, earlier measurements, and validation.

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

Draft graphs cut draft cost from about 7.5-9.8 ms to 4.1-4.4 ms per token and
add about 4 seconds of startup; graph recovery preparation adds about 45 seconds.
Peak memory in the comparison was 17.31 GiB allocated. On September 27, forced
recoveries with 5,000 to 8,000 prompt tokens and both graph sets loaded matched
target-only output and peaked at 19.54 GiB allocated.

## Long constrained outputs

Constrained generation caches each grammar state's valid tokens and reuses them
as GPU masks, so long text inside a JSON string no longer rescans the vocabulary
at every token. In a separate September 27 check of four long-text requests (a
JSON summary, JSON records with descriptions, code in a JSON string, and a broad
regex), speculation measured 0.74x-2.01x against target-only, up from
0.49x-0.99x before the cache, with identical output. The JSON summary stays
slower because its one numerical recovery runs in scalar steps: graph recovery
does not apply to constrained requests.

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
exact parity, `0` fallbacks, `0` leaks).

## Reproducing

To reproduce the comparison on your GPU, use a new output filename for each run:

```sh
python -m onyx_cuda.benchmark --output validation/speedups.json
```

One interleaved run times target-only and fixed gamma 3 generation, and adds a
graph-recovery mode when the target passes startup bitwise self-qualification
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
