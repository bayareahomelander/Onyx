# Onyx CUDA performance

The [README](../README.md#measured-performance) summarizes the December 15
results below. This page gives them in full, compares them with the September 28
results the README showed before, and covers sampled requests, startup, the method,
and validation.

Both comparisons ran on a Linux RTX 2080 Ti reporting 22 GiB, with the default
`Qwen/Qwen3-8B` target and `Qwen/Qwen2.5-0.5B-Instruct` draft, over the same 48
cases, with one warmup and three measured runs per mode. Aggregates sum per-case
median generation times, excluding model loading and graph setup. Each baseline
uses the same target model, prompt, precision, and output budget. Regex and JSON
baselines enforce the same constraints, so these figures measure the benefit of
speculation over already-constrained target-only generation. Category results
describe the tested cases and do not guarantee a speedup for every request.

## December 15 comparison

With the December 15 optimizations (measured at commit `0b131f8`), the draft keeps
proposing while it stays confident, up to 23 tokens a round, instead of a fixed
three; draft graphs run fused Triton kernels on Linux; and graph recovery covers
constrained requests too, in blocks of up to 16 tokens.

| Mode | Aggregate speedup over target-only |
| --- | ---: |
| Draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.682x |
| Draft graphs, graph recovery (default on this GPU) | **1.973x** |

By workload category, as labeled in
[benchmark_corpus.py](../src/onyx_cuda/benchmark_corpus.py):

| Category | Cases | Prompts | Graph recovery | Scalar recovery |
| --- | ---: | --- | ---: | ---: |
| Code | 6 | Python, TypeScript, and JavaScript functions and a SQL query | 4.715x | 4.706x |
| JSON | 4 | JSON Schema: a boolean, an enum, an object, a 12-integer array | 3.866x | 3.830x |
| Regex | 4 | Regex: a year, 32 digits, a product code, repeated words | 3.478x | 3.499x |
| Extraction | 6 | Emails, dates, names, quantities, and CSV from given text | 2.431x | 2.429x |
| Text | 9 | The original nine prompts, one regex- and one JSON-constrained | 1.965x | 1.963x |
| Changing | 3 | Repetitive output that switches to free text, or the reverse | 1.951x | 1.500x |
| Prose | 8 | Explanations, stories, and other short prose, plus a long-context summary | 1.468x | 1.223x |
| Short | 8 | Answers of a number or a few words | 1.150x | 1.154x |

Every output in every mode matched target-only tokens and finish reasons, and all
48 matched the output of the code before the optimizations token for token (a
December 9 run on the same GPU). Target-only time was unchanged from that run
(93.64 s vs. 93.51 s), while speculative generation took 47.45 s with graph
recovery (63.37 s before, 25% less) and 55.65 s with scalar recovery (68.91 s,
19% less). Across the three measured runs, the 2,349 speculative rounds accepted
5,409 of 8,901 proposed tokens (60.8%), 18 numerical recoveries ran, and no graph
recovery fell back to scalar steps. Five cases stayed slower than target-only,
all replies of one to three tokens, by at most 20 ms. With graph recovery,
speculation added 0.8 ms in total to time to first token across the 48 cases:
the draft prefills the prompt only after the target selects the first token.

Graph recovery setup took 21.2 s, with `bmm` qualified at all four widths
`(2, 3, 8, 16)`, and draft graph setup 5.3 s; peak allocated VRAM was 17.04 GiB.
Measured separately on the same GPU, one `Qwen2.5-0.5B-Instruct` draft step
through the production proposal path took 8.7-8.9 ms eager, 4.2-4.6 ms with the
pure-PyTorch draft graphs that Windows uses, and 2.5-2.7 ms with the default
Linux Triton graphs, at 46- and 3,037-token prompts.

The same day, a fresh build on the RTX 2080 Ti passed all 93 Rust workspace
tests, 1,373 non-GPU tests, and 31 GPU tests (the small-GPU VRAM guard test
skipped), and a live-server smoke test with the default models passed all 32
checks, including regex and JSON Schema output, streaming, sampling, concurrent
and rejected requests, and a clean shutdown, with every greedy speculative answer
matching target-only. On Windows 11 with a 6 GiB RTX 4050, where the 8B target
does not fit, a fresh install passed the 1,373 non-GPU tests, 30 GPU tests with
the `Qwen/Qwen2.5-1.5B-Instruct` + `Qwen/Qwen2.5-0.5B-Instruct` pair (the two
8B-only tests skipped), and the same smoke test.

## December 30: sampled requests and startup

Requests with a positive temperature now speculate too: the draft proposes as
before, and the target samples every token. On the same RTX 2080 Ti and models, the
48 cases sampled at temperature 0.7 and `top_p` 0.8, with one seed per case, ran
**2.163x** as fast as sampling from the target alone (43.66 s vs. 94.46 s):

| Category | Cases | Speedup over target-only sampling |
| --- | ---: | ---: |
| Code | 6 | 4.731x |
| JSON | 4 | 3.850x |
| Regex | 4 | 3.495x |
| Changing | 3 | 2.293x |
| Extraction | 6 | 1.883x |
| Prose | 8 | 1.745x |
| Text | 9 | 1.590x |
| Short | 8 | 1.142x |

This is more than the greedy aggregate because sampling never runs numerical
recovery. The cost is that a seed does not always give the target-only output: 45
of the 48 were equal, and FP16 rounding changed a sampled token in the other three.
All three measured runs of a mode gave the same tokens. The target accepted 5,130
of 8,628 proposed tokens (59.5%). Five cases were slower than target-only, by at
most 28 ms; four of them were replies of two or three tokens.

Greedy results did not change. With one measured run per mode, graph recovery gave
1.967x and scalar recovery 1.682x, and all 48 outputs matched December 15 token for
token.

Graph setup is much shorter, because the garbage collection PyTorch runs before
each graph capture no longer walks every object in the process. Preparing graph
recovery took 1.9 s instead of 21.2 s and draft graphs 0.7 s instead of 5.3 s, so
the server was ready in 18 s instead of 42 s.

The same build passed all 93 Rust workspace tests, 1,401 non-GPU tests, 34 GPU tests
(the small-GPU VRAM guard test skipped), `validate_model`, and all 33 checks of a
live-server smoke test.

## September 28 comparison

Before the December optimizations, the draft proposed a fixed three tokens a
round:

| Mode | Aggregate speedup over target-only |
| --- | ---: |
| Fixed gamma 3, draft graphs, scalar recovery (`ONYX_REPLAY_BACKEND=scalar`) | 1.370x |
| Fixed gamma 3, draft graphs, graph recovery (default on this GPU) | **1.492x** |

| Category | Cases | Graph recovery | Scalar recovery |
| --- | ---: | ---: | ---: |
| Code | 6 | 2.439x | 2.438x |
| JSON | 4 | 2.112x | 2.110x |
| Regex | 4 | 2.071x | 2.070x |
| Extraction | 6 | 1.852x | 1.849x |
| Text | 9 | 1.621x | 1.619x |
| Changing | 3 | 1.392x | 1.213x |
| Prose | 8 | 1.220x | 1.097x |
| Short | 8 | 1.133x | 1.132x |

The two recovery modes differed only where numerical recovery ran: four times in
the prose prompts and once in the changing prompts. Every output in every mode
matched target-only tokens and finish reasons. Nine cases were slower than
target-only: six with very short outputs (at most 21 ms slower) and three longer
requests that needed numerical recovery. With that code, draft graphs cut draft
time from about 7.5-9.8 ms to 4.1-4.4 ms per token and took about 4 seconds to
set up, graph recovery took about 45 seconds to prepare, and peak memory was
17.31 GiB allocated.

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

To time sampled requests, add `--temperature 0.7 --top-p 0.8`. Each case then uses
one seed in every mode. Sampling never runs numerical recovery, so there is no
graph-recovery mode, and the report counts the outputs that still equal
target-only instead of requiring all of them to.
