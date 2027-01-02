# Changelog

## Unreleased

### Features

- JSON Schemas now accept `format` on strings and enforce it during generation,
  for `date`, `time`, `date-time`, `duration`, `email`, `hostname`, `ipv4`,
  `ipv6`, and `uuid`. Pydantic models with `date`, `datetime`, `time`,
  `timedelta`, `UUID`, `EmailStr`, or IP address fields previously returned
  HTTP 400, and generated values now parse as those types. A `format` can stand
  beside a `pattern`, as in schemas made by Zod. Other formats, such as `uri`,
  still return HTTP 400, now with the supported ones listed. `docs/api.md` lists
  the rules.
- Graph-based numerical recovery (`GraphReplayBackend`) now self-qualifies on
  supported FP16 Qwen2 and Qwen3 CUDA targets on both Linux and Windows instead
  of restricting automatic activation to Linux RTX 2080 Ti (`sm_75`) and
  `Qwen3-8B`. At startup it probes tiled `bmm`/`baddbmm` per linear shape
  (keeping the fast `bmm` path wherever it matches scalar `F.linear` bitwise),
  falls back to exact `M=1` per-layer stage CUDA graphs with direct GQA SDPA
  and margin-guarded batched `lm_head` elsewhere, and verifies bitwise equality
  of both logits and KV caches against scalar decoding before enabling.
- Added opt-in `ONYX_REPLAY_BACKEND=off` to disable canonical numerical
  recovery (skipping prompt KV snapshots and 1-ULP FP16 tie replays when strict
  1-ULP tie parity with target-only is not required), plus
  `--include-no-recovery` in `python -m onyx_cuda.benchmark` to time it and
  report parity alongside exact modes.
- Added a pre-load CUDA VRAM guard (`ONYX_VRAM_GUARD=on|off`, default `on`) in
  model loading and server startup that estimates FP16 weight size via a `meta`
  skeleton and fails fast before loading weights when estimated weights exceed
  free CUDA VRAM (after reclaiming unused PyTorch allocator cache), reporting
  required vs. free/total VRAM and model override settings.
- Requests with a positive temperature now use speculative decoding, with or
  without a regex or JSON Schema. The draft proposes its most likely tokens and
  the target samples every token itself, so the output distribution is unchanged.
  If the samples reject too many proposals, the target finishes the request alone.
  On an RTX 2080 Ti with the default models, sampling at temperature 0.7 and `top_p`
  0.8 ran 2.163x as fast as before. `"speculative": true` is accepted at any
  temperature, and `onyx_metrics` reports sampled requests as speculative.
- `python -m onyx_cuda.benchmark` accepts `--temperature` and `--top-p` to time
  sampled requests.

### Fixes

- JSON Schema output no longer stalls on blank space. JSON allows any amount of
  it outside strings, so a model that the schema kept from writing what it wanted
  could repeat spaces and line breaks until `max_tokens` and return no JSON.
  Until the document is complete, at most two such characters may now follow one
  another, plus four for each object or list they are in, which still fits
  pretty-printed output. With `Qwen2.5-1.5B-Instruct`, the prompt "Invent a
  person." and a schema with a name and an age, 18 of 18 runs now finish with
  valid JSON, up from 2. The JSON cases of the 48-case benchmark give the same
  output as before.
- JSON Schema output no longer writes plain characters as `\u` escapes. JSON
  allows an escape for any character, so where the schema forced a letter that the
  model did not want, it could write the key `lines` as `"line\u0073"`. It then
  often went on that way through later keys and strings, at five tokens a letter
  and sometimes until `max_tokens`. Generation now refuses `\u` escapes of
  printable ASCII characters, except for `"` and `\`. Other escapes are still
  allowed, and finished output is still checked as ordinary JSON. In 130 requests
  that tempt `Qwen2.5-1.5B-Instruct` to stray from the schema, replies with such
  escapes went from 43 to none. All 130 now finish, up from 127, and together they
  use 27% fewer tokens. The JSON cases of the 48-case benchmark give the same
  output as before.
- A schema `pattern` may now use `(` and `?` inside a character class, as in
  `[(?]`, where they are ordinary characters. Such patterns previously returned
  HTTP 400 as unsupported groups.
- A schema with both `const` and `enum` now compares numbers by value, so
  `{"const": 1, "enum": [1.0, 2]}` is accepted instead of returning HTTP 400.
  For the same reason, an `enum` that lists one number in two forms, such as
  `[1, 1.0]`, now returns HTTP 400 for duplicate values, as `[1, 1]` already
  did.
- A `pattern` character class that starts with an unescaped `]`, such as
  `[]a]`, now returns HTTP 400; write `\]` instead. JSON Schema reads `[]` as
  an empty class, while Rust regex reads that `]` as a literal, so these
  patterns were accepted but enforced with Rust's meaning.

### Changes

- Preparing CUDA graphs at startup is much faster: 2.6 s instead of 26.5 s for the
  default models on an RTX 2080 Ti, and 3.3 s instead of 23.1 s for
  `Qwen2.5-1.5B-Instruct` + `Qwen2.5-0.5B-Instruct` on an RTX 4050. PyTorch collects
  garbage before every graph capture, and each collection walked every object in
  the process. Setup now freezes existing objects first.
- A `seed` with `top_p` below 1 selects different tokens than before. Its random
  noise now follows token IDs instead of probability ranks, which makes it less
  likely that FP16 rounding changes a sample. With a `top_p` of 1, a seed gives the
  same target-only output as before.
- Compiling a request's regex or JSON Schema no longer stalls the server. It
  runs in a worker thread, and the native engine releases the Python GIL while
  it builds DFAs, scans the vocabulary, and validates, so other requests and
  open streams stay responsive while a large pattern compiles. An invalid
  grammar still returns HTTP 400 before generation or streaming starts.
- Each request compiles its grammar once, before it waits for the model,
  instead of again during generation. A JSON Schema `pattern` was compiled up
  to six times per request, nine for greedy `n=4`, and output validation no
  longer compiles patterns at all. A greedy request with `n` above 1 decodes
  and validates its output once.
- Decoupled general CUDA GPU tests from the hardcoded `Qwen3-8B` default with
  pytest CLI options (`--target-model`, `--draft-model`, `--target-revision`,
  `--draft-revision`) and a `gpu_8b` marker for default-8B release-gate tests
  on 22+ GiB GPUs, allowing the model-agnostic CUDA suite to run on smaller
  GPUs against a fitting compatible pair.
- Extended `GraphDraftBackend` from `Qwen2ForCausalLM` to `Qwen3ForCausalLM`
  (enabling CUDA draft graphs on `Qwen/Qwen3-0.6B` with VRAM-aware static KV
  capacity so 8,192-context requests fit within 22 GiB alongside `Qwen3-8B`),
  added optional Linux Triton fused draft kernels captured inside CUDA graphs
  (RMSNorm+QKV, QK-norm+RoPE+KV write, split-K GQA decode, `o_proj`+residual,
  RMSNorm+Gate/Up+SiLU\*up, and graphed fused `lm_head` argmax+max-prob
  reduction) with pure-PyTorch fallback on Windows, optional non-mutating fused
  QKV weights, sparse `lm_head` projection on tight grammar states (`<= 512`
  valid tokens), and a pinned-memory short-sequence input fast path.
- Added zero-lag drafting optimizations in `speculative.py` and `numerics.py`:
  cumulative draft-confidence stopping (`threshold=0.35`, `max_gamma=23`),
  `max_tokens <= 2` speculation skip, grammar forced-token skipping with
  deferred draft KV catch-up and trailing terminal omission, high-precision
  O(1) pre-draft prompt lookup (`min_n=5`, grammar-checked when constrained),
  and `confirmed_prefix` proposal chunking in `GreedyCheckpoint.replay()`.
- Optimized `GraphReplayBackend` with bitwise-exact `_hybrid_norm` (per-token
  `mean(-1)` with batched cast/square/rsqrt/scale), adaptive `_tiled_linear`
  L2 tiling (`tile=128` for `in_features > 4096`, `256` otherwise), and
  `expand`-based FP32 `bmm` SDPA without `repeat_interleave`.
- Unified `bmm` and `stage` graph recovery (`GraphReplayBackend`) onto
  per-layer stage CUDA graphs with `bmm` width gating (requiring core widths
  `(2, 3, 8)` and enabling `width=16` only where bitwise-exact), full-width
  end-to-end startup bitwise verification, long-context SDPA probing up to
  `_MAX_GRAPH_CONTEXT` (`fp32_bmm` / `zero_copy` / `contiguous`), in-place
  `extend_verified` for both unconstrained and grammar-constrained history
  recovery, and `torch.inference_mode()`-safe all-ones mask tracking across
  recoveries.
- Reduced CUDA decode, verification, and grammar-mask overhead: skipped unused
  `lm_head` projections on draft and non-final prefill chunks, added
  `last_only` and no-clone `extend_token` (with per-step EOS/stop checking) on
  `GraphDraftCache`, fused greedy selection and FP16 ambiguity checking into a
  single `topk(2)` sync per verification round, cached marshaled native
  `TokenVocabulary` instances, and added zero-allocation
  `fill_blocked_token_mask` and stable scan-ID reuse across dependent-token
  changes in `crates/onyx-grammar` and `onyx_cuda/rust`.

### Packaging

- The native grammar engine moved to the repository's shared
  `crates/onyx-grammar` crate, which the Mac package also uses, and
  `Cargo.lock` moved to the repository root. `onyx_cuda/rust` now holds only
  the Python bindings, so build from a full clone: a copy of `onyx_cuda/`
  alone no longer contains the engine.
- The `dev` extra now includes `email-validator`, which the tests need for
  Pydantic's `EmailStr`.

### Validation

- Clean-environment verification on a Linux RTX 2080 Ti (22 GiB, `sm_75`) on
  December 14, 2026 passed all 91 Rust workspace tests, 1,345 non-GPU Python
  tests, and 30/31 GPU tests (including both `gpu_8b` release-gate tests; the
  small-GPU VRAM guard test skipped with 21.04 GiB free), plus `validate_model`
  (8192 context, 17.97 GiB peak allocated) and live Uvicorn HTTP/SSE checks.
  Self-qualifying graph recovery automatically selected `strategy: "bmm"` on
  `Qwen3-8B` and held the 48-case benchmark at 1.477x exact (1.358x scalar,
  1.746x opt-in `off` with 47/48 parity; `comparison` diverged), matching
  December 9 token for token with 0 graph fallbacks and 17.31 GiB peak
  allocated VRAM.
- Clean-environment verification on Windows 11 (RTX 4050 6 GiB, `sm_89`) on
  December 12-14, 2026 verified `ONYX_VRAM_GUARD` fail-fast on default 8B
  (`0 B` allocated), all 29 decoupled general GPU tests (`2` `gpu_8b` skipped),
  `validate_model` (8192 context), live Uvicorn HTTP/SSE checks, draft CUDA
  graphs, and self-qualifying `stage` graph recovery on `Qwen2.5-1.5B-Instruct`
  + `Qwen2.5-0.5B-Instruct`.
- Batch-1 CUDA speedup verification on December 15, 2026 passed all 93 Rust
  workspace tests (`89` `onyx-grammar`, `2` `onyx_cuda_rust`, `2` `onyx_rust`),
  both `extension-module` checks, and 1,365 non-GPU Python tests on both
  machines. On Linux RTX 2080 Ti (22 GiB, `sm_75`), all 30/31 GPU tests
  (including both `gpu_8b` release gates; small-GPU VRAM guard skipped with
  21.04 GiB free) and `validate_model` (8192 context, 17.70 GiB peak allocated)
  passed; `Qwen3-8B` self-qualified as `strategy: "bmm"` across widths
  `(2, 3, 8, 16)` with `_sdpa_mode="fp32_bmm"` in 21.6 s (down from 52.2 s),
  reaching 1.512x exact on the 48-case benchmark (1.359x scalar, 1.747x opt-in
  `off` with 47/48 parity; 48/48 exact parity matching December 9 token for
  token, 17.04 GiB peak allocated, 0 graph fallbacks, 0 leaks). On Windows 11
  RTX 4050 (6 GiB, `sm_89`), all 29 decoupled general GPU tests (`2` `gpu_8b`
  skipped) passed and the 48-case `1.5B + 0.5B` benchmark reached 1.235x exact
  `stage` (1.019x scalar, 1.719x opt-in `off` with 47/48 parity; 48/48 exact
  parity, 15.1 s setup, 4.21 GiB peak allocated, 0 fallbacks, 0 leaks).
- Batch-2 CUDA speedup verification on December 15, 2026 passed all 93 Rust
  workspace tests (`89` `onyx-grammar`, `2` `onyx_cuda_rust`, `2` `onyx_rust`),
  `cargo check --workspace`, and 1,373 non-GPU Python tests on both machines.
  On Linux RTX 2080 Ti (22 GiB, `sm_75`), 31/32 GPU tests (including both
  `gpu_8b` release gates; small-GPU VRAM guard skipped) and 8,192-context
  `validate_model` runs passed for both `Qwen2.5-0.5B-Instruct` (`17.71 GiB`
  peak allocated) and `Qwen3-0.6B` (`18.46 GiB` peak allocated, `0.0` max
  replay diff); the 48-case `Qwen3-8B` benchmark reached **1.969x** exact `bmm`
  (`1.679x` scalar, **2.335x** opt-in `off` with 47/48 parity; 48/48 exact
  parity, `17.04 GiB` peak allocated, `0` fallbacks, `0` leaks, all 8
  categories improved and zero long cases slower than target-only) with
  `Qwen2.5-0.5B-Instruct`, and **1.974x** exact `bmm` (`1.686x` scalar,
  `2.318x` `off`, 48/48 exact parity, `17.80 GiB` peak allocated, `4,608` draft
  capacity, `0` fallbacks) with `Qwen3-0.6B`. Canonical `bmm` verification on
  `sm_75` was verified bitwise-exact across widths `(2..32)` but measured
  `2.58x` slower than eager (`86.35 ms` vs. `33.41 ms` at `w=4`) and not
  adopted. On Windows 11 RTX 4050 (6 GiB, `sm_89`), all 30 decoupled general
  GPU tests (`2` `gpu_8b` skipped) passed and the 48-case `1.5B + 0.5B`
  benchmark reached **1.283x** exact `stage` (`1.030x` scalar, **1.855x**
  opt-in `off` with 47/48 parity; 48/48 exact parity, `15.6 s` replay setup,
  `4.22 GiB` peak allocated, `0` fallbacks, `0` leaks).
- Sampled speculation and the faster graph setup were verified on December 30,
  2026 on both machines, which passed all 93 Rust workspace tests and 1,401 non-GPU
  Python tests. On Linux RTX 2080 Ti (22 GiB) with the default 8B pair, 34/35 GPU
  tests (small-GPU VRAM guard skipped), `validate_model`, and a 33-check live-server
  smoke test passed. The 48-case benchmark at temperature 0.7 and `top_p` 0.8
  reached **2.163x** over target-only sampling with 45/48 outputs equal to it, and
  greedy results were unchanged (1.967x exact `bmm`, 1.682x scalar, 48/48 outputs
  matching December 15 token for token). On Windows 11 RTX 4050 (6 GiB) with the
  `1.5B + 0.5B` pair, 33 GPU tests (`2` `gpu_8b` skipped) passed and the same sampled
  benchmark reached **1.681x** with 44/48 outputs equal.

## 0.2.0 - 2026-12-07

Wider JSON Schema support: Pydantic models with nested models, optional
fields, literals, and unions, whole-number ranges, and `$schema` are now
accepted. An omitted `max_tokens` now fits a long prompt, and a greedy request
with `n` above 1 generates once. Models and request fields are unchanged.

### Features

- JSON Schemas now accept `$ref` to definitions in `$defs` or `definitions`,
  `const`, and `anyOf`. Pydantic models with nested models, optional fields,
  enums, and single-value literals previously returned HTTP 400. Recursive
  definitions still do. `docs/api.md` lists the rules.
- Choices between similar values, such as two kinds of object, are now accepted
  as `anyOf`, or as `oneOf` if its branches exclude each other. This includes
  Pydantic unions of models, with or without a discriminator.
- Whole numbers now accept `minimum`, `maximum`, `exclusiveMinimum`, and
  `exclusiveMaximum`. Ranges on `number` still return HTTP 400.
- A schema may name its dialect with `$schema`, as schemas made by Zod do, if it
  is JSON Schema draft 2020-12, 2019-09, or draft-07.

### Fixes

- A schema type list that names `integer` before `number`, such as
  `["integer", "number"]`, now allows fractions and exponents. A digit
  previously started an integer-only number, so values such as `2.25` could
  not be generated. `["number", "integer"]` was not affected.

### Changes

- Finding the tokens a JSON Schema allows is faster where it allows few of them,
  such as after a value: about 1 ms instead of 20 ms in two measured cases.
- An omitted `max_tokens` now shrinks to the room a long prompt leaves.
  Before, a prompt longer than the context limit minus 1024 tokens returned
  HTTP 422 even though the client had not asked for 1024 tokens. A
  `max_tokens` the client sets is never changed.
- A request with temperature 0 and `n` above 1 generates once and repeats
  the choice. Every greedy choice is the same, and each one used to cost a
  full generation. Usage still counts the tokens of every choice.

### Validation

- The full suite passed all 1339 tests on a Linux RTX 2080 Ti (22 GiB) on
  December 7, 2026, with 57 native Rust tests.
- The benchmark gave 1.478x over target-only with graph recovery and 1.356x
  with scalar recovery, against 1.492x and 1.370x on September 28. Every
  output matched target-only. JSON cases were 2.146x, up from 2.112x. The other
  categories were about 1-2% lower, including ones these changes do not touch;
  other work on the machine used about one CPU core during the run.

### Known limitations

- The default model pair needs about 22 GiB of VRAM. Quantization and CPU or
  disk offload are not supported.
- Graph recovery is qualified only on a Linux RTX 2080 Ti; elsewhere it falls
  back to scalar recovery. Draft graphs have not been validated on a Windows GPU.
- Positive temperature samples from the target alone, without speculation.
- The API is not a drop-in OpenAI replacement: unsupported request fields
  return HTTP 422. `docs/api.md` lists the accepted fields.
- JSON Schema support is a subset. `format`, `allOf`, `multipleOf`, ranges on
  `number`, recursive definitions, and `additionalProperties` schemas, as in a
  typed Pydantic `dict`, return HTTP 400. Generated objects contain only
  declared properties, so an untyped `dict` field is always `{}`.
  `docs/api.md` lists the rules.
- A `regex` uses Rust regex syntax, in which `\d` and `\w` also match non-ASCII
  digits and letters. A schema `pattern` accepts a portable subset, listed in
  `docs/api.md`, with ASCII `\d` and `\w` as JSON Schema specifies. Neither
  supports lookaround or backreferences; they return HTTP 400.
- One inference worker serves trusted local clients; there is no
  authentication.
- The `/demo` page loads its fonts from Google Fonts and falls back to system
  fonts offline.
- No prebuilt wheels are published. Source builds need Rust, plus the MSVC
  toolchain on Windows.

## 0.1.3 - 2026-10-15

A fix for schema strings that could end generation with an error partway
through an escape. Models, defaults, and request fields are unchanged.

### Fixes

- A schema string no longer accepts a partial `\u` escape that can only end
  as a lone surrogate. In a string without a `pattern`, generation could
  previously write `\uDC` and another hex digit, after which no token was
  valid, and the request ended with an error. Strings with a `pattern`
  already refused these escapes.

### Validation

- The full suite passed all 916 tests on a Linux RTX 2080 Ti (22 GiB) on
  October 15, 2026, with 55 native Rust tests.
- Greedy output that completed before is unchanged. The benchmark was not
  rerun.

### Known limitations

- The default model pair needs about 22 GiB of VRAM. Quantization and CPU or
  disk offload are not supported.
- Graph recovery is qualified only on a Linux RTX 2080 Ti; elsewhere it falls
  back to scalar recovery. Draft graphs have not been validated on a Windows GPU.
- Positive temperature samples from the target alone, without speculation.
- The API is not a drop-in OpenAI replacement: unsupported request fields
  return HTTP 422. `docs/api.md` lists the accepted fields.
- A `regex` uses Rust regex syntax, in which `\d` and `\w` also match non-ASCII
  digits and letters. A schema `pattern` accepts a portable subset, listed in
  `docs/api.md`, with ASCII `\d` and `\w` as JSON Schema specifies. Neither
  supports lookaround or backreferences; they return HTTP 400.
- One inference worker serves trusted local clients; there is no
  authentication.
- The `/demo` page loads its fonts from Google Fonts and falls back to system
  fonts offline.
- No prebuilt wheels are published. Source builds need Rust, plus the MSVC
  toolchain on Windows.

## 0.1.2 - 2026-10-14

A fix for schema strings that combine `pattern` with `minLength`, and the
license text in the source package. Models, defaults, and request fields are
unchanged.

### Fixes

- A schema `pattern` with a `minLength` now allows only characters after which
  the string can still match at an allowed length. For `^(A|BBB)$` with
  `minLength: 2`, generation could previously write `A`, which matches but is
  too short and cannot grow, and then end with an error. A `pattern` that
  cannot match within its `minLength` and `maxLength`, such as `^[A-Z]{3}$`
  with `minLength: 5`, now returns HTTP 400. This removes the known limitation
  listed for 0.1.1.

### Packaging

- The source distribution now includes the MIT license text, and the
  package README links to it. Before, the package declared the MIT license
  but shipped without the file.

### Validation

- The full suite passed all 902 tests on a Linux RTX 2080 Ti (22 GiB) on
  October 14, 2026, with 53 native Rust tests. A test review removed checks
  that could not fail and one duplicate test; no coverage changed.
- Greedy output that completed before is unchanged. The benchmark was not
  rerun.

### Known limitations

- The 0.1.0 limitations still apply. The accepted request fields they refer
  to are listed in `docs/api.md`.

## 0.1.1 - 2026-10-13

Fixes for requests that could break the server or never finish, and a shorter
README. Models, defaults, and request fields are unchanged.

### Fixes

- A generation result's `past_key_values` now always holds the prompt and every
  returned token but the last. A stop sequence, or during speculation an
  accepted EOS or grammar-completing draft token, previously left extra tokens
  in it. Output tokens were never affected, and the API does not expose the
  cache.
- A positive temperature below about 1e-37 no longer produces NaN sampling
  probabilities. On CUDA these tripped a device-side assert that left every
  later request in the process failing until a restart.
- A `regex` now allows only tokens after which a match is still reachable. A
  branch that can never match, such as `b$c` in `a|b$c`, previously failed
  partway through generation, and a regex that can never match, such as `a$b`,
  failed only after the prompt prefill; it now returns HTTP 400 up front.
- A schema `pattern` without `maxLength` now allows only characters after which
  the string can still match. A string such as `"X` for the pattern `^AB` could
  previously never close, so generation ran to `length`. A `pattern` that can
  never match, or cannot match within its `maxLength`, now returns HTTP 400
  instead of generating until `length`.

### Documentation

- The CUDA README is now a short overview: the demo, one results table, a new
  "How it works" section, setup, and a first request. The API reference moves
  to `docs/api.md`, and benchmark method, history, and validation move to
  `docs/performance.md`.
- The API reference lists the supported JSON Schema keywords and which request
  errors return HTTP 400 rather than 422.
- The performance page breaks the 48-case benchmark down by workload category
  for both recovery modes, with each category's prompts.

### Cleanup

- Removed the unused `fallback_reason` from graph recovery, left over from
  when running out of memory closed the recovery graphs.

### Validation

- The full suite passed 881 tests on a Linux RTX 2080 Ti (22 GiB) on
  October 12, 2026, with 51 native Rust tests.
- Greedy output that completed before is unchanged. The benchmark was not
  rerun.

### Known limitations

- The 0.1.0 limitations still apply.
- A `minLength` longer than any string a `pattern` can match is not rejected
  up front, and generation ends with an error when it reaches that point.

## 0.1.0 - 2026-10-08

First tagged release of the NVIDIA CUDA implementation.

### Features

- Regex and JSON Schema constraints enforced during generation by a native Rust
  engine. JSON Schema support is a checked subset; completed JSON is validated
  again before it is returned.
- Grammar-aware speculative decoding with a Qwen2.5-0.5B-Instruct draft and a
  Qwen3-8B target in FP16, three draft tokens per round. Greedy output matches
  the target running alone token for token, including the finish reason.
- CUDA graphs for draft steps, and graph-based numerical recovery on the
  validated GPU.
- An OpenAI-style `/v1/chat/completions` API with SSE streaming, `/v1/models`,
  and a status endpoint at `/`. Responses carry `onyx_metrics`, and
  `"speculative": false` runs the target alone for side-by-side comparisons.
- A `/demo` race page that plays target-only and speculative runs side by side.
- `python -m onyx_cuda.benchmark` for speed comparisons, and `preflight` and
  `validate_model` for qualifying other models.

### Validation

- The full suite passed 848 tests on a Linux RTX 2080 Ti (22 GiB) on
  October 6, 2026, with 48 native Rust tests.
- Windows CI builds the package and runs the Rust and non-GPU Python tests.
- Across 48 benchmark cases, speculation ran 1.492x faster than the target alone
  in aggregate (1.370x with scalar recovery), with identical output.

### Known limitations

- The default model pair needs about 22 GiB of VRAM. Quantization and CPU or
  disk offload are not supported.
- Graph recovery is qualified only on a Linux RTX 2080 Ti; elsewhere it falls
  back to scalar recovery. Draft graphs have not been validated on a Windows GPU.
- Positive temperature samples from the target alone, without speculation.
- The API is not a drop-in OpenAI replacement: unsupported request fields
  return HTTP 422. See the README for the accepted fields.
- One inference worker serves trusted local clients; there is no
  authentication.
- The `/demo` page loads its fonts from Google Fonts and falls back to system
  fonts offline.
- No prebuilt wheels are published. Source builds need Rust, plus the MSVC
  toolchain on Windows.
