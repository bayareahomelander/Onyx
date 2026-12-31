# Onyx

Onyx generates structured LLM output by enforcing regex and supported JSON
Schema constraints during token generation. It provides an OpenAI-style
chat-completions API, streaming, and grammar-aware speculative decoding.

See the [CUDA demo videos](onyx_cuda/README.md#demo) of Qwen3-8B alone racing
Onyx on the same prompts, with identical output.

There are two independent Python packages sharing one Rust grammar engine:

| Platform | Runtime | Setup |
| --- | --- | --- |
| macOS / Apple Silicon | MLX | [Mac setup below](#mac-setup) |
| Windows or Linux / NVIDIA GPU | PyTorch + CUDA | [CUDA setup](onyx_cuda/README.md) |

## Setup

Clone the repository, then follow the instructions for your platform:

```sh
git clone https://github.com/bayareahomelander/Onyx.git
cd Onyx
```

### Mac setup

Requires Apple Silicon with Metal GPU access, Python 3.12, and Rust.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip "maturin>=1.4,<2.0"
python -m pip install -e ".[server]"
python -m maturin develop --release
python -m uvicorn onyx.server:app --host 127.0.0.1 --port 8000
```

For NVIDIA CUDA setup, model selection, and benchmarks, see the
[Onyx CUDA README](onyx_cuda/README.md).

The CUDA implementation pairs a Qwen3-8B FP16 target with a Qwen2.5-0.5B draft
on a 22 GiB GPU. The draft runs as CUDA graphs and keeps proposing tokens, up to
23 a round, while it stays confident. On the validated RTX 2080 Ti, where graph
recovery is the default, it achieved **1.973x aggregate target-only speed**
across 48 cases (**1.682x** with scalar recovery), with outputs identical to
target-only generation. Sampled requests ran **2.163x** as fast as target-only
sampling at temperature 0.7. Preparing the graphs adds about 3 seconds of
startup; see
[CUDA performance and limitations](onyx_cuda/README.md#measured-performance).

## Example

With the Mac server running, request a constrained product code:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"onyx-speculative","messages":[{"role":"user","content":"Generate a product code."}],"regex":"[A-Z]{3}-[0-9]{4}","max_tokens":16}'
```

Both editions accept `json_schema` for structured JSON and `stream: true` for
streaming. See the [Windows PowerShell example](onyx_cuda/README.md#example).
A token budget may leave output incomplete. Check the finish reason before using
constrained output; see the [Windows example](onyx_cuda/README.md#example).

## Mac API contract

The default Mac model pair remains the 4-bit 0.5B draft / 1.5B target. Selecting
`onyx-speculative-8b` loads the 8B target lazily. Both API modes still use gamma 4.
The target's tokenizer formats, encodes and decodes every request, so the 8B
target gets Qwen3's chat template with thinking turned off; the Qwen2.5 draft
reads the same token IDs. A pair whose shared token IDs name different tokens
fails to load.
These API changes do **not** alter the independent CUDA service contract.

`stop` takes a list of non-empty strings. It cannot be combined with `regex`
or `json_schema` and returns HTTP 422, as on CUDA: the constraint decides when
output is complete. Once the output
matches but could still grow, such as `[0-9]+` after one digit, the model may
end it with EOS (finish reason `stop`). A match that cannot grow ends it with
finish reason `grammar_complete`. Set
`ONYX_API_DOCS=0` before startup to turn off the interactive API docs at `/docs`.

Completed `json_schema` output (any finish reason but `length`) is validated
against the schema before it is returned. A failed check, like any unexpected
error, returns HTTP 500 `Internal server error` (streamed: a `server_error`
event), with details only in the server log. A request the engine cannot
satisfy, such as an invalid pattern, returns HTTP 400 with the reason
(streamed: `invalid_request`).

Requests outside these bounds return HTTP 422. Each bound is set at startup by
its environment variable:

| Bound | Variable | Default |
| --- | --- | ---: |
| `max_tokens` | `ONYX_MAX_OUTPUT_TOKENS` | 4096 |
| Messages | `ONYX_MAX_MESSAGES` | 128 |
| Message content characters, in total | `ONYX_MAX_PROMPT_CHARS` | 32768 |
| `stop` strings | `ONYX_MAX_STOP_SEQUENCES` | 4 |

At most `ONYX_MAX_ACTIVE_REQUESTS` (default 8) chat completions may be
generating or waiting for a model at once; more return HTTP 429 with
`Retry-After: 1`.

For Mac development tests, install `python -m pip install -e ".[server,dev]"`
and run `python -m pytest tests`. The HTTP contract tests use fake engines;
the generation-loop unit tests use simulated MLX operations. They do not
replace inference and native grammar validation on Apple Silicon.

## Mac benchmarks

These benchmarks used Apple Silicon and 4-bit quantized Qwen models. Their
scripts are in [`benchmarks/mac/`](benchmarks/mac); after the Mac setup, run
one from the repository root, such as
`python benchmarks/mac/run_speculative_grammar.py`.

### Grammar-aware speculative decoding

| Target | Baseline | Grammar-aware draft | Speedup |
| --- | ---: | ---: | ---: |
| 1.5B | 73.5 tokens/s | 69.2 tokens/s | 0.94× |
| 8B | 15.6 tokens/s | 22.6 tokens/s | **1.45×** |

For the `[0-9]{4}` grammar, reported draft acceptance increased from **75%**
with an unconstrained draft to **100%** with a grammar-aware draft, for both
target sizes. Speculation was slower than baseline with the 1.5B target.

### Experimental adaptive gamma

This 8B benchmark used the `[0-9]{32}` constraint. Warmup runs were excluded
from the reported averages.

| Configuration | Throughput | Speedup over baseline | Acceptance |
| --- | ---: | ---: | ---: |
| Target-only | 21.9 tokens/s | 1.00× | — |
| Fixed gamma 2 | 25.3 tokens/s | 1.16× | 93.8% |
| Fixed gamma 4 | 29.1 tokens/s | 1.33× | 88.2% |
| Fixed gamma 8 | 27.6 tokens/s | 1.26× | 78.9% |
| Adaptive gamma | 29.2 tokens/s | **1.34×** | 88.2% |

The adaptive controller started at gamma 4 with bounds of 1–8, averaged 4.2,
and finished at 8. It essentially matched fixed gamma 4 on this forced-digits
workload; these figures do not establish a general adaptive advantage.

## Repository structure

```text
crates/onyx-grammar/  Shared pure-Rust regex and JSON Schema grammar engine
onyx/                 Apple Silicon inference and API
rust/                 Apple Silicon package's PyO3 bindings over onyx-grammar
examples/             Python usage examples
tests/                Apple Silicon tests
benchmarks/mac/       Apple Silicon benchmark scripts
onyx_cuda/            NVIDIA CUDA package: Python source, PyO3 bindings, tests, and docs
```

## License

[MIT](LICENSE).
