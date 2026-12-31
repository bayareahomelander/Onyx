# Onyx CUDA

The NVIDIA CUDA implementation of [Onyx](../README.md) constrains LLM output to a
regex or a JSON Schema as it generates, and speeds generation up with
grammar-aware speculative decoding. Greedy output matches the target model
running alone, token for token. It serves an OpenAI-style chat-completions API
with streaming on Windows and Linux.

## Demo

Each clip is the [`/demo` race page](#example) on an RTX 2080 Ti: one prompt, run
with Qwen3-8B alone and then with Onyx, played side by side from 0 s. Every token
is a mark at its arrival time. Onyx's tokens arrive a verification round at a
time, and both outputs match exactly.

**Python function**, free-form text:

https://github.com/user-attachments/assets/e968cfb6-7441-493a-926c-339722f6077a

**JSON array**, constrained by a JSON Schema:

https://github.com/user-attachments/assets/fbf48128-64d8-4d2d-a8bb-2c6fb6b0d824

**32 digits**, constrained by the regex `[0-9]{32}`:

https://github.com/user-attachments/assets/9b61be46-bc80-4251-b244-2369a3432fec

## Measured performance

On a Linux RTX 2080 Ti, across a fixed 48-case benchmark, Onyx generated 1.97x
faster in aggregate than Qwen3-8B alone, and every output matched the target
alone token for token, including the finish reason:

| Workload | Cases | Speedup over target-only |
| --- | ---: | ---: |
| Code | 6 | 4.72x |
| JSON Schema output | 4 | 3.87x |
| Regex-constrained output | 4 | 3.48x |
| Information extraction | 6 | 2.43x |
| Original mixed prompts | 9 | 1.96x |
| Output that changes pattern | 3 | 1.95x |
| Prose | 8 | 1.47x |
| Short replies | 8 | 1.15x |
| **All cases** | **48** | **1.97x** |

Constrained baselines enforce the same regex or schema, so these figures measure
the gain from speculation alone. Five cases remain slower than target-only, all
replies of one to three tokens, by at most 20 ms. Sampled at temperature 0.7 with
`top_p` 0.8, the same cases ran 2.16x faster than sampling from Qwen3-8B alone.
[Performance details](docs/performance.md) cover the method, scalar-recovery and
sampling results, history, and validation.

## How it works

- **Draft, then verify.** Each round, the Qwen2.5-0.5B draft keeps proposing
  tokens while it stays confident: it stops once the product of its top-token
  probabilities falls below 0.35, or at 23 tokens. When the last five tokens also
  appear earlier in the prompt or output, the tokens that followed them there are
  proposed instead, without running the draft, and a token the grammar forces
  needs no draft step. The Qwen3-8B target scores the current token and every
  proposal in one forward pass, keeps the longest prefix it agrees with, and adds
  its own next token, so a round emits 1 to 24 tokens. Both KV caches are then
  cropped back to the accepted tokens.
- **The target decides every token.** Greedy output therefore matches the target
  running alone, token for token and including the finish reason, and real-model
  tests check it. At a positive temperature the target samples every token
  itself, and a proposal is accepted only where it is the sampled token, so
  speculation does not change the distribution.
- **FP16 near-ties are repaired.** Scoring several positions in one batch can round
  differently from one-token decoding. In a greedy request, when the two best
  eligible scores at a position are within FP16 rounding of each other, Onyx
  recomputes them with one-token steps from a clean checkpoint cache. CUDA graphs
  replay the emitted history, constrained or not, in blocks of up to 16 tokens
  once startup checks show they match one-token steps bitwise on the GPU, as they
  do on the tested RTX 2080 Ti and RTX 4050.
- **The draft runs as CUDA graphs.** The draft's decoder step is reimplemented over
  its own weights with a static KV cache and captured as CUDA graphs, with fused
  Triton kernels inside them on Linux. On the RTX 2080 Ti this cuts draft time
  from about 8.7-8.9 ms to 2.5-2.7 ms per token (4.2-4.6 ms with the plain
  PyTorch graphs that Windows uses). The draft prefills the prompt only after the
  target picks the first token, so speculation adds almost nothing to time to
  first token.
- **Grammar masks live on the GPU.** A Rust engine (regex DFAs and a stack-based JSON
  Schema parser, exposed through PyO3) works out which tokens are legal in each
  grammar state from the target tokenizer's raw bytes. Its scans are cached by
  grammar state and reused as GPU masks, and both models select only legal tokens.

## Requirements

- Windows or Linux x64 and Python 3.12
- An NVIDIA GPU with approximately **22 GiB VRAM** for the default models, and a driver compatible with CUDA 12.4 PyTorch
- Rust for source builds; on Windows, the MSVC toolchain and Visual Studio C++ Build Tools

Both models and their caches must fit on the GPU. Quantization and CPU/disk
offloading are not supported. No prebuilt Windows release is published.

## Setup

### Windows

From the repository root, in PowerShell:

```powershell
cd onyx_cuda
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pip==26.1.2
.\.venv\Scripts\python.exe -m pip install -c requirements-validation.txt torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -c requirements-validation.txt -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn onyx_cuda.server:create_app --factory --host 127.0.0.1 --port 8000
```

### Linux

From the repository root, with Python 3.12 and Rust installed:

```sh
cd onyx_cuda
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install pip==26.1.2
python -m pip install -c requirements-validation.txt torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c requirements-validation.txt -e ".[dev]"
python -m uvicorn onyx_cuda.server:create_app --factory --host 127.0.0.1 --port 8000
```

Model weights download on first startup. Use one worker and trusted local
clients; stop with Ctrl+C. One inference worker reuses CUDA workspaces and
serializes GPU execution; extra Uvicorn workers would duplicate both models.

## Example

In another terminal on Linux:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"onyx-speculative","messages":[{"role":"user","content":"Generate a product code."}],"regex":"[A-Z]{3}-[0-9]{4}","max_tokens":16}'
```

Or in another PowerShell window on Windows:

```powershell
$body = @{
    model = "onyx-speculative"
    messages = @(@{ role = "user"; content = "Generate a product code." })
    regex = "[A-Z]{3}-[0-9]{4}"
    max_tokens = 16
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body $body
```

The [API reference](docs/api.md) covers JSON Schema constraints, streaming,
request fields, errors, metrics, defaults, and settings.

Open `http://127.0.0.1:8000/demo` while the server runs to race both modes on a
preset prompt: the page runs the target alone, then speculation, and plays the two
runs side by side with each token placed at its arrival time. Opened as a local
file, the page plays recorded sample runs instead.

## Structure

```text
src/onyx_cuda/  CUDA inference, token selection, and API
rust/           PyO3 bindings over the shared ../crates/onyx-grammar engine
tests/          Unit, API, and real-GPU tests
docs/           API reference and performance details
```

## License

[MIT](LICENSE).
