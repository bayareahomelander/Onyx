# Onyx CUDA API reference

The server from the [README](../README.md#setup) serves
`POST /v1/chat/completions`, `GET /v1/models`, a status endpoint at `GET /`, and
the `/demo` race page. See the [README example](../README.md#example) for a first
request.

## Requests

The API follows OpenAI's request and response shapes but is not a drop-in
replacement. Messages take plain-string `content` with the `system`, `user`, and
`assistant` roles. Besides `model` and `messages`, requests accept `max_tokens`
(or `max_completion_tokens`), `temperature`, `top_p`, `seed`, `n` (up to four,
without streaming), `stop`, `stream`, and `response_format` (`text` or
`json_schema`), plus Onyx's `regex`, `json_schema`, `compact_json`,
`enable_thinking`, and `speculative`. Any other field, such as `tools`,
`stream_options`, or `presence_penalty`, returns HTTP 422 instead of being
ignored.

The API allows up to 4096 output tokens within an 8192-token prompt-plus-output
budget by default; see [Settings](#settings) to change the limits. An omitted
`max_tokens` shrinks to the room a long prompt leaves, while an explicit one
that does not fit returns HTTP 422. With temperature 0 every choice is the same,
so a request with `n` above 1 generates once and repeats the choice.

## Constraints

Use `regex` for a regular expression and `json_schema`, or `response_format` with
`type: "json_schema"`, for JSON. Constrained output ends with
`finish_reason: "stop"` once it fully matches and either cannot be extended or the
model chooses to end it, so open-ended patterns such as `[0-9]+` are not cut off
at their first match. Partial output has `finish_reason: "length"` and may not
satisfy the constraint. Custom `stop` strings cannot be combined with regex or
JSON Schema constraints; these combinations return HTTP 422.

JSON Schema support is a checked subset: `type` (a name or a list of names),
`properties`, `required`, boolean `additionalProperties`, `items`, `enum`,
`const`, `anyOf`, `oneOf`, `$ref`, `pattern`, `format`, `minLength`/`maxLength`,
`minItems`/`maxItems`, `minimum`/`maximum`, and
`exclusiveMinimum`/`exclusiveMaximum`, plus the annotations `title`,
`description`, `default`, `examples`, and `$comment`. Other keywords, such as
`allOf` or `multipleOf`, are rejected rather than ignored.

- **`$ref`** must name a definition at the top of the schema, as
  `#/$defs/<name>` or `#/definitions/<name>`. A definition that contains itself
  is rejected, as is a schema whose references expand to more than 10,000
  schemas and enum values or nest more than 127 levels deep.
- **`anyOf`** branches may start the same way, such as two kinds of object, or a
  fixed string and any string. Output may follow any branch that still fits. At
  most 64 branches may allow the same kind of value (objects, lists, strings, or
  numbers), counting the branches of unions nested inside them. Fixed values
  (`enum` or `const`) together count as one branch.
- **`oneOf`** works like `anyOf`, but no value may match two branches, so a schema
  is rejected unless Onyx can tell that its branches exclude each other. Objects
  do if a property that either one requires has fixed values that differ, such as
  `"kind": "cat"` and `"kind": "dog"`. Strings do if their formats differ, except
  that a `hostname` can also be a `date`, `duration`, `ipv4`, or `uuid`. A `oneOf`
  has at most 1,000 branches.
- **`discriminator`** may stand beside `oneOf` or `anyOf`, as in schemas made by
  Pydantic. Every branch must be an object that declares the property it names,
  and output always includes that property. Its `mapping` is not used.
- **`$ref`, `anyOf`, and `oneOf`** can stand beside annotations, but not beside
  other keywords or each other.
- **`format`** can be `date`, `time`, `date-time`, `duration`, `email`,
  `hostname`, `ipv4`, `ipv6`, or `uuid`. Any other, such as `uri`, is rejected.
  Generated values follow the JSON Schema definition of the format, except that
  they leave out what Pydantic 2 types such as `datetime` and `EmailStr` do not
  parse:
  - `time` and `date-time` always end in `Z` or an offset such as `+02:00`, which
    the standard requires and Pydantic's `NaiveDatetime` refuses. Seconds have at
    most nine decimal places and are never leap seconds. Years start at 0001.
  - `duration` has whole numbers and skips no unit between two others:
    `PT1H0M5S`, not `PT1H5S`. Numbers have up to six digits, or eight for
    seconds.
  - `email` is a plain address, without a quoted name or an IP address. Its domain
    has a dot, ends in a letter, and is not under `.arpa`, `.invalid`, `.local`,
    `.localhost`, `.onion`, or `.test`.
  - `hostname`, and the domain of an `email`, has no internationalized parts
    (`xn--...`), which Onyx cannot check.

  Values that a schema lists in `enum` or `const` only have to follow the
  standard. A `format` can stand beside `pattern`, `minLength`, and `maxLength`;
  a schema is rejected if they leave nothing to generate.
- **Number ranges** work with `integer`, including `["integer", "null"]`, but
  not with `number`. Bounds must be 64-bit whole numbers. Each digit must leave
  some number in range reachable, so with a `minimum` of 18 and no `maximum`, a
  number that starts as `12` must grow, for example to `120`. A `maximum`
  prevents such jumps past it.
- **`$schema`** may appear at the top of the schema and must name JSON Schema
  draft 2020-12, 2019-09, or draft-07.

Blank space before and inside a generated document is limited, except within
strings: at most two spaces, tabs, or line breaks in a row, plus four for each
object or list they are in. That leaves room for a line break and up to four
spaces of indentation per level. JSON itself sets no limit, and a model could
otherwise repeat blank space until `max_tokens`.

Keys and strings in a generated document hold printable ASCII characters as they
are, never as `\u` escapes: `"name"`, not `"\u006eame"`. The exceptions are `"` and
`\`, which JSON requires to be escaped. JSON allows an escape for any character, and
a model could otherwise switch to them wherever the schema forces a letter, at
several tokens each. Line breaks, other control characters, and non-ASCII characters
can still be escaped, and `/` can be written as `\/`.

Generated objects contain only declared properties, however
`additionalProperties` is set. A schema `pattern` matches anywhere in the
string, as JSON Schema specifies, while a `regex` constraint must match the
whole output. A `regex` uses Rust regex syntax, in which `\d` and `\w` also
match non-ASCII digits and letters. A `pattern` accepts a portable subset with
JSON Schema's meanings: `\d` and `\w` are ASCII, and `.` does not match line
breaks. Escapes other than `\d`, `\D`, `\w`, `\W`, `\n`, `\r`, `\t`, `\f`, and
escaped punctuation (such as `\s`), character-class set operations, nested
classes, a `]` at the start of a class unless escaped as `\]`, and groups
other than ordinary and noncapturing ones are rejected.
Neither form supports lookaround or backreferences. Both allow only tokens
after which a match is still reachable, and for a `pattern` only at a length
within the string's `minLength` and `maxLength`. A `regex` that can never
match, or a `pattern` that cannot match within its string's `minLength` and
`maxLength`, is rejected before generation.

## Sampling

A positive `temperature` samples each token from the target, within the `top_p`
nucleus. Speculation works here too: the draft proposes its most likely tokens,
and a proposal is accepted where the target samples the same token, which leaves
the distribution unchanged. If the samples reject too many proposals, which is
common at temperatures of about 1.5 and above, the target finishes the request
alone.

A `seed` reproduces the output of a repeated request. With `"speculative": false`
the same seed usually gives the same output as well, but FP16 rounding sometimes
changes a sampled token between the two modes (about one in a thousand in
benchmarks), and the text after it then differs.

## Streaming and metrics

Set `stream: true` for SSE. For live output on Linux, pass `-N` to `curl`. In
PowerShell, set `stream = $true` before converting the body to JSON:

```powershell
$body | curl.exe --no-buffer http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@-"
```

Generated text is in `choices[0].delta.content`. For constrained JSON, wait for
a successful `stop` finish event; `[DONE]` alone is insufficient. The finishing
chunk also carries `usage` and `onyx_metrics`, as non-streaming responses do:
time to first token, total generation time, decode rate, whether speculation ran,
and for speculative requests the acceptance rate and verification rounds.

## Comparing modes

To compare both modes on one server, send `"speculative": false` to run the
target alone for that request; omitting the field follows the server setting.
`"speculative": true` returns HTTP 422 when the server runs the target alone
(`ONYX_SPECULATIVE_GAMMA=0`). The `/demo` page uses this to race both modes on a
preset prompt.

## Errors

Unknown fields, unsupported option combinations, and token budgets beyond the
limits return HTTP 422. A regex that does not compile or can never match, an
unsupported JSON Schema or one whose `pattern` or `format` cannot match within its
`minLength` and `maxLength`, or an unknown `model` returns HTTP 400. Requests
beyond the active-request limit receive HTTP 429. Request errors use FastAPI's
`detail` body rather than OpenAI's `error` object; an error during a stream arrives
as an `error` object followed by `[DONE]`.

## Defaults

| Setting | Default |
| --- | --- |
| Target / draft | Pinned Qwen3-8B / Qwen2.5-0.5B-Instruct, FP16 |
| Decoding | Speculation for greedy and sampled requests, the draft proposing up to 23 tokens a round while it stays confident |
| Draft decoding | CUDA graphs for FP16 Qwen2 and Qwen3 drafts, with fused Triton kernels on Linux; ordinary forward otherwise |
| Thinking | Disabled |
| Context / maximum output | 8192 tokens including prompt / 4096 output tokens |
| Numerical recovery | For greedy requests: self-qualifying graph recovery on supported Qwen2/Qwen3 CUDA targets, scalar fallback elsewhere |

No model overrides are needed for the default setup.

Draft graphs replay each draft step of one or two tokens as one CUDA graph over
the draft's own weights; after a fully accepted round, one two-token step
consumes the last proposal and the next token together. The target still
verifies every proposed token, so they change speed, not output. Set
`ONYX_DRAFT_BACKEND=eager` to use the ordinary draft forward.

Graph recovery processes unconstrained emitted history in multi-token blocks
with CUDA graphs (`bmm` where tiled `bmm` matches scalar `F.linear` bitwise,
such as Turing `sm_75`, or exact `M=1` per-layer stage graphs elsewhere), and
verifies bitwise equality on both logits and KV caches against scalar decoding
at startup. The default (`auto`) enables it on any supported FP16 Qwen2/Qwen3
CUDA target (Linux or Windows) that passes startup verification; if unsupported,
unverified, or out of memory during setup, the server starts with scalar
recovery and `GET /` reports why. Set `ONYX_REPLAY_BACKEND=scalar` to disable
graph recovery while keeping exact scalar recovery, `graph` to require verified
graph recovery at startup, or `off` to explicitly disable numerical recovery
(trades strict 1-ULP FP16 tie parity with target-only for zero replay cost).
Recovery beyond 6144 tokens of context uses scalar steps: each graph block
briefly holds an extra copy of the KV cache, which can exceed GPU memory
alongside the draft graphs.

## Settings

Set environment variables in the server's terminal before startup:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ONYX_TARGET_MODEL`, `ONYX_DRAFT_MODEL` | `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model IDs |
| `ONYX_TARGET_REVISION`, `ONYX_DRAFT_REVISION` | Pinned revisions | Commit hashes for custom models |
| `ONYX_SPECULATIVE_GAMMA` | `3` | Draft tokens per step; `0` selects target-only generation |
| `ONYX_DRAFT_BACKEND` | `graph` | `eager` uses the ordinary draft forward |
| `ONYX_REPLAY_BACKEND` | `auto` | `scalar` disables graph recovery; `graph` requires startup-verified graph recovery; `off` disables numerical recovery (opt-in, trades 1-ULP tie parity for zero replay cost) |
| `ONYX_VRAM_GUARD` | `on` | Fails fast before loading weights when estimated FP16 weights exceed free CUDA VRAM; set to `off` to bypass |
| `ONYX_MAX_CONTEXT_TOKENS` | `8192` | Prompt plus requested output tokens |
| `ONYX_MAX_OUTPUT_TOKENS` | `4096` | Maximum requested output; an omitted budget uses the smallest of 1024, this limit, and the room the prompt leaves |
| `ONYX_MAX_ACTIVE_REQUESTS` | `8` | Running or queued completions; excess requests receive HTTP 429 |
| `ONYX_STREAM_BUFFER_CHUNKS` | `64` | Buffered SSE chunks before the producer waits for the reader |

Limits must be positive integers, and the output limit must leave room for a
prompt. Before materializing FP16 weights onto `cuda:0`, the model loader
estimates combined FP16 weight size via a `meta` skeleton and checks it against
free CUDA VRAM (reclaiming unused PyTorch allocator cache first if needed). If
weights alone do not fit, startup fails immediately with required vs. free and
total VRAM and the override settings (`ONYX_TARGET_MODEL`, `ONYX_DRAFT_MODEL`,
`ONYX_SPECULATIVE_GAMMA=0`, `ONYX_VRAM_GUARD=off`).

The root endpoint (`GET /`) reports the active limits, models, and backends.
Validate the default 8B setup on a 22+ GiB GPU with
`python -m pytest --require-cuda` (which enforces both general GPU tests and
`gpu_8b`-marked default-pair release-gate tests) and
`python -m onyx_cuda.validate_model --output validation/runtime.json`. On
smaller GPUs, run the decoupled general GPU suite against a fitting model pair
with pytest CLI options, for example
`python -m pytest --require-cuda --target-model Qwen/Qwen2.5-1.5B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct`
(optional `--target-revision` and `--draft-revision` override pinned snapshots);
overriding the default pair automatically skips `gpu_8b` release-gate tests.
