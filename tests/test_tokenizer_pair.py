"""The target model's tokenizer formats, encodes and decodes for both models.

As with the Qwen3-8B target and Qwen2.5-0.5B draft, the stand-ins share every
token ID the draft defines, and the target's tokenizer appends <tool_response>,
</tool_response>, <think> and </think> (Qwen3's IDs 151665-151668).
"""
import importlib
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from onyx.vocabulary import require_compatible_draft
from tests.test_compile_metrics import import_speculative_with_fake_mlx
from tests.test_server_prompt_formatting import QWEN3_STYLE_TEMPLATE

QWEN3_ONLY = ("<tool_response>", "</tool_response>", "<think>", "</think>")
WIDTH = 272  # logits rows past the added tokens, as Qwen pads its embeddings

# Qwen2.5's ChatML template, which has no thinking switch.
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(autouse=True)
def release_simulated_modules():
    yield
    for name in ("onyx.server", "onyx.speculative", "onyx.cache"):
        sys.modules.pop(name, None)


def qwen_like_tokenizer(*appended, chat_template=CHATML_TEMPLATE):
    """A real ByteLevel tokenizer laid out like Qwen's: bytes, then added tokens.

    One built with appended tokens extends one built without, as Qwen3's
    tokenizer extends Qwen2.5's.
    """
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {character: index
             for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens({
        "eos_token": "<|im_end|>", "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
    })
    tokenizer.add_tokens(["<tool_call>", "</tool_call>", *appended])  # added, not special
    tokenizer.chat_template = chat_template
    return tokenizer


def qwen25_like():
    return qwen_like_tokenizer()


def qwen3_like():
    return qwen_like_tokenizer(*QWEN3_ONLY, chat_template=QWEN3_STYLE_TEMPLATE)


class Model:
    """Has the embedding width load_models reads; records inputs, predicts one token."""

    def __init__(self, token, width=WIDTH):
        weight = SimpleNamespace(shape=(width, 8))
        self.model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight))
        self.token, self.width, self.inputs = token, width, []

    def __call__(self, ids, cache):
        self.inputs.append(ids[0].tolist())
        cache[0].length += ids.shape[1]
        logits = np.zeros((1, ids.shape[1], self.width))
        logits[:, :, self.token] = 1
        return logits


def lazy_engine(monkeypatch, draft, target):
    """An unloaded engine whose load_models gets these (model, tokenizer) pairs."""
    speculative = import_speculative_with_fake_mlx(monkeypatch)
    monkeypatch.setattr(speculative.mx, "array", np.array)
    monkeypatch.setattr(speculative.mx, "argmax", np.argmax)
    monkeypatch.setattr(speculative.mx, "eval", lambda *args: None, raising=False)
    loaded = {"draft": draft, "target": target}
    monkeypatch.setattr(speculative, "load", lambda path: loaded[path])
    engine = speculative.SpeculativeEngine(
        draft_model_path="draft", target_model_path="target",
        cache_mode="naive", lazy_load=True, use_compile=False,
    )

    def reset():
        engine.draft_cache = [SimpleNamespace(length=0)]
        engine.target_cache = [SimpleNamespace(length=0)]

    def rollback(cache, length):
        assert length <= cache[0].length
        cache[0].length = length

    engine._reset_caches = reset
    engine._get_cache_size = lambda cache: cache[0].length
    engine._rollback_cache = rollback
    return engine


def test_engine_keeps_the_target_tokenizer(monkeypatch):
    draft, target = qwen25_like(), qwen3_like()
    engine = lazy_engine(monkeypatch, (Model(0), draft), (Model(0), target))

    engine.load_models()

    assert engine.tokenizer is target
    # Qwen3's added tokens are text to the target: a grammar sees the bytes the
    # target decodes them to. The draft's tokenizer does not define them.
    text = "<think>é</think> <tool_call>"
    ids = target.encode(text)
    assert target.convert_tokens_to_ids("<think>") in ids
    assert b"".join(engine.vocab_bytes[token_id] for token_id in ids) == text.encode("utf-8")
    assert engine.tokenizer.decode(ids) == text
    assert draft.decode(ids) != text
    assert len(engine.vocab_bytes) == WIDTH


@pytest.mark.parametrize("stream", [False, True])
def test_server_prompts_and_output_use_the_target_tokenizer(monkeypatch, stream):
    draft, target = qwen25_like(), qwen3_like()
    think = target.convert_tokens_to_ids("<think>")
    # Both models favour <think>: text to the target, unknown to the draft's tokenizer.
    engine = lazy_engine(monkeypatch, (Model(think), draft), (Model(think), target))
    monkeypatch.delitem(sys.modules, "onyx.server", raising=False)
    server = importlib.import_module("onyx.server")
    server._engines = {"onyx-speculative-8b": engine}
    messages = [{"role": "user", "content": "Hi"}]

    response = TestClient(server.app).post("/v1/chat/completions", json={
        "model": "onyx-speculative-8b", "messages": messages, "max_tokens": 2, "stream": stream,
    })

    assert response.status_code == 200
    if stream:
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        content = "".join(event["choices"][0]["delta"].get("content") or "" for event in events)
    else:
        content = response.json()["choices"][0]["message"]["content"]
    assert content == "<think><think>"
    # The lazy engine loaded on this request, and the target's chat template
    # turned thinking off, which Qwen2.5's template would have ignored.
    prompt = target.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # Both models read the target's token IDs, not the draft's spelling of <think>.
    prompt_ids = target.encode(prompt)
    assert engine.draft_model.inputs[0] == engine.target_model.inputs[0] == prompt_ids
    assert think in prompt_ids and draft.encode(prompt) != prompt_ids


def test_mismatched_token_ids_leave_the_engine_unloaded(monkeypatch):
    # The same appended ID names a different token in each tokenizer.
    draft, target = qwen_like_tokenizer("<think>"), qwen_like_tokenizer("<tool_response>")
    token_id = draft.convert_tokens_to_ids("<think>")
    engine = lazy_engine(monkeypatch, (Model(0), draft), (Model(0), target))

    message = f"token ID {token_id} is '<think>' for the draft but '<tool_response>' for the target"
    with pytest.raises(ValueError, match=re.escape(message)):
        engine.load_models()

    # A later request loads again rather than using half-checked models.
    assert engine.draft_model is None and engine.target_model is None
    assert engine.tokenizer is None and engine.vocab_bytes is None


def vocabulary(*tokens):
    return SimpleNamespace(get_vocab=lambda: {token: index for index, token in enumerate(tokens)})


@pytest.mark.parametrize("draft, target", [
    (("a", "b"), ("a", "b")),
    (("a", "b"), ("a", "b", "<think>")),  # the target appends tokens, as Qwen3's does
    (("a", "b", "<think>"), ("a", "b")),  # the target never encodes the draft's extra token
])
def test_drafts_that_read_target_ids_as_the_same_tokens_are_compatible(draft, target):
    require_compatible_draft(vocabulary(*draft), vocabulary(*target), 8)


def test_a_shared_id_must_name_the_same_token():
    with pytest.raises(ValueError, match="token ID 1 is 'b' for the draft but 'c' for the target"):
        require_compatible_draft(vocabulary("a", "b"), vocabulary("a", "c"), 8)


def test_target_ids_must_fit_the_logits_both_models_share():
    with pytest.raises(ValueError, match="target token ID 2 is past the 2 logits"):
        require_compatible_draft(vocabulary("a", "b"), vocabulary("a", "b", "c"), 2)


def test_tokenizers_without_a_vocabulary_are_not_compared():
    require_compatible_draft(SimpleNamespace(), vocabulary("a", "b"), 1)
