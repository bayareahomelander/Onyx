import asyncio
import importlib
import sys
import types

import pytest


@pytest.fixture
def server_with_fake_deps(monkeypatch):
    monkeypatch.delitem(sys.modules, "onyx.server", raising=False)

    module = importlib.import_module("onyx.server")
    yield module

    sys.modules.pop("onyx.server", None)


def make_messages(server):
    return [
        server.ChatMessage(role="system", content="S"),
        server.ChatMessage(role="user", content="U"),
        server.ChatMessage(role="assistant", content="A"),
    ]


def test_format_messages_for_engine_uses_tokenizer_chat_template(server_with_fake_deps):
    server = server_with_fake_deps

    class TemplateTokenizer:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            self.calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                }
            )
            return "templated prompt"

    tokenizer = TemplateTokenizer()

    prompt = server.format_messages_for_engine(make_messages(server), tokenizer)

    assert prompt == "templated prompt"
    assert tokenizer.calls == [
        {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"},
            ],
            "tokenize": False,
            "add_generation_prompt": True,
        }
    ]


def test_format_messages_for_engine_falls_back_without_chat_template(server_with_fake_deps):
    server = server_with_fake_deps

    prompt = server.format_messages_for_engine(make_messages(server), tokenizer=object())

    assert prompt == "System: S\nUser: U\nAssistant: A\nAssistant:"


def test_format_messages_for_engine_falls_back_on_template_type_error(server_with_fake_deps):
    server = server_with_fake_deps

    class TypeErrorTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            raise TypeError("unsupported signature")

    prompt = server.format_messages_for_engine(make_messages(server), TypeErrorTokenizer())

    assert prompt == "System: S\nUser: U\nAssistant: A\nAssistant:"


def test_chat_completion_passes_templated_prompt_to_engine(server_with_fake_deps):
    server = server_with_fake_deps

    class TemplateTokenizer:
        def encode(self, text):
            return []

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "api templated prompt"

    class FakeEngine:
        def __init__(self):
            self.draft_model = object()
            self.tokenizer = TemplateTokenizer()
            self.generate_kwargs = None

        def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            return (
                "ok",
                {
                    "prompt_tokens": 3,
                    "generated_tokens": 1,
                    "finish_reason": "stop",
                    "tokens_per_second": 1.0,
                    "acceptance_rate": 100.0,
                    "speculative_iterations": 1,
                },
            )

    engine = FakeEngine()
    server._engines = {"onyx-speculative": engine}

    request = server.ChatCompletionRequest(
        model="onyx-speculative",
        messages=[server.ChatMessage(role="user", content="Hello")],
        max_tokens=5,
        temperature=0.0,
        stream=False,
        regex=None,
        json_schema=None,
        compact_json=False,
        top_p=1.0,
        n=1,
        stop=None,
    )

    asyncio.run(server.create_chat_completion(request))

    assert engine.generate_kwargs["prompt"] == "api templated prompt"


def test_resolve_stop_tokens_preserves_sequences(server_with_fake_deps):
    server = server_with_fake_deps

    class Tokenizer:
        def encode(self, text):
            return {
                "END": [1, 2],
                "STOP": [3],
                "": [],
            }[text]

    assert server.resolve_stop_tokens(["END", "STOP", ""], Tokenizer()) == [[1, 2], [3]]


def test_truncate_and_stream_stop_helpers(server_with_fake_deps):
    server = server_with_fake_deps

    assert server.truncate_at_stop("alpha END beta", ["END"]) == "alpha "
    assert server.truncate_at_stop("alpha beta", ["END"]) == "alpha beta"

    flushed, pending, stopped = server.flush_stream_text("alpha EN", ["END"])
    assert (flushed, pending, stopped) == ("alpha ", "EN", False)

    flushed, pending, stopped = server.flush_stream_text(pending + "D beta", ["END"])
    assert (flushed, pending, stopped) == ("", "", True)

    flushed, pending, stopped = server.flush_stream_text("abc", ["X"])
    assert (flushed, pending, stopped) == ("abc", "", False)


def test_chat_completion_passes_stop_sequences_and_truncates_output(server_with_fake_deps):
    server = server_with_fake_deps

    class Tokenizer:
        def encode(self, text):
            if text == "<END>":
                return [10, 11]
            return []

    class FakeEngine:
        def __init__(self):
            self.draft_model = object()
            self.tokenizer = Tokenizer()
            self.generate_kwargs = None

        def generate(self, **kwargs):
            self.generate_kwargs = kwargs
            return (
                "answer<END>hidden",
                {
                    "prompt_tokens": 2,
                    "generated_tokens": 3,
                    "finish_reason": "stop",
                    "tokens_per_second": 1.0,
                    "acceptance_rate": 100.0,
                    "speculative_iterations": 1,
                },
            )

    engine = FakeEngine()
    server._engines = {"onyx-speculative": engine}

    request = server.ChatCompletionRequest(
        model="onyx-speculative",
        messages=[server.ChatMessage(role="user", content="Hello")],
        max_tokens=5,
        temperature=0.0,
        stream=False,
        regex=None,
        json_schema=None,
        compact_json=False,
        top_p=1.0,
        n=1,
        stop=["<END>"],
    )

    response = asyncio.run(server.create_chat_completion(request))

    assert engine.generate_kwargs["stop_tokens"] == [[10, 11]]
    assert response.choices[0].message.content == "answer"


def test_format_messages_for_engine_turns_off_thinking(server_with_fake_deps):
    server = server_with_fake_deps

    class ThinkingTokenizer:
        def __init__(self):
            self.options = []

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **options):
            self.options.append(options)
            return "templated prompt"

    tokenizer = ThinkingTokenizer()

    assert server.format_messages_for_engine(make_messages(server), tokenizer) == "templated prompt"
    assert tokenizer.options == [{"enable_thinking": False}]


# The thinking switch of Qwen3's chat template, around a minimal ChatML template.
QWEN3_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)


def test_real_chat_template_receives_the_thinking_switch(server_with_fake_deps):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    )
    tokenizer.chat_template = QWEN3_STYLE_TEMPLATE

    prompt = server_with_fake_deps.format_messages_for_engine(
        make_messages(server_with_fake_deps), tokenizer
    )

    assert prompt.startswith("<|im_start|>system\nS<|im_end|>\n")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_resolve_stop_tokens_encodes_without_bos(server_with_fake_deps):
    server = server_with_fake_deps

    class BosTokenizer:
        eos_token_id = 2

        def encode(self, text, add_special_tokens=True):
            ids = {"END": [5, 6]}[text]
            return [1, *ids] if add_special_tokens else ids

    assert server.resolve_stop_tokens(["END"], BosTokenizer()) == [[2], [5, 6]]
