from types import SimpleNamespace
import json
import sys

import pytest

from onyx.vocabulary import _BYTE_DECODER, token_byte_vocabulary
from tests.test_compile_metrics import import_speculative_with_fake_mlx


@pytest.fixture(autouse=True)
def release_simulated_mlx_modules():
    yield
    sys.modules.pop("onyx.speculative", None)
    sys.modules.pop("onyx.cache", None)


class Decoder:
    def __init__(self, kind):
        self.kind = kind

    def __getstate__(self):
        return json.dumps({"type": self.kind}).encode()


def stand_in_tokenizer(vocab, special_ids, vocab_size, decoder="ByteLevel", decode=None):
    def refuse(ids):
        raise AssertionError("ByteLevel bytes come from token strings, not decoding")

    return SimpleNamespace(
        backend_tokenizer=SimpleNamespace(decoder=Decoder(decoder)),
        get_vocab=lambda: dict(vocab), all_special_ids=list(special_ids),
        vocab_size=vocab_size, decode=decode or refuse,
    )


def test_byte_level_tokens_keep_their_raw_bytes():
    # ByteLevel BPE can split "é" (C3 A9) into "Ã" and "©"; decoded alone,
    # each half is U+FFFD. "Ġ" is the space byte. Qwen's added tokens sit past
    # tokenizer.vocab_size, and its logits have padding rows past those.
    tokenizer = stand_in_tokenizer(
        {"a": 0, "Ġb": 1, "Ã": 2, "©": 3, "<|endoftext|>": 4, "<tool_call>": 5},
        special_ids=[4], vocab_size=4,
    )

    assert token_byte_vocabulary(tokenizer, 8) == [
        b"a", b" b", b"\xc3", b"\xa9", b"", b"<tool_call>", b"", b"",
    ]
    # Without a model width, the vocabulary covers every token ID.
    assert len(token_byte_vocabulary(tokenizer)) == 6
    # IDs past the logits width cannot be sampled.
    assert token_byte_vocabulary(tokenizer, 3) == [b"a", b" b", b"\xc3"]


def test_other_tokenizers_fall_back_to_decoding_each_id():
    pieces = {0: "a", 1: "�", 2: "</s>", 3: " b"}

    def decode(ids):
        return pieces[ids[0]]

    expected = [b"a", b"", b"", b" b", b"", b""]
    mock = SimpleNamespace(vocab_size=4, all_special_ids=[2], decode=decode)
    assert token_byte_vocabulary(mock) == expected[:4]
    # Positions past the tokenizer's vocabulary add nothing.
    assert token_byte_vocabulary(mock, 6) == expected
    sentencepiece = stand_in_tokenizer({}, [2], 4, decoder="Sequence", decode=decode)
    assert token_byte_vocabulary(sentencepiece, 6) == expected


def test_logits_width_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        token_byte_vocabulary(SimpleNamespace(vocab_size=1, decode=str), 0)


def real_byte_level_tokenizer():
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {character: index
             for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["Ã©"] = len(vocab)  # "é" as one token
    backend = Tokenizer(models.BPE(vocab, [("Ã", "©")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<|endoftext|>"
    )
    tokenizer.add_tokens(["<tool_call>"])  # added, but not special
    return tokenizer


def test_real_byte_level_tokenizer_round_trips_text_bytes():
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    tokenizer = real_byte_level_tokenizer()
    assert _BYTE_DECODER == {character: byte for byte, character in bytes_to_unicode().items()}
    text = "héllo wörld 🚀 <tool_call> €"
    ids = tokenizer.encode(text, add_special_tokens=False)

    vocab_bytes = token_byte_vocabulary(tokenizer, 300)

    assert b"".join(vocab_bytes[token_id] for token_id in ids) == text.encode("utf-8")
    # The rocket is four single-byte tokens; decoded alone, each is U+FFFD.
    rocket = tokenizer.encode("🚀", add_special_tokens=False)
    assert len(rocket) == 4 and tokenizer.decode(rocket[:1]) == "�"
    assert vocab_bytes[tokenizer.eos_token_id] == b""
    assert vocab_bytes[tokenizer.convert_tokens_to_ids("<tool_call>")] == b"<tool_call>"
    assert vocab_bytes[len(tokenizer):] == [b""] * (300 - len(tokenizer))


@pytest.mark.parametrize("widths", [(6, 6), (1000, 1005)])
def test_engine_sizes_vocabulary_to_the_logits_both_models_share(monkeypatch, widths):
    speculative = import_speculative_with_fake_mlx(monkeypatch)
    tokenizer = stand_in_tokenizer({"a": 0, "<|endoftext|>": 1}, special_ids=[1], vocab_size=1)

    def model(width):
        weight = SimpleNamespace(shape=(width, 8))
        return SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight)))

    loaded = {"draft": (model(widths[0]), tokenizer), "target": (model(widths[1]), tokenizer)}
    monkeypatch.setattr(speculative, "load", lambda path: loaded[path])
    engine = speculative.SpeculativeEngine(
        draft_model_path="draft", target_model_path="target", lazy_load=True, use_compile=False
    )

    engine.load_models()

    assert len(engine.vocab_bytes) == min(widths)
    assert engine.vocab_bytes[:3] == [b"a", b"", b""]
