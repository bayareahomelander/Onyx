"""Token ID to raw UTF-8 byte vocabulary for grammar constraints, independent of MLX.

Mirrors onyx_cuda's vocabulary mapping: a grammar must see the bytes a token
adds to the output, not the text that token decodes to on its own.
"""

import json
from typing import Dict, List, Optional


def _byte_level_decoder() -> Dict[str, int]:
    """Invert GPT-2's reversible byte-to-character alphabet used by ByteLevel BPE."""
    visible = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
               *range(ord("®"), ord("ÿ") + 1)]
    hidden = [byte for byte in range(256) if byte not in visible]
    decoder = {chr(byte): byte for byte in visible}
    decoder.update((chr(256 + index), byte) for index, byte in enumerate(hidden))
    return decoder


_BYTE_DECODER = _byte_level_decoder()


def _byte_level_vocab(tokenizer) -> Optional[Dict[str, int]]:
    """The token-string vocabulary of a ByteLevel BPE tokenizer; None for others."""
    decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
    try:
        if json.loads(decoder.__getstate__()).get("type") != "ByteLevel":
            return None
    except (AttributeError, TypeError, ValueError):
        return None  # no tokenizers backend, e.g. a slow or stand-in tokenizer
    return tokenizer.get_vocab()


def _byte_level_bytes(token: str) -> bytes:
    try:
        return bytes(_BYTE_DECODER[character] for character in token)
    except KeyError:
        # As the ByteLevel decoder does, text outside its alphabet (an added
        # token's literal content) stands for its own UTF-8 bytes.
        return token.encode("utf-8")


def token_byte_vocabulary(tokenizer, logits_vocab_size: Optional[int] = None) -> List[bytes]:
    """Return the bytes each logits position adds to the output, b"" for none.

    ByteLevel BPE tokens keep their raw bytes, so a token holding part of a
    UTF-8 character is not decoded on its own into U+FFFD. Special tokens map
    to b"": decoding may hide them, they must not appear inside constrained
    text, and a grammar never selects an empty token (constrained generation
    selects EOS explicitly). Logits rows the tokenizer does not define, such
    as Qwen's padding past its added tokens, are empty too; token IDs past
    logits_vocab_size cannot be sampled and are left out. Other tokenizers
    fall back to decoding each ID alone.
    """
    if logits_vocab_size is not None and logits_vocab_size < 1:
        raise ValueError("Model logits vocabulary size must be positive")
    special_ids = {token_id for token_id in getattr(tokenizer, "all_special_ids", None) or []
                   if isinstance(token_id, int)}

    vocabulary = _byte_level_vocab(tokenizer)
    if vocabulary is not None:
        size = logits_vocab_size or max([*vocabulary.values(), *special_ids]) + 1
        token_bytes = [b""] * size
        for token, token_id in vocabulary.items():
            if token_id not in special_ids and 0 <= token_id < size:
                token_bytes[token_id] = _byte_level_bytes(token)
        return token_bytes

    size = logits_vocab_size or tokenizer.vocab_size
    token_bytes = [b""] * size
    for token_id in range(size):
        if token_id in special_ids:
            continue
        try:
            text = tokenizer.decode([token_id])
        except Exception:
            continue  # an ID the tokenizer does not define adds nothing
        # A replacement character stands for bytes this decode cannot show.
        if "�" not in text:
            token_bytes[token_id] = text.encode("utf-8")
    return token_bytes
