"""Token ID to raw UTF-8 byte vocabulary for grammar constraints, independent of MLX.

Mirrors onyx_cuda's vocabulary mapping: a grammar must see the bytes a token
adds to the output, not the text that token decodes to on its own. Also checks
that a draft model can read the target tokenizer's token IDs.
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


def _tokens_by_id(tokenizer) -> Optional[Dict[int, str]]:
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if get_vocab is None:
        return None  # a stand-in tokenizer without a vocabulary to compare
    return {token_id: token for token, token_id in get_vocab().items()}


def require_compatible_draft(draft_tokenizer, target_tokenizer, logits_vocab_size: int) -> None:
    """Require the draft to read the target's token IDs as the same tokens.

    The target's tokenizer alone formats, encodes and decodes text, so the
    draft reads and proposes the target's IDs, which must fit the logits both
    models share. The target may define tokens the draft lacks, such as
    Qwen3's <think> over a Qwen2.5 draft: the draft reads those IDs through
    embedding rows it never trained, and the target verifies every proposal.
    Chat templates and EOS conventions may differ. An ID both tokenizers
    define must name the same token, or the draft would read the wrong text.
    """
    draft_tokens = _tokens_by_id(draft_tokenizer)
    target_tokens = _tokens_by_id(target_tokenizer)
    if draft_tokens is None or target_tokens is None:
        return
    if target_tokens and max(target_tokens) >= logits_vocab_size:
        raise ValueError(
            f"Tokenizer mismatch: target token ID {max(target_tokens)} is past the "
            f"{logits_vocab_size} logits both models share"
        )
    for token_id, token in sorted(draft_tokens.items()):
        target_token = target_tokens.get(token_id, token)
        if target_token != token:
            raise ValueError(
                f"Tokenizer mismatch: token ID {token_id} is {token!r} for the draft "
                f"but {target_token!r} for the target"
            )
