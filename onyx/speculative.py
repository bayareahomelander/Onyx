"""
onyx speculative decoding engine

this implements speculative decoding with a draft-verify pattern to achieve
faster generation by using a smaller draft model to propose tokens
that are verified by a larger target model.

"""

from typing import Optional, Generator, List, Tuple, Union, Any
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

from onyx.cache import PagedKVCache, make_paged_cache

import onyx
from onyx.output import finish_reason, TokenTextStream
from onyx.vocabulary import require_compatible_draft, token_byte_vocabulary

# The smallest normal float32: a smaller positive temperature could round to
# zero, or flush to zero on the GPU, when it divides float32 logits.
_MIN_TEMPERATURE = float(np.finfo(np.float32).tiny)

# The committed grammar state is not a match, yet no vocabulary token extends
# it (regex `ab` when "b" only occurs merged into "bc"). Generation cannot
# finish, so the request fails instead of looping or returning rejected text.
_NO_CONTINUATION = "Grammar constraint has no valid token continuation"

_GrammarConstraint = None
if onyx.RUST_AVAILABLE:
    try:
        from onyx._rust import GrammarConstraint as _GrammarConstraint
    except ImportError:
        pass


def _greedy_argmax(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1)


def _mask_logits_with_indices(logits: mx.array, valid_indices: mx.array) -> mx.array:
    actual_vocab_size = logits.shape[-1]
    valid_mask = mx.zeros((actual_vocab_size,), dtype=mx.bool_)
    valid_mask = valid_mask.at[valid_indices].add(True)
    mask = mx.where(
        valid_mask,
        mx.zeros((actual_vocab_size,)),
        mx.full((actual_vocab_size,), float("-inf")),
    )
    return logits + mask


def _normalize_stop_sequences(stop_tokens: Optional[List[Any]]) -> List[List[int]]:
    if not stop_tokens:
        return []

    sequences: List[List[int]] = []
    for item in stop_tokens:
        if isinstance(item, int):
            sequences.append([item])
        elif isinstance(item, (list, tuple)):
            sequence = [token for token in item if isinstance(token, int)]
            if sequence:
                sequences.append(sequence)
    return sequences


def _matched_stop_sequence(tokens: List[int], stop_sequences: List[List[int]]) -> Optional[List[int]]:
    return max((s for s in stop_sequences if s and tokens[-len(s):] == s),
               key=len, default=None)


def _has_stop_suffix(tokens: List[int], stop_sequences: List[List[int]]) -> bool:
    return _matched_stop_sequence(tokens, stop_sequences) is not None


def _trim_stop_suffix(tokens: List[int], stop_sequences: List[List[int]]) -> List[int]:
    matched = _matched_stop_sequence(tokens, stop_sequences)
    if matched is None:
        return tokens
    return tokens[:-len(matched)]


def _grammar_eos_ids(tokenizer, stop_sequences: List[List[int]]) -> List[int]:
    """Return the EOS IDs a complete match may select.

    Only EOS tokens that also stop generation qualify, so selecting one always
    ends the output. They decode to no grammar bytes and never advance the
    grammar state.
    """
    eos = getattr(tokenizer, "eos_token_id", None)
    return [token for token in (eos if isinstance(eos, list) else [eos])
            if isinstance(token, int) and [token] in stop_sequences]


def _grammar_choices(constraint, state: int, eos_ids: List[int]) -> List[int]:
    """Return the token IDs selectable after state.

    A complete match that can still grow (``[0-9]+`` after one digit) also
    permits EOS, so the model rather than the first match decides where output
    ends. An empty list means either a complete match that cannot grow or a
    state no vocabulary token continues; is_match_state tells them apart.
    """
    valid_token_ids = constraint.get_valid_token_ids(state)
    if valid_token_ids and constraint.is_match_state(state):
        return [*valid_token_ids, *eos_ids]
    return valid_token_ids


def _grammar_finished(constraint, state: int) -> bool:
    """A complete match that no token can extend: the constrained output is done."""
    return constraint.is_match_state(state) and not constraint.get_valid_token_ids(state)


class SpeculativeEngine:
    """
    speculative decoding engine using draft-verify pattern
    
    this engine loads two models:
    - draft model: smaller, faster model for proposing tokens
    - target model: larger, more capable model for verification
    
    the speculative decoding loop:
    1. draft: generate gamma tokens with the draft model
    2. verify: run target model on all draft tokens at once
    3. accept: keep tokens up to first mismatch
    4. rollback: reset caches to valid position
    
    supports two cache modes:
    - "naive": uses mlx_lm's default KVCache (array slicing for rollback)
    - "paged": uses PagedKVCache with O(1) zero-copy rollback
    """
    
    DRAFT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    TARGET_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    
    def __init__(
        self,
        draft_model_path: Optional[str] = None,
        target_model_path: Optional[str] = None,
        cache_mode: str = "paged",
        block_size: int = 16,
        lazy_load: bool = False,
        use_compile: bool = True,
    ):
        """
        initialize the speculative decoding engine
        
        args:
            draft_model_path: path to draft model (default: Qwen2.5-0.5B-4bit)
            target_model_path: path to target model (default: Qwen2.5-1.5B-4bit)
            cache_mode: "naive" for mlx_lm KVCache, "paged" for PagedKVCache
            block_size: block size for paged cache (default 16)
            lazy_load: if True, defer model loading until first use
            use_compile: request MLX JIT compilation for eligible tensor helpers
        """
        self.draft_model_path = draft_model_path or self.DRAFT_MODEL
        self.target_model_path = target_model_path or self.TARGET_MODEL
        self.cache_mode = cache_mode
        self.block_size = block_size
        self.use_compile = use_compile
        self.compile_requested = bool(use_compile)
        self.compile_active = False
        self.compile_reason = "disabled"
        self._compiled_sample_greedy = None
        self._compiled_apply_grammar_mask = None
        self._setup_compile_helpers()
        
        self.draft_model: Optional[nn.Module] = None
        self.target_model: Optional[nn.Module] = None
        self.tokenizer = None  # the target model's; see load_models
        
        self.draft_cache: Optional[List] = None
        self.target_cache: Optional[List] = None
        self.vocab_bytes: Optional[List[bytes]] = None
        
        self._draft_load_time: Optional[float] = None
        self._target_load_time: Optional[float] = None
        
        if not lazy_load:
            self.load_models()
    
    def load_models(self) -> Tuple[float, float]:
        """load both models and return a tuple of (draft_load_time, target_load_time)

        The target's tokenizer becomes the engine's only tokenizer: its chat
        template formats prompts, and it encodes them, names the EOS token,
        defines the grammar bytes and decodes output. The draft reads and
        proposes the same token IDs, so Qwen3's thinking switch reaches a
        Qwen3 target even with a Qwen2.5 draft. Nothing is kept unless both
        models pass the checks below.
        """
        start = time.perf_counter()
        draft_model, draft_tokenizer = load(self.draft_model_path)
        self._draft_load_time = time.perf_counter() - start
        print(f"  Draft loaded in {self._draft_load_time:.2f}s")
        
        start = time.perf_counter()
        target_model, target_tokenizer = load(self.target_model_path)
        self._target_load_time = time.perf_counter() - start
        print(f"  Target loaded in {self._target_load_time:.2f}s")
        
        draft_vocab = draft_model.model.embed_tokens.weight.shape[0]
        target_vocab = target_model.model.embed_tokens.weight.shape[0]
        if draft_vocab != target_vocab:
            min_vocab = min(draft_vocab, target_vocab)
            max_vocab = max(draft_vocab, target_vocab)
            if (max_vocab - min_vocab) / min_vocab > 0.01:
                raise ValueError(
                    f"Tokenizer mismatch: draft vocab={draft_vocab}, target vocab={target_vocab}"
                )
            print(f"  Note: vocab size differs (draft={draft_vocab}, target={target_vocab})")
            print(f"        Using common vocabulary subset ({min_vocab} tokens)")
        shared_vocab = min(draft_vocab, target_vocab)
        require_compatible_draft(draft_tokenizer, target_tokenizer, shared_vocab)
        # The raw bytes each logits position adds to the output. Grammar tokens
        # must exist in both models' logits.
        vocab_bytes = token_byte_vocabulary(target_tokenizer, shared_vocab)
        
        self.draft_model, self.target_model = draft_model, target_model
        self.tokenizer, self.vocab_bytes = target_tokenizer, vocab_bytes
        
        print(f"  Cache mode: {self.cache_mode}" + 
              (f" (block_size={self.block_size})" if self.cache_mode == "paged" else ""))
        
        if self.compile_active:
            print("  JIT optimization: compiled sampling helpers active")
        elif self.compile_requested:
            print(f"  JIT optimization: inactive ({self.compile_reason})")
        
        return self._draft_load_time, self._target_load_time

    def _setup_compile_helpers(self) -> None:
        """Compile pure tensor helpers when MLX exposes a compatible compiler."""
        if not self.compile_requested:
            self.compile_active = False
            self.compile_reason = "disabled"
            return

        compile_fn = getattr(mx, "compile", None)
        if compile_fn is None:
            self.compile_active = False
            self.compile_reason = "mlx_compile_unavailable"
            return

        try:
            self._compiled_sample_greedy = compile_fn(_greedy_argmax)
            self._compiled_apply_grammar_mask = compile_fn(_mask_logits_with_indices)
        except Exception as exc:
            self._compiled_sample_greedy = None
            self._compiled_apply_grammar_mask = None
            message = str(exc).replace("\n", " ").strip() or type(exc).__name__
            self.compile_active = False
            self.compile_reason = f"compile_setup_failed:{message[:120]}"
            return

        self.compile_active = True
        self.compile_reason = "sampling_helpers_compiled"

    def _compile_metrics(self) -> dict:
        return {
            "jit_compiled": self.compile_active,
            "compile_requested": self.compile_requested,
            "compile_reason": self.compile_reason,
        }
    
    def _reset_caches(self) -> None:
        """reset KV caches for both models"""
        if self.cache_mode == "paged":
            self.draft_cache = make_paged_cache(self.draft_model, self.block_size)
            self.target_cache = make_paged_cache(self.target_model, self.block_size)
        else:
            self.draft_cache = make_prompt_cache(self.draft_model)
            self.target_cache = make_prompt_cache(self.target_model)
    
    def _rollback_cache(
        self, 
        cache: List[Union[KVCache, PagedKVCache]], 
        valid_length: int
    ) -> None:
        """
        rollback cache to a valid length.
        
        for PagedKVCache: O(1) operation via rollback_to()
        for NaiveKVCache: adjusts offset
        """
        for layer_cache in cache:
            if isinstance(layer_cache, PagedKVCache):
                # O(1) rollback - just update counters and discard block pointers
                layer_cache.rollback_to(valid_length)
            elif hasattr(layer_cache, 'offset'):
                layer_cache.offset = valid_length
    
    def _get_cache_size(self, cache: List[Union[KVCache, PagedKVCache]]) -> int:
        """get the current size of the cache"""
        if cache and len(cache) > 0:
            layer_cache = cache[0]
            if isinstance(layer_cache, PagedKVCache):
                return layer_cache.size()
            elif hasattr(layer_cache, 'offset'):
                return layer_cache.offset
        return 0
    
    def _sample_token(
        self,
        logits: mx.array,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> mx.array:
        """sample a token from logits."""
        if top_p <= 0.0 or top_p > 1.0:
            raise ValueError("top_p must be in the range (0, 1]")

        if temperature == 0.0:
            if self._compiled_sample_greedy is not None:
                return self._compiled_sample_greedy(logits)
            return _greedy_argmax(logits)

        # Upcast to float32 before scaling: MLX keeps float16 under weak Python
        # scalar division, where a tiny temperature would underflow to 0.0 and
        # turn 0.0 / 0.0 at the winning logit into NaN. Scale each logit's
        # distance from the largest, which is never positive, so no positive
        # temperature overflows float32 logits to infinity: tied infinite logits
        # would lose their order, and softmax would make NaN.
        logits = logits.astype(mx.float32)
        distances = logits - mx.max(logits, axis=-1, keepdims=True)
        scaled_logits = distances / max(temperature, _MIN_TEMPERATURE)
        if top_p >= 1.0:
            return mx.random.categorical(scaled_logits)

        probs = mx.softmax(scaled_logits, axis=-1)
        sorted_indices = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
        sorted_logits = mx.take_along_axis(scaled_logits, sorted_indices, axis=-1)

        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
        remove_mask = cumulative_probs - sorted_probs > top_p
        filtered_logits = mx.where(
            remove_mask,
            mx.full(sorted_logits.shape, float("-inf")),
            sorted_logits,
        )

        sampled_rank = mx.random.categorical(filtered_logits)
        return mx.take_along_axis(sorted_indices, sampled_rank[:, None], axis=-1).squeeze(-1)

    def _sample_greedy(self, logits: mx.array) -> mx.array:
        """greedy sampling compatibility wrapper."""
        return self._sample_token(logits, temperature=0.0)
    
    def _apply_grammar_mask(
        self,
        logits: mx.array,
        valid_token_ids: List[int],
    ) -> mx.array:
        """
        apply grammar constraint mask to logits and sets invalid token logits to -inf so they have 0 probability after softmax
        
        args:
            logits: model output logits [batch, vocab_size]
            valid_token_ids: list of token IDs that are grammatically valid
        """
        actual_vocab_size = logits.shape[-1]
        
        if valid_token_ids:
            valid_ids = [tid for tid in valid_token_ids if tid < actual_vocab_size]
            if valid_ids:
                valid_indices = mx.array(valid_ids)
                if self._compiled_apply_grammar_mask is not None:
                    return self._compiled_apply_grammar_mask(logits, valid_indices)
                valid_mask = mx.zeros((actual_vocab_size,), dtype=mx.bool_)
                valid_mask = valid_mask.at[valid_indices].add(True)
            else:
                valid_mask = mx.zeros((actual_vocab_size,), dtype=mx.bool_)
        else:
            valid_mask = mx.zeros((actual_vocab_size,), dtype=mx.bool_)
        
        mask = mx.where(
            valid_mask, 
            mx.zeros((actual_vocab_size,)), 
            mx.full((actual_vocab_size,), float('-inf'))
        )
        
        return logits + mask
    
    def _get_cache_stats(self) -> dict:
        """get statistics from the caches (for paged mode)"""
        if self.cache_mode != "paged" or not self.draft_cache:
            return {}
        
        draft_stats = {
            "draft_" + k: v for k, v in self.draft_cache[0].stats.items()
        }
        target_stats = {
            "target_" + k: v for k, v in self.target_cache[0].stats.items()
        }
        
        draft_rollbacks = sum(c._rollback_count for c in self.draft_cache)
        target_rollbacks = sum(c._rollback_count for c in self.target_cache)
        
        return {
            **draft_stats,
            **target_stats,
            "total_draft_rollbacks": draft_rollbacks,
            "total_target_rollbacks": target_rollbacks,
        }
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        gamma: int = 4,
        stop_tokens: Optional[List[Any]] = None,
        regex: Optional[str] = None,
        json_schema: Optional[str] = None,
        draft_grammar_aware: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Tuple[str, dict]:
        """
        generate text using speculative decoding with optional grammar constraints and return a tuple of (generated_text, metrics_dict)
        
        args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            gamma: Number of speculative (draft) tokens per iteration
            stop_tokens: Token IDs or token ID sequences that stop generation
            regex: Optional regex pattern to constrain generation
            json_schema: Optional json schema string to constrain generation
            draft_grammar_aware: If True and grammar is provided, the draft model also uses grammar constraints;
                                 if False, draft is unconstrained for comparison benchmarks.
        """
        if self.draft_model is None or self.target_model is None:
            self.load_models()
        
        self._reset_caches()
        
        if stop_tokens is None:
            stop_tokens = []
            if hasattr(self.tokenizer, 'eos_token_id'):
                eos = self.tokenizer.eos_token_id
                if isinstance(eos, int):
                    stop_tokens.append(eos)
                elif isinstance(eos, list):
                    stop_tokens.extend(eos)
        stop_sequences = _normalize_stop_sequences(stop_tokens)
        
        prompt_tokens = self.tokenizer.encode(prompt)
        
        grammar_active = regex is not None or json_schema is not None
        
        metrics = {
            "prompt_tokens": len(prompt_tokens),
            "generated_tokens": 0,
            "draft_tokens_proposed": 0,
            "draft_tokens_accepted": 0,
            "acceptance_rate": 0.0,
            "speculative_iterations": 0,
            "ttft": None,
            "generation_time": 0.0,
            "tokens_per_second": 0.0,
            "cache_mode": self.cache_mode,
            "grammar_constrained": grammar_active,
            "draft_grammar_aware": draft_grammar_aware and grammar_active,
            "mask_time_total": 0.0,
            "mask_time_avg": 0.0,
        }
        metrics.update(self._compile_metrics())
        
        grammar_constraint = None
        grammar_state = None
        grammar_eos_ids: List[int] = []
        
        if grammar_active:
            if _GrammarConstraint is None:
                raise RuntimeError(
                    "Grammar constraints require the Rust backend"
                )
            
            grammar_constraint = _GrammarConstraint(self.vocab_bytes)
            
            compile_start = time.perf_counter()
            if json_schema is not None:
                grammar_constraint.compile_json_schema(json_schema)
            else:
                grammar_constraint.compile_regex(regex)
            metrics["grammar_compile_time"] = time.perf_counter() - compile_start
            
            grammar_state = grammar_constraint.init_state()
            grammar_eos_ids = _grammar_eos_ids(self.tokenizer, stop_sequences)
            if _grammar_finished(grammar_constraint, grammar_state):
                # Only the empty output matches, so there is nothing to generate.
                metrics["finish_reason"] = "grammar_complete"
                return "", metrics
        
        generated_tokens = []
        generation_start = time.perf_counter()
        first_token_time = None
        mask_times = []
        
        input_ids = mx.array([prompt_tokens])
        
        draft_logits = self.draft_model(input_ids, cache=self.draft_cache)
        target_logits = self.target_model(input_ids, cache=self.target_cache)
        
        mx.eval(draft_logits, target_logits)
        
        first_token_logits = target_logits[:, -1, :]
        
        if grammar_constraint is not None:
            mask_start = time.perf_counter()
            valid_tokens = _grammar_choices(grammar_constraint, grammar_state, grammar_eos_ids)
            mask_times.append(time.perf_counter() - mask_start)
            
            if valid_tokens:
                first_token_logits = self._apply_grammar_mask(first_token_logits, valid_tokens)
            else:
                raise ValueError(
                    f"no valid tokens at initial state. "
                    f"Pattern: {regex}"
                )
        
        first_token = self._sample_token(first_token_logits, temperature, top_p)
        mx.eval(first_token)
        
        first_token_time = time.perf_counter()
        metrics["ttft"] = first_token_time - generation_start
        
        token_id = first_token.item()
        generated_tokens.append(token_id)
        
        grammar_complete = False
        if grammar_constraint is not None and token_id not in grammar_eos_ids:
            previous_state = grammar_state
            grammar_state = grammar_constraint.advance_state(grammar_state, token_id)
            grammar_constraint.release_state(previous_state)
            if _grammar_finished(grammar_constraint, grammar_state):
                grammar_complete = True
        
        if _has_stop_suffix(generated_tokens, stop_sequences) or grammar_complete:
            pass
        else:
            while len(generated_tokens) < max_tokens:
                metrics["speculative_iterations"] += 1
                
                cache_position_before_draft = self._get_cache_size(self.draft_cache)
                target_cache_position = self._get_cache_size(self.target_cache)
                
                draft_tokens = []
                current_token = token_id
                
                draft_grammar_state = grammar_state
                draft_temp_states = []
                
                draft_input = mx.array([[current_token]])
                draft_logits = self.draft_model(draft_input, cache=self.draft_cache)
                mx.eval(draft_logits)
                
                for _ in range(min(gamma, max_tokens - len(generated_tokens))):
                    draft_last_logits = draft_logits[:, -1, :]
                    
                    if grammar_constraint is not None and draft_grammar_aware:
                        mask_start = time.perf_counter()
                        valid_tokens = _grammar_choices(
                            grammar_constraint, draft_grammar_state, grammar_eos_ids
                        )
                        mask_times.append(time.perf_counter() - mask_start)
                        
                        if not valid_tokens:
                            if not draft_tokens:
                                raise ValueError(_NO_CONTINUATION)
                            break
                        
                        draft_last_logits = self._apply_grammar_mask(draft_last_logits, valid_tokens)
                    
                    next_draft = self._sample_token(draft_last_logits, temperature, top_p)
                    mx.eval(next_draft)
                    draft_token = next_draft.item()
                    draft_tokens.append(draft_token)
                    
                    if (grammar_constraint is not None and draft_grammar_aware
                            and draft_token not in grammar_eos_ids):
                        draft_grammar_state = grammar_constraint.advance_state(
                            draft_grammar_state, draft_token
                        )
                        draft_temp_states.append(draft_grammar_state)
                        if _grammar_finished(grammar_constraint, draft_grammar_state):
                            break
                    
                    if _has_stop_suffix(generated_tokens + draft_tokens, stop_sequences):
                        break
                    
                    draft_input = mx.array([[draft_token]])
                    draft_logits = self.draft_model(draft_input, cache=self.draft_cache)
                    mx.eval(draft_logits)
                
                metrics["draft_tokens_proposed"] += len(draft_tokens)
                
                if not draft_tokens:
                    break
                
                verify_sequence = [current_token] + draft_tokens
                verify_input = mx.array([verify_sequence])
                
                target_logits = self.target_model(verify_input, cache=self.target_cache)
                mx.eval(target_logits)
                
                generated_before_verify = len(generated_tokens)
                accepted_count = 0
                verify_grammar_state = grammar_state
                verify_temp_states = []
                
                for i, draft_token in enumerate(draft_tokens):
                    target_pos_logits = target_logits[:, i:i+1, :].squeeze(1)
                    
                    if grammar_constraint is not None:
                        mask_start = time.perf_counter()
                        valid_tokens = _grammar_choices(
                            grammar_constraint, verify_grammar_state, grammar_eos_ids
                        )
                        mask_times.append(time.perf_counter() - mask_start)
                        
                        if not valid_tokens:
                            if i == 0:
                                raise ValueError(_NO_CONTINUATION)
                            break
                        
                        target_pos_logits = self._apply_grammar_mask(target_pos_logits, valid_tokens)
                    
                    target_pred = self._sample_token(target_pos_logits, temperature, top_p).item()
                    
                    if draft_token == target_pred:
                        accepted_count += 1
                        generated_tokens.append(draft_token)
                        
                        if grammar_constraint is not None and draft_token not in grammar_eos_ids:
                            verify_grammar_state = grammar_constraint.advance_state(
                                verify_grammar_state, draft_token
                            )
                            verify_temp_states.append(verify_grammar_state)
                            if _grammar_finished(grammar_constraint, verify_grammar_state):
                                grammar_complete = True
                                break
                        
                        if _has_stop_suffix(generated_tokens, stop_sequences):
                            break
                    else:
                        generated_tokens.append(target_pred)
                        
                        if grammar_constraint is not None and target_pred not in grammar_eos_ids:
                            verify_grammar_state = grammar_constraint.advance_state(
                                verify_grammar_state, target_pred
                            )
                            verify_temp_states.append(verify_grammar_state)
                            if _grammar_finished(grammar_constraint, verify_grammar_state):
                                grammar_complete = True
                        break
                
                metrics["draft_tokens_accepted"] += accepted_count
                
                if grammar_constraint is not None:
                    release_states = list(draft_temp_states)
                    release_states.extend(s for s in verify_temp_states if s != verify_grammar_state)
                    if grammar_state != verify_grammar_state:
                        release_states.append(grammar_state)
                    grammar_state = verify_grammar_state
                    if release_states:
                        grammar_constraint.release_states(release_states)
                
                tokens_added = len(generated_tokens) - generated_before_verify
                
                # Like the target, the draft keeps the accepted history minus the new
                # current token, which the next round feeds again.
                valid_draft_length = min(cache_position_before_draft + tokens_added,
                                         self._get_cache_size(self.draft_cache))
                self._rollback_cache(self.draft_cache, valid_draft_length)
                
                valid_target_length = target_cache_position + tokens_added
                self._rollback_cache(self.target_cache, valid_target_length)
                
                if generated_tokens:
                    token_id = generated_tokens[-1]
                    
                    if _has_stop_suffix(generated_tokens, stop_sequences) or grammar_complete:
                        break
                
                if len(generated_tokens) >= max_tokens:
                    break
        
        generation_end = time.perf_counter()
        metrics["finish_reason"] = finish_reason(
            generated_tokens, stop_sequences, grammar_complete, max_tokens,
        )
        
        output_tokens = _trim_stop_suffix(generated_tokens, stop_sequences)
        output_text = self.tokenizer.decode(output_tokens) if output_tokens else ""
        
        metrics["generated_tokens"] = len(output_tokens)
        metrics["generation_time"] = generation_end - generation_start
        
        if metrics["generated_tokens"] > 0:
            metrics["tokens_per_second"] = (
                metrics["generated_tokens"] / metrics["generation_time"]
            )
        
        if metrics["draft_tokens_proposed"] > 0:
            metrics["acceptance_rate"] = (
                metrics["draft_tokens_accepted"] / metrics["draft_tokens_proposed"]
            ) * 100
        
        if mask_times:
            metrics["mask_time_total"] = sum(mask_times)
            metrics["mask_time_avg"] = sum(mask_times) / len(mask_times)
            metrics["mask_calls"] = len(mask_times)
        
        if self.cache_mode == "paged":
            cache_stats = self._get_cache_stats()
            metrics["cache_stats"] = cache_stats
        
        return output_text, metrics
    
    def generate_baseline(
        self,
        prompt: str,
        max_tokens: int = 50,
        stop_tokens: Optional[List[Any]] = None,
        regex: Optional[str] = None,
        json_schema: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Tuple[str, dict]:
        """
        generate text using only the target model. standard autoregressive decoding without speculation
        but with optional grammar constraints for fair comparison.
        
        args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            stop_tokens: Token IDs or token ID sequences that stop generation
            regex: Optional regex pattern to constrain generation
            json_schema: Optional json schema string to constrain generation
            
        returns a tuple of (generated_text, metrics_dict)
        """
        if self.target_model is None:
            self.load_models()
        
        if self.cache_mode == "paged":
            self.target_cache = make_paged_cache(self.target_model, self.block_size)
        else:
            self.target_cache = make_prompt_cache(self.target_model)
        
        if stop_tokens is None:
            stop_tokens = []
            if hasattr(self.tokenizer, 'eos_token_id'):
                eos = self.tokenizer.eos_token_id
                if isinstance(eos, int):
                    stop_tokens.append(eos)
                elif isinstance(eos, list):
                    stop_tokens.extend(eos)
        stop_sequences = _normalize_stop_sequences(stop_tokens)
        
        prompt_tokens = self.tokenizer.encode(prompt)
        input_ids = mx.array([prompt_tokens])
        
        grammar_active = regex is not None or json_schema is not None
        
        metrics = {
            "prompt_tokens": len(prompt_tokens),
            "generated_tokens": 0,
            "ttft": None,
            "generation_time": 0.0,
            "tokens_per_second": 0.0,
            "cache_mode": self.cache_mode,
            "grammar_constrained": grammar_active,
            "mask_time_total": 0.0,
            "mask_time_avg": 0.0,
        }
        metrics.update(self._compile_metrics())
        
        grammar_constraint = None
        grammar_state = None
        grammar_eos_ids: List[int] = []
        mask_times = []
        
        if grammar_active:
            if _GrammarConstraint is None:
                raise RuntimeError(
                    "Grammar constraints require the Rust backend"
                )
            
            grammar_constraint = _GrammarConstraint(self.vocab_bytes)
            compile_start = time.perf_counter()
            if json_schema is not None:
                grammar_constraint.compile_json_schema(json_schema)
            else:
                grammar_constraint.compile_regex(regex)
            metrics["grammar_compile_time"] = time.perf_counter() - compile_start
            grammar_state = grammar_constraint.init_state()
            grammar_eos_ids = _grammar_eos_ids(self.tokenizer, stop_sequences)
            if _grammar_finished(grammar_constraint, grammar_state):
                # Only the empty output matches, so there is nothing to generate.
                return "", metrics
        
        generated_tokens = []
        generation_start = time.perf_counter()
        
        logits = self.target_model(input_ids, cache=self.target_cache)
        mx.eval(logits)
        
        last_logits = logits[:, -1, :]
        
        if grammar_constraint is not None:
            mask_start = time.perf_counter()
            valid_tokens = _grammar_choices(grammar_constraint, grammar_state, grammar_eos_ids)
            mask_times.append(time.perf_counter() - mask_start)
            
            if valid_tokens:
                last_logits = self._apply_grammar_mask(last_logits, valid_tokens)
            else:
                raise ValueError(
                    f"Grammar constraint has no valid tokens at initial state. "
                    f"Pattern: {regex}"
                )
        
        next_token = self._sample_token(last_logits, temperature, top_p)
        mx.eval(next_token)
        
        metrics["ttft"] = time.perf_counter() - generation_start
        
        token_id = next_token.item()
        generated_tokens.append(token_id)
        
        grammar_complete = False
        if grammar_constraint is not None and token_id not in grammar_eos_ids:
            previous_state = grammar_state
            grammar_state = grammar_constraint.advance_state(grammar_state, token_id)
            grammar_constraint.release_state(previous_state)
            if _grammar_finished(grammar_constraint, grammar_state):
                grammar_complete = True
        
        if not _has_stop_suffix(generated_tokens, stop_sequences) and not grammar_complete:
            for _ in range(max_tokens - 1):
                input_ids = mx.array([[token_id]])
                logits = self.target_model(input_ids, cache=self.target_cache)
                last_logits = logits[:, -1, :]
                
                if grammar_constraint is not None:
                    mask_start = time.perf_counter()
                    valid_tokens = _grammar_choices(
                        grammar_constraint, grammar_state, grammar_eos_ids
                    )
                    mask_times.append(time.perf_counter() - mask_start)
                    
                    if not valid_tokens:
                        raise ValueError(_NO_CONTINUATION)
                    
                    last_logits = self._apply_grammar_mask(last_logits, valid_tokens)
                
                next_token = self._sample_token(last_logits, temperature, top_p)
                mx.eval(next_token)
                
                token_id = next_token.item()
                generated_tokens.append(token_id)
                
                if grammar_constraint is not None and token_id not in grammar_eos_ids:
                    previous_state = grammar_state
                    grammar_state = grammar_constraint.advance_state(grammar_state, token_id)
                    grammar_constraint.release_state(previous_state)
                    if _grammar_finished(grammar_constraint, grammar_state):
                        break
                
                if _has_stop_suffix(generated_tokens, stop_sequences):
                    break
        
        generation_end = time.perf_counter()
        
        output_tokens = _trim_stop_suffix(generated_tokens, stop_sequences)
        output_text = self.tokenizer.decode(output_tokens) if output_tokens else ""
        
        metrics["generated_tokens"] = len(output_tokens)
        metrics["generation_time"] = generation_end - generation_start
        
        if metrics["generated_tokens"] > 0:
            metrics["tokens_per_second"] = (
                metrics["generated_tokens"] / metrics["generation_time"]
            )
        
        if mask_times:
            metrics["mask_time_total"] = sum(mask_times)
            metrics["mask_time_avg"] = sum(mask_times) / len(mask_times)
            metrics["mask_calls"] = len(mask_times)
        
        return output_text, metrics

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        gamma: int = 4,
        stop_tokens: Optional[List[Any]] = None,
        regex: Optional[str] = None,
        json_schema: Optional[str] = None,
        draft_grammar_aware: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Generator[Tuple[str, Optional[dict]], None, None]:
        if self.draft_model is None or self.target_model is None:
            self.load_models()

        self._reset_caches()

        if stop_tokens is None:
            stop_tokens = []
            if hasattr(self.tokenizer, 'eos_token_id'):
                eos = self.tokenizer.eos_token_id
                if isinstance(eos, int):
                    stop_tokens.append(eos)
                elif isinstance(eos, list):
                    stop_tokens.extend(eos)
        stop_sequences = _normalize_stop_sequences(stop_tokens)

        prompt_tokens = self.tokenizer.encode(prompt)
        grammar_active = regex is not None or json_schema is not None

        metrics = {
            "prompt_tokens": len(prompt_tokens),
            "generated_tokens": 0,
            "draft_tokens_proposed": 0,
            "draft_tokens_accepted": 0,
            "acceptance_rate": 0.0,
            "speculative_iterations": 0,
            "ttft": None,
            "generation_time": 0.0,
            "tokens_per_second": 0.0,
            "cache_mode": self.cache_mode,
            "grammar_constrained": grammar_active,
            "draft_grammar_aware": draft_grammar_aware and grammar_active,
            "mask_time_total": 0.0,
            "mask_time_avg": 0.0,
        }
        metrics.update(self._compile_metrics())

        grammar_constraint = None
        grammar_state = None
        grammar_eos_ids: List[int] = []

        if grammar_active:
            if _GrammarConstraint is None:
                raise RuntimeError("Grammar constraints require the Rust backend")

            grammar_constraint = _GrammarConstraint(self.vocab_bytes)

            compile_start = time.perf_counter()
            if json_schema is not None:
                grammar_constraint.compile_json_schema(json_schema)
            else:
                grammar_constraint.compile_regex(regex)
            metrics["grammar_compile_time"] = time.perf_counter() - compile_start

            grammar_state = grammar_constraint.init_state()
            grammar_eos_ids = _grammar_eos_ids(self.tokenizer, stop_sequences)
            if _grammar_finished(grammar_constraint, grammar_state):
                # Only the empty output matches, so there is nothing to generate.
                metrics["finish_reason"] = "grammar_complete"
                yield "", metrics
                return

        generated_tokens = []
        text_stream = TokenTextStream(self.tokenizer, stop_sequences)
        generation_start = time.perf_counter()
        mask_times = []

        input_ids = mx.array([prompt_tokens])

        draft_logits = self.draft_model(input_ids, cache=self.draft_cache)
        target_logits = self.target_model(input_ids, cache=self.target_cache)
        mx.eval(draft_logits, target_logits)

        first_token_logits = target_logits[:, -1, :]

        if grammar_constraint is not None:
            mask_start = time.perf_counter()
            valid_tokens = _grammar_choices(grammar_constraint, grammar_state, grammar_eos_ids)
            mask_times.append(time.perf_counter() - mask_start)

            if valid_tokens:
                first_token_logits = self._apply_grammar_mask(first_token_logits, valid_tokens)
            else:
                raise ValueError(f"no valid tokens at initial state. Pattern: {regex}")

        first_token = self._sample_token(first_token_logits, temperature, top_p)
        mx.eval(first_token)

        metrics["ttft"] = time.perf_counter() - generation_start

        token_id = first_token.item()
        generated_tokens.append(token_id)

        grammar_complete = False
        if grammar_constraint is not None and token_id not in grammar_eos_ids:
            previous_state = grammar_state
            grammar_state = grammar_constraint.advance_state(grammar_state, token_id)
            grammar_constraint.release_state(previous_state)
            if _grammar_finished(grammar_constraint, grammar_state):
                grammar_complete = True

        yield text_stream.update(generated_tokens), None

        if not _has_stop_suffix(generated_tokens, stop_sequences) and not grammar_complete:
            while len(generated_tokens) < max_tokens:
                metrics["speculative_iterations"] += 1

                cache_position_before_draft = self._get_cache_size(self.draft_cache)
                target_cache_position = self._get_cache_size(self.target_cache)

                draft_tokens = []
                current_token = token_id
                draft_grammar_state = grammar_state
                draft_temp_states = []

                draft_input = mx.array([[current_token]])
                draft_logits = self.draft_model(draft_input, cache=self.draft_cache)
                mx.eval(draft_logits)

                for _ in range(min(gamma, max_tokens - len(generated_tokens))):
                    draft_last_logits = draft_logits[:, -1, :]

                    if grammar_constraint is not None and draft_grammar_aware:
                        mask_start = time.perf_counter()
                        valid_tokens = _grammar_choices(
                            grammar_constraint, draft_grammar_state, grammar_eos_ids
                        )
                        mask_times.append(time.perf_counter() - mask_start)

                        if not valid_tokens:
                            if not draft_tokens:
                                raise ValueError(_NO_CONTINUATION)
                            break

                        draft_last_logits = self._apply_grammar_mask(draft_last_logits, valid_tokens)

                    next_draft = self._sample_token(draft_last_logits, temperature, top_p)
                    mx.eval(next_draft)
                    draft_token = next_draft.item()
                    draft_tokens.append(draft_token)

                    if (grammar_constraint is not None and draft_grammar_aware
                            and draft_token not in grammar_eos_ids):
                        draft_grammar_state = grammar_constraint.advance_state(
                            draft_grammar_state, draft_token
                        )
                        draft_temp_states.append(draft_grammar_state)
                        if _grammar_finished(grammar_constraint, draft_grammar_state):
                            break

                    if _has_stop_suffix(generated_tokens + draft_tokens, stop_sequences):
                        break

                    draft_input = mx.array([[draft_token]])
                    draft_logits = self.draft_model(draft_input, cache=self.draft_cache)
                    mx.eval(draft_logits)

                metrics["draft_tokens_proposed"] += len(draft_tokens)

                if not draft_tokens:
                    break

                verify_sequence = [current_token] + draft_tokens
                verify_input = mx.array([verify_sequence])

                target_logits = self.target_model(verify_input, cache=self.target_cache)
                mx.eval(target_logits)

                generated_before_verify = len(generated_tokens)
                accepted_count = 0
                verify_grammar_state = grammar_state
                verify_temp_states = []

                for i, draft_token in enumerate(draft_tokens):
                    target_pos_logits = target_logits[:, i:i+1, :].squeeze(1)

                    if grammar_constraint is not None:
                        mask_start = time.perf_counter()
                        valid_tokens = _grammar_choices(
                            grammar_constraint, verify_grammar_state, grammar_eos_ids
                        )
                        mask_times.append(time.perf_counter() - mask_start)

                        if not valid_tokens:
                            if i == 0:
                                raise ValueError(_NO_CONTINUATION)
                            break

                        target_pos_logits = self._apply_grammar_mask(target_pos_logits, valid_tokens)

                    target_pred = self._sample_token(target_pos_logits, temperature, top_p).item()

                    if draft_token == target_pred:
                        accepted_count += 1
                        generated_tokens.append(draft_token)

                        if grammar_constraint is not None and draft_token not in grammar_eos_ids:
                            verify_grammar_state = grammar_constraint.advance_state(
                                verify_grammar_state, draft_token
                            )
                            verify_temp_states.append(verify_grammar_state)
                            if _grammar_finished(grammar_constraint, verify_grammar_state):
                                grammar_complete = True
                                break

                        if _has_stop_suffix(generated_tokens, stop_sequences):
                            break
                    else:
                        generated_tokens.append(target_pred)

                        if grammar_constraint is not None and target_pred not in grammar_eos_ids:
                            verify_grammar_state = grammar_constraint.advance_state(
                                verify_grammar_state, target_pred
                            )
                            verify_temp_states.append(verify_grammar_state)
                            if _grammar_finished(grammar_constraint, verify_grammar_state):
                                grammar_complete = True
                        break

                metrics["draft_tokens_accepted"] += accepted_count

                if grammar_constraint is not None:
                    release_states = list(draft_temp_states)
                    release_states.extend(s for s in verify_temp_states if s != verify_grammar_state)
                    if grammar_state != verify_grammar_state:
                        release_states.append(grammar_state)
                    grammar_state = verify_grammar_state
                    if release_states:
                        grammar_constraint.release_states(release_states)

                tokens_added = len(generated_tokens) - generated_before_verify

                # Like the target, the draft keeps the accepted history minus the new
                # current token, which the next round feeds again.
                valid_draft_length = min(cache_position_before_draft + tokens_added,
                                         self._get_cache_size(self.draft_cache))
                self._rollback_cache(self.draft_cache, valid_draft_length)

                valid_target_length = target_cache_position + tokens_added
                self._rollback_cache(self.target_cache, valid_target_length)

                yield text_stream.update(generated_tokens), None

                if generated_tokens:
                    token_id = generated_tokens[-1]

                    if _has_stop_suffix(generated_tokens, stop_sequences) or grammar_complete:
                        break

                if len(generated_tokens) >= max_tokens:
                    break

        generation_end = time.perf_counter()
        metrics["finish_reason"] = finish_reason(
            generated_tokens, stop_sequences, grammar_complete, max_tokens,
        )

        output_tokens = _trim_stop_suffix(generated_tokens, stop_sequences)
        metrics["generated_tokens"] = len(output_tokens)
        metrics["generation_time"] = generation_end - generation_start

        if metrics["generated_tokens"] > 0:
            metrics["tokens_per_second"] = (
                metrics["generated_tokens"] / metrics["generation_time"]
            )

        if metrics["draft_tokens_proposed"] > 0:
            metrics["acceptance_rate"] = (
                metrics["draft_tokens_accepted"] / metrics["draft_tokens_proposed"]
            ) * 100

        if mask_times:
            metrics["mask_time_total"] = sum(mask_times)
            metrics["mask_time_avg"] = sum(mask_times) / len(mask_times)
            metrics["mask_calls"] = len(mask_times)

        if self.cache_mode == "paged":
            metrics["cache_stats"] = self._get_cache_stats()

        tail = text_stream.update(generated_tokens, final=True)
        if tail:
            yield tail, None
        yield "", metrics
    
