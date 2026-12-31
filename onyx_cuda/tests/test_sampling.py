"""Sampling: fixed noise for each output position lets speculation keep the target's own samples."""

from types import SimpleNamespace

import pytest
import torch

import onyx_cuda.generation as generation
import onyx_cuda.numerics as numerics
import onyx_cuda.speculative as speculative
from onyx_cuda.generation import TokenSampler
from onyx_cuda.masking import TokenMask
from onyx_cuda.vocabulary import TokenByteVocabulary

EOS = 0
TOKEN_BYTES = [b"", *(str(digit).encode() for digit in range(10)), b"a", b"b", b"ab", b"1a"]
VOCABULARY = TokenByteVocabulary(TOKEN_BYTES, 1, 1)
PROMPT = [1, 2, 3]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", DEVICES)
def test_sampler_draws_the_tokens_torch_multinomial_draws(device):
    for seed in range(20):
        logits = 3 * torch.randn((4, 1000), generator=torch.Generator().manual_seed(seed)).to(device)
        generator = torch.Generator(device).manual_seed(seed)
        expected = [torch.multinomial((row / 0.8).softmax(-1), 1, generator=generator).item() for row in logits]
        sampler = TokenSampler(0.8, 1.0, seed, logits.device)
        assert [sampler.select(logits[i:i + 1], i).item() for i in range(4)] == expected


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_positions_keep_their_noise_however_they_are_selected(device, top_p):
    logits = torch.randn((9, 500), generator=torch.Generator().manual_seed(1)).to(device)
    single = TokenSampler(1.0, top_p, 7, logits.device)
    expected = [single.select(logits[i:i + 1], i).item() for i in range(9)]

    batched = TokenSampler(1.0, top_p, 7, logits.device)
    wrong = -logits  # Scores after a rejected proposal.
    first = batched.select(torch.cat((logits[:2], wrong[2:6])), 0).tolist()
    assert first[:2] == expected[:2] and first[2:] != expected[2:6]
    assert batched.select(logits[2:4], 2).tolist() == expected[2:4]
    # A token the grammar forces is never sampled, but its position still has its row.
    assert batched.select(logits[7:], 7).tolist() == expected[7:]


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_rounding_that_reorders_close_tokens_rarely_changes_a_sample(top_p):
    # Batched and one-token forwards round logits differently. Noise that followed
    # probability ranks would swap these two tokens whenever one is sampled.
    logits = torch.tensor([2.0, 2.0009765625, 1.0, 0.5, -3.0]).expand(2000, -1)
    rounded = torch.tensor([2.0009765625, 2.0, 1.0, 0.5, -3.0]).expand(2000, -1)
    samples = [TokenSampler(1.0, top_p, 4, logits.device).select(scores, 0) for scores in (logits, rounded)]
    assert (samples[0] != samples[1]).sum() < 10
    assert (samples[0] < 2).sum() > 1000


def test_top_p_keeps_the_smallest_set_that_reaches_it():
    logits = torch.tensor([0.05, 0.4, 0.15, 0.3, 0.1]).log()[None]

    def sampled(top_p):
        return set(TokenSampler(1.0, top_p, 0, logits.device).select(logits.expand(3000, -1), 0).tolist())

    assert sampled(1.0) == {0, 1, 2, 3, 4}
    assert sampled(0.8) == {1, 2, 3}
    assert sampled(0.69) == {1, 3}
    assert sampled(1e-6) == {1}


@pytest.mark.parametrize("temperature, top_p", [(1.0, 1.0), (0.5, 1.0), (2.0, 0.9)])
def test_sampled_frequencies_match_the_probabilities(temperature, top_p):
    weights = torch.tensor([0.4, 0.3, 0.15, 0.1, 0.05])
    expected = (weights.log() / temperature).softmax(-1)
    if top_p < 1:
        expected[expected.cumsum(-1) - expected >= top_p] = 0
        expected /= expected.sum()
    count = 20_000
    tokens = TokenSampler(temperature, top_p, 3, weights.device).select(weights.log().expand(count, -1), 0)
    observed = torch.bincount(tokens, minlength=5) / count
    assert torch.all((observed - expected).abs() <= 5 * (expected * (1 - expected) / count).sqrt() + 1e-9)


class Model:
    """Random scores that depend on recent tokens. A draft sees the target's, blurred."""

    def __init__(self, blur=0.0, *, never=None, always=None, dtype=torch.float32):
        self.blur, self.never, self.always, self.dtype = blur, never, always, dtype

    def scores(self, history):
        generator = torch.Generator().manual_seed(hash(tuple(history[-3:])) & 0xFFFFFFFF)
        exact, noise = torch.randn((2, len(TOKEN_BYTES)), generator=generator)
        scores = 2 * exact + self.blur * noise
        if self.never is not None:
            scores[self.never] = -1000
        if self.always is not None:
            scores[self.always] = 1000
        return scores.to(self.dtype)


class Cache:
    device = torch.device("cpu")

    def __init__(self, history):
        self.history = history
        self.past_key_values = self
        self.attention_mask = torch.ones((1, 1))

    @property
    def length(self):
        return len(self.history)

    def extend(self, model, input_ids):
        rows = []
        for token in input_ids[0].tolist():
            self.history.append(token)
            rows.append(model.scores(self.history))
        return torch.stack(rows)[None]

    def extend_grammar_token(self, model, input_ids, choices):
        return apply_mask(self.extend(model, input_ids)[:, -1, :], choices).argmax(-1).item(), 1.0

    def crop(self, length):
        del self.history[length:]


def apply_mask(logits, valid, **_):
    """The CUDA-only grammar mask, for CPU logits and either form of choices."""
    if isinstance(valid, TokenMask):
        blocked = valid.blocked
    else:
        blocked = torch.ones(logits.shape[-1], dtype=torch.bool)
        blocked[valid] = False
    return logits.masked_fill(blocked, -torch.inf)


@pytest.fixture
def cpu_loops(monkeypatch):
    """Run both real generation loops on the CPU models above."""

    def prefill(model, prompt_ids, **_):
        cache = Cache(list(prompt_ids))
        logits = model.scores(cache.history)[None]
        return SimpleNamespace(logits=logits, past_key_values=cache, token_id=logits.argmax(-1))

    for module in (generation, speculative):
        monkeypatch.setattr(module, "prefill", prefill)
        monkeypatch.setattr(module, "CacheState", SimpleNamespace(from_prefill=lambda cache, device: cache))
        monkeypatch.setattr(module, "apply_grammar_mask", apply_mask)
    # Sampling must never reach greedy numerical recovery.
    monkeypatch.setattr(numerics, "snapshot_cache", lambda *_: pytest.fail("sampling needs no checkpoint"))
    return monkeypatch


@pytest.mark.parametrize("temperature, top_p", [(0.7, 0.8), (1.0, 1.0), (1.6, 0.6)])
@pytest.mark.parametrize("grammar", [None, "id lists", "device masks"])
def test_a_seed_gives_the_same_output_with_and_without_speculation(cpu_loops, grammar, temperature, top_p):
    if grammar == "id lists":
        cpu_loops.setattr(speculative, "grammar_argmax", lambda *args, **_: apply_mask(*args).argmax(-1))
    elif grammar == "device masks":
        initialize = generation._initialize_grammar_constraint

        def masked(*args):
            constraint, _ = initialize(*args)
            constraint = generation._MaskedGrammar(constraint, torch.device("cpu"))
            return constraint, constraint.init_state()

        for module in (generation, speculative):
            cpu_loops.setattr(module, "_initialize_grammar_constraint", masked)
    accepted = rejected = 0
    reasons = set()
    for seed in range(60):
        options = dict(max_tokens=(1, 2, 3, 14)[seed % 4], eos_token_ids=[EOS], stop_sequences=[[5, 6], [7]],
                       temperature=temperature, top_p=top_p, seed=seed)
        if grammar is not None:
            options.update(regex="([0-9]|ab?){2,9}", token_byte_vocabulary=VOCABULARY)
        expected = generation.generate_tokens(Model(), PROMPT, **options)
        result = speculative.generate_speculative(Model(blur=0.8), Model(), PROMPT, gamma=4, **options)
        assert (result.token_ids, result.finish_reason) == (expected.token_ids, expected.finish_reason)
        assert result.past_key_values.history == [*PROMPT, *result.token_ids[:-1]]
        reasons.add(result.finish_reason)
        accepted += result.speculation.accepted_proposal_count
        rejected += result.speculation.proposed_token_count - result.speculation.accepted_proposal_count
    # The comparison covers accepted and rejected proposals and every way to finish.
    assert accepted > 10 and rejected > 10 and reasons == {"length", "stop", "eos"}


def test_sampling_skips_recovery_of_tied_scores(cpu_loops):
    # Equal FP16 scores would make greedy verification replay from a checkpoint.
    flat = Model(dtype=torch.float16)
    flat.scores = lambda history: torch.zeros(len(TOKEN_BYTES), dtype=torch.float16)
    options = dict(max_tokens=20, eos_token_ids=[], temperature=1.0, seed=5)
    expected = generation.generate_tokens(flat, PROMPT, **options)
    result = speculative.generate_speculative(flat, flat, PROMPT, gamma=4, **options)
    assert result.token_ids == expected.token_ids and len(set(result.token_ids)) > 5
    assert result.speculation.replay_stats["verification_replays"] == 0


def test_sampling_stops_drafting_that_keeps_being_rejected(cpu_loops):
    options = dict(max_tokens=200, eos_token_ids=[], seed=2)
    target = Model(never=9)

    def proposed(draft, temperature):
        result = speculative.generate_speculative(
            draft, target, PROMPT, gamma=4, temperature=temperature, **options)
        assert result.token_ids == generation.generate_tokens(
            target, PROMPT, temperature=temperature, **options).token_ids
        return result.speculation.proposed_token_count, result.speculation.accepted_proposal_count

    # A useless draft loses its credit, then the target finishes the request alone.
    wasted, accepted = proposed(Model(always=9), 1.0)
    assert accepted == 0
    assert speculative._SAMPLED_DRAFT_CREDIT <= wasted < speculative._SAMPLED_DRAFT_CREDIT + 4
    # A useful one keeps drafting to the end, however long the request is.
    drafted, accepted = proposed(Model(never=9), 0.3)
    assert accepted > 100 and drafted > 150


def test_greedy_requests_keep_drafting_after_rejections(cpu_loops):
    cpu_loops.setattr(numerics, "snapshot_cache", lambda cache: cache)
    result = speculative.generate_speculative(
        Model(always=9), Model(never=9), PROMPT, max_tokens=60, gamma=4, eos_token_ids=[])
    assert result.speculation.accepted_proposal_count == 0
    assert result.speculation.proposed_token_count > 200
