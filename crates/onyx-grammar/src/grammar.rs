//! Internal grammar façade, opaque state registry, and valid-token scan cache.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::constraint::{ConstraintEngine, ConstraintError, ScanKey};
use crate::json_engine::{CompiledJsonSchema, JsonEngine};
use crate::regex_engine::{CompiledRegex, RegexEngine};

/// Scans kept per compiled grammar. A document revisits few distinct states
/// (13-18 in the measured long-text JSON cases); an entry is a vocabulary bitset.
pub const DEFAULT_SCAN_CACHE_ENTRIES: usize = 256;

/// Maximum distinct `changed` dependent-token override combinations cached per
/// base `ScanEntry` for stable scan ID reuse.
const MAX_VARIANTS_PER_SCAN_ENTRY: usize = 64;

/// Shared immutable token-byte vocabulary reusable across `GrammarConstraint`
/// instances without copying or re-marshaling per request.
#[derive(Clone)]
pub struct TokenVocabulary {
    tokens: Arc<Vec<Vec<u8>>>,
}

impl TokenVocabulary {
    pub fn new(vocabulary: Vec<Vec<u8>>) -> Result<Self, ConstraintError> {
        if vocabulary.is_empty() {
            return Err(ConstraintError::InvalidState(
                "Vocabulary cannot be empty".into(),
            ));
        }
        Ok(Self {
            tokens: Arc::new(vocabulary),
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub(crate) fn as_arc(&self) -> &Arc<Vec<Vec<u8>>> {
        &self.tokens
    }
}

/// One vocabulary scan. `dependent` lists tokens whose validity also depends on
/// state outside the scan key, with their validity when scanned.
struct ScanEntry {
    id: u64,
    bits: Vec<u64>,
    count: usize,
    dependent: Vec<(usize, bool)>,
}

impl ScanEntry {
    fn contains(&self, token_id: usize) -> bool {
        self.bits[token_id / 64] & (1 << (token_id % 64)) != 0
    }
}

/// A cached entry plus rechecked tokens that now differ from it. The id names
/// the exact token set, so callers may cache masks derived from it.
#[derive(Clone)]
struct Scan {
    id: u64,
    entry: Arc<ScanEntry>,
    changed: Vec<(usize, bool)>,
}

impl Scan {
    fn is_valid(&self, token_id: usize) -> bool {
        match self.changed.iter().find(|(token, _)| *token == token_id) {
            Some(&(_, valid)) => valid,
            None => self.entry.contains(token_id),
        }
    }

    fn count(&self) -> usize {
        let added = self.changed.iter().filter(|(_, valid)| *valid).count();
        self.entry.count + added - (self.changed.len() - added)
    }

    fn token_ids(&self) -> Vec<usize> {
        let mut ids = Vec::with_capacity(self.entry.count);
        for (index, &word) in self.entry.bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                ids.push(index * 64 + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
        if !self.changed.is_empty() {
            ids.retain(|&token| self.is_valid(token));
            ids.extend(self.changed.iter().filter(|(_, valid)| *valid).map(|(token, _)| *token));
            ids.sort_unstable();
        }
        ids
    }

    /// Fill a caller-owned byte buffer with 1 where a token is not selectable
    /// and 0 where it is selectable (including any caller-permitted EOS tokens).
    fn fill_blocked_mask(
        &self,
        mask: &mut [u8],
        eos_token_ids: &[usize],
    ) -> Result<(), ConstraintError> {
        let vocab_size = mask.len();
        mask.fill(1);
        for (word_index, &word) in self.entry.bits.iter().enumerate() {
            let mut bits = word;
            if bits == 0 {
                continue;
            }
            let base = word_index * 64;
            if bits == u64::MAX && base + 64 <= vocab_size {
                mask[base..base + 64].fill(0);
                continue;
            }
            while bits != 0 {
                let token = base + bits.trailing_zeros() as usize;
                mask[token] = 0;
                bits &= bits - 1;
            }
        }
        for &(token, valid) in &self.changed {
            mask[token] = u8::from(!valid);
        }
        for &eos in eos_token_ids {
            if eos >= vocab_size {
                return Err(ConstraintError::InvalidTokenId {
                    token_id: eos,
                    vocab_size,
                });
            }
            mask[eos] = 0;
        }
        Ok(())
    }

    /// One byte per token: 1 where the token is not selectable.
    fn blocked_mask(&self, vocab_size: usize) -> Vec<u8> {
        let mut mask = vec![1u8; vocab_size];
        self.fill_blocked_mask(&mut mask, &[])
            .expect("empty eos_token_ids cannot fail bounds check");
        mask
    }
}

/// A regex or JSON schema compiled without a vocabulary. Compiling is the
/// expensive step; installing into a constraint only shares the result, so one
/// compilation can validate a request and then serve its generation.
#[derive(Clone)]
pub enum CompiledGrammar {
    Regex(CompiledRegex),
    JsonSchema(CompiledJsonSchema),
}

impl CompiledGrammar {
    pub fn regex(pattern: &str) -> Result<Self, ConstraintError> {
        CompiledRegex::new(pattern).map(Self::Regex)
    }

    pub fn json_schema(schema: &str) -> Result<Self, ConstraintError> {
        CompiledJsonSchema::new(schema).map(Self::JsonSchema)
    }
}

// Python bindings compile and scan with the GIL released, which moves a
// constraint to another thread and shares compiled grammars between threads.
const _: () = {
    const fn thread_safe<T: Send + Sync>() {}
    thread_safe::<TokenVocabulary>();
    thread_safe::<GrammarConstraint>();
    thread_safe::<CompiledGrammar>();
};

struct StateEntry {
    engine: Box<dyn ConstraintEngine>,
    // Immutable engines can reuse their resolved scan across consecutive calls
    // (e.g. prefetch -> scan_state -> fill_blocked_token_mask) without rescanning.
    cached_scan: Option<Scan>,
}

pub struct GrammarConstraint {
    // Shared with every installed engine rather than copied per compilation.
    vocabulary: Arc<Vec<Vec<u8>>>,
    initial_engine: Option<Box<dyn ConstraintEngine>>,
    states: HashMap<u32, StateEntry>,
    next_state_id: u32,
    scan_capacity: usize,
    scans: HashMap<ScanKey, Arc<ScanEntry>>,
    scan_order: VecDeque<ScanKey>,
    // Maps base ScanEntry.id -> (changed dependent-token overrides -> stable scan id)
    // so repeated states with identical non-empty overrides reuse the same GPU mask.
    scan_variants: HashMap<u64, HashMap<Vec<(usize, bool)>, u64>>,
    next_scan_id: u64,
}

impl GrammarConstraint {
    fn compiled_initial_engine(&self) -> Result<&dyn ConstraintEngine, ConstraintError> {
        self.initial_engine.as_deref().ok_or_else(|| {
            ConstraintError::InvalidState(
                "No constraint compiled. Call compile_regex or compile_json_schema first.".into(),
            )
        })
    }

    fn state_engine(&self, state: u32) -> Result<&dyn ConstraintEngine, ConstraintError> {
        self.states
            .get(&state)
            .map(|entry| entry.engine.as_ref())
            .ok_or_else(|| {
                ConstraintError::InvalidState(format!("Unknown grammar state handle: {state}"))
            })
    }

    fn insert_state(&mut self, engine: Box<dyn ConstraintEngine>) -> Result<u32, ConstraintError> {
        let state_id = self.next_state_id;
        self.next_state_id = self.next_state_id.checked_add(1).ok_or_else(|| {
            ConstraintError::InvalidState("Grammar state handle counter overflowed".into())
        })?;
        self.states.insert(
            state_id,
            StateEntry {
                engine,
                cached_scan: None,
            },
        );
        Ok(state_id)
    }

    fn install_engine(&mut self, engine: Box<dyn ConstraintEngine>) {
        self.initial_engine = Some(engine);
        self.states.clear();
        self.next_state_id = 1;
        self.scans.clear();
        self.scan_order.clear();
        self.scan_variants.clear();
    }

    pub fn new(vocabulary: Vec<Vec<u8>>) -> Result<Self, ConstraintError> {
        Self::with_scan_cache(vocabulary, DEFAULT_SCAN_CACHE_ENTRIES)
    }

    /// A scan capacity of 0 disables the cache; every scan is then fresh.
    pub fn with_scan_cache(
        vocabulary: Vec<Vec<u8>>,
        scan_capacity: usize,
    ) -> Result<Self, ConstraintError> {
        let vocab = TokenVocabulary::new(vocabulary)?;
        Ok(Self::with_vocabulary_and_scan_cache(&vocab, scan_capacity))
    }

    pub fn from_vocabulary(vocabulary: &TokenVocabulary) -> Self {
        Self::with_vocabulary_and_scan_cache(vocabulary, DEFAULT_SCAN_CACHE_ENTRIES)
    }

    pub fn with_vocabulary_and_scan_cache(
        vocabulary: &TokenVocabulary,
        scan_capacity: usize,
    ) -> Self {
        Self {
            vocabulary: Arc::clone(vocabulary.as_arc()),
            initial_engine: None,
            states: HashMap::new(),
            next_state_id: 1,
            scan_capacity,
            scans: HashMap::new(),
            scan_order: VecDeque::new(),
            scan_variants: HashMap::new(),
            next_scan_id: 1,
        }
    }

    pub fn compile_regex(&mut self, pattern: &str) -> Result<(), ConstraintError> {
        self.install(&CompiledGrammar::regex(pattern)?);
        Ok(())
    }

    pub fn compile_json_schema(&mut self, schema: &str) -> Result<(), ConstraintError> {
        self.install(&CompiledGrammar::json_schema(schema)?);
        Ok(())
    }

    /// Replace the grammar with an already compiled one, as compiling it here
    /// would; previous state handles become invalid.
    pub fn install(&mut self, grammar: &CompiledGrammar) {
        let vocabulary = Arc::clone(&self.vocabulary);
        let engine: Box<dyn ConstraintEngine> = match grammar {
            CompiledGrammar::Regex(regex) => Box::new(RegexEngine::from_compiled(vocabulary, regex)),
            CompiledGrammar::JsonSchema(schema) => {
                Box::new(JsonEngine::from_compiled(vocabulary, schema))
            }
        };
        self.install_engine(engine);
    }

    pub fn init_state(&mut self) -> Result<u32, ConstraintError> {
        let engine = self.compiled_initial_engine()?.clone_box();
        self.insert_state(engine)
    }

    pub fn advance_state(&mut self, state: u32, token_id: usize) -> Result<u32, ConstraintError> {
        if token_id >= self.vocabulary.len() {
            return Err(ConstraintError::InvalidTokenId {
                token_id,
                vocab_size: self.vocabulary.len(),
            });
        }

        let mut engine = self.state_engine(state)?.clone_box();
        engine.advance(token_id)?;
        self.insert_state(engine)
    }

    /// Whether `state` already holds a resolved scan (for fast GIL-held checks).
    pub fn has_cached_scan(&self, state: u32) -> bool {
        self.states
            .get(&state)
            .is_some_and(|entry| entry.cached_scan.is_some())
    }

    /// Scan through the cache; a hit rechecks only its output-dependent tokens.
    fn scan(&mut self, state: u32) -> Result<Scan, ConstraintError> {
        if let Some(cached) = self
            .states
            .get(&state)
            .ok_or_else(|| {
                ConstraintError::InvalidState(format!("Unknown grammar state handle: {state}"))
            })?
            .cached_scan
            .as_ref()
        {
            return Ok(cached.clone());
        }

        let engine = self.states.get(&state).unwrap().engine.as_ref();
        let key = if self.scan_capacity > 0 { engine.scan_key() } else { None };
        let resolved = if let Some(entry) = key.as_ref().and_then(|key| self.scans.get(key)) {
            let entry = Arc::clone(entry);
            let changed: Vec<(usize, bool)> = entry
                .dependent
                .iter()
                .filter_map(|&(token, valid)| {
                    let now = engine.is_valid_token(token);
                    (now != valid).then_some((token, now))
                })
                .collect();
            let id = if changed.is_empty() {
                entry.id
            } else {
                let variants = self.scan_variants.entry(entry.id).or_default();
                if let Some(&variant_id) = variants.get(&changed) {
                    variant_id
                } else {
                    let variant_id = self.next_scan_id;
                    self.next_scan_id += 1;
                    if variants.len() < MAX_VARIANTS_PER_SCAN_ENTRY {
                        variants.insert(changed.clone(), variant_id);
                    }
                    variant_id
                }
            };
            Scan { id, entry, changed }
        } else {
            let (valid, dependent) = engine.scan();
            let mut bits = vec![0u64; self.vocabulary.len().div_ceil(64)];
            for &token in &valid {
                bits[token / 64] |= 1 << (token % 64);
            }
            let mut entry = ScanEntry {
                id: self.next_scan_id,
                bits,
                count: valid.len(),
                dependent: Vec::new(),
            };
            entry.dependent = dependent
                .into_iter()
                .map(|token| (token, entry.contains(token)))
                .collect();
            self.next_scan_id += 1;
            let entry = Arc::new(entry);
            if let Some(key) = key {
                if self.scans.len() >= self.scan_capacity {
                    if let Some(oldest) = self.scan_order.pop_front() {
                        if let Some(evicted) = self.scans.remove(&oldest) {
                            self.scan_variants.remove(&evicted.id);
                        }
                    }
                }
                self.scans.insert(key.clone(), Arc::clone(&entry));
                self.scan_order.push_back(key);
            }
            Scan {
                id: entry.id,
                entry,
                changed: Vec::new(),
            }
        };

        if self.scan_capacity > 0 {
            if let Some(state_entry) = self.states.get_mut(&state) {
                state_entry.cached_scan = Some(resolved.clone());
            }
        }
        Ok(resolved)
    }

    pub fn get_valid_token_ids(&mut self, state: u32) -> Result<Vec<usize>, ConstraintError> {
        Ok(self.scan(state)?.token_ids())
    }

    /// An id naming the exact valid-token set, and its size.
    pub fn scan_valid_tokens(&mut self, state: u32) -> Result<(u64, usize), ConstraintError> {
        let scan = self.scan(state)?;
        Ok((scan.id, scan.count()))
    }

    /// Combined `(scan_id, valid_count, is_match)` lookup for one state handle.
    pub fn scan_state(&mut self, state: u32) -> Result<(u64, usize, bool), ConstraintError> {
        let scan = self.scan(state)?;
        let is_match = self.state_engine(state)?.is_finished();
        Ok((scan.id, scan.count(), is_match))
    }

    pub fn blocked_token_mask(&mut self, state: u32) -> Result<Vec<u8>, ConstraintError> {
        let vocab_size = self.vocabulary.len();
        Ok(self.scan(state)?.blocked_mask(vocab_size))
    }

    /// Fill `out` directly with the blocked mask (1 = blocked, 0 = valid or EOS).
    pub fn fill_blocked_token_mask(
        &mut self,
        state: u32,
        out: &mut [u8],
        eos_token_ids: &[usize],
    ) -> Result<(), ConstraintError> {
        let vocab_size = self.vocabulary.len();
        if out.len() != vocab_size {
            return Err(ConstraintError::InvalidState(format!(
                "Mask buffer length {} does not match vocabulary size {}",
                out.len(),
                vocab_size
            )));
        }
        let scan = self.scan(state)?;
        scan.fill_blocked_mask(out, eos_token_ids)
    }

    pub fn is_match_state(&self, state: u32) -> Result<bool, ConstraintError> {
        Ok(self.state_engine(state)?.is_finished())
    }

    pub fn is_dead_state(&self, state: u32) -> Result<bool, ConstraintError> {
        Ok(self.state_engine(state)?.is_dead())
    }

    pub fn reset(&mut self) -> Result<(), ConstraintError> {
        let _ = self.compiled_initial_engine()?;
        self.states.clear();
        self.next_state_id = 1;
        Ok(())
    }

    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }

    pub fn release_state(&mut self, state: u32) -> Result<(), ConstraintError> {
        if self.states.remove(&state).is_none() {
            return Err(ConstraintError::InvalidState(format!(
                "Unknown grammar state handle: {state}"
            )));
        }
        Ok(())
    }

    pub fn release_states(&mut self, states: Vec<u32>) -> Result<(), ConstraintError> {
        if let Some(state) = states.iter().find(|state| !self.states.contains_key(state)) {
            return Err(ConstraintError::InvalidState(format!(
                "Unknown grammar state handle: {state}"
            )));
        }
        for state in states {
            self.states.remove(&state);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_vocab() -> Vec<Vec<u8>> {
        vec![
            b"The".to_vec(),
            b" year".to_vec(),
            b" is".to_vec(),
            b" ".to_vec(),
            b"2".to_vec(),
            b"0".to_vec(),
            b"1".to_vec(),
            b"9".to_vec(),
            b"hello".to_vec(),
            b"world".to_vec(),
        ]
    }

    #[test]
    fn test_create_constraint() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        assert_eq!(constraint.vocab_size(), 10);
        assert!(GrammarConstraint::new(Vec::new()).is_err());
        assert!(constraint.init_state().is_err());
    }

    #[test]
    fn test_compile_and_init() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        constraint.compile_regex("The year is [0-9]{4}").unwrap();
        let old_state = constraint.init_state().unwrap();
        assert_eq!(old_state, 1);

        constraint.compile_regex("hello").unwrap();
        assert!(constraint.get_valid_token_ids(old_state).is_err());
        let replacement = constraint.init_state().unwrap();
        assert_eq!(replacement, 1);

        constraint.reset().unwrap();
        assert!(constraint.get_valid_token_ids(replacement).is_err());
        assert_eq!(constraint.init_state().unwrap(), 1);
    }

    #[test]
    fn test_advance_state() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        constraint.compile_regex("The year is [0-9]{4}").unwrap();

        let state0 = constraint.init_state().unwrap();
        let state1 = constraint.advance_state(state0, 0).unwrap();
        assert_ne!(state0, state1);
        assert!(!constraint.is_dead_state(state1).unwrap());

        let initial_valid = constraint.get_valid_token_ids(state0).unwrap();
        let advanced_valid = constraint.get_valid_token_ids(state1).unwrap();
        assert!(initial_valid.contains(&0));
        assert!(!initial_valid.contains(&1));
        assert!(advanced_valid.contains(&1));
        assert!(matches!(
            constraint.advance_state(state0, 10),
            Err(ConstraintError::InvalidTokenId {
                token_id: 10,
                vocab_size: 10
            })
        ));
    }

    #[test]
    fn test_valid_tokens_filtering() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        constraint.compile_regex("The year is [0-9]{4}").unwrap();

        let state = constraint.init_state().unwrap();
        let valid = constraint.get_valid_token_ids(state).unwrap();
        assert!(valid.contains(&0));
        assert!(!valid.contains(&8));
    }

    #[test]
    fn test_regex_state_handles_are_independent() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        constraint.compile_regex("The year").unwrap();

        let initial = constraint.init_state().unwrap();
        let after_the = constraint.advance_state(initial, 0).unwrap();
        let initial_valid = constraint.get_valid_token_ids(initial).unwrap();
        let after_the_valid = constraint.get_valid_token_ids(after_the).unwrap();

        assert!(initial_valid.contains(&0));
        assert!(!initial_valid.contains(&1));
        assert!(after_the_valid.contains(&1));
        assert!(!after_the_valid.contains(&0));

        constraint.release_state(after_the).unwrap();
        assert!(constraint.get_valid_token_ids(after_the).is_err());
        constraint.release_states(vec![initial]).unwrap();
        assert!(constraint.get_valid_token_ids(initial).is_err());
    }

    #[test]
    fn test_json_state_handles_are_independent() {
        let vocab = vec![
            b"{".to_vec(),
            b"\"a\"".to_vec(),
            b"\"b\"".to_vec(),
            b":".to_vec(),
            b"\"".to_vec(),
            b"1".to_vec(),
        ];
        let schema =
            r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"number"}}}"#;
        let mut constraint = GrammarConstraint::new(vocab).unwrap();
        constraint.compile_json_schema(schema).unwrap();

        let initial = constraint.init_state().unwrap();
        let in_object = constraint.advance_state(initial, 0).unwrap();
        let after_a_key = constraint.advance_state(in_object, 1).unwrap();
        let after_a_colon = constraint.advance_state(after_a_key, 3).unwrap();
        let after_b_key = constraint.advance_state(in_object, 2).unwrap();
        let after_b_colon = constraint.advance_state(after_b_key, 3).unwrap();

        let valid_for_a = constraint.get_valid_token_ids(after_a_colon).unwrap();
        let valid_for_b = constraint.get_valid_token_ids(after_b_colon).unwrap();
        assert!(valid_for_a.contains(&4));
        assert!(!valid_for_a.contains(&5));
        assert!(valid_for_b.contains(&5));
        assert!(!valid_for_b.contains(&4));

        constraint
            .release_states(vec![after_a_colon, after_b_colon])
            .unwrap();
        assert!(constraint.get_valid_token_ids(after_a_colon).is_err());
        assert!(constraint.get_valid_token_ids(after_b_colon).is_err());
    }

    fn byte_vocabulary() -> Vec<Vec<u8>> {
        let mut vocabulary: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
        vocabulary.extend([
            b"\"}".to_vec(),
            b"\"},".to_vec(),
            b"\",\"".to_vec(),
            b"\"} \n".to_vec(),
            b"ab".to_vec(),
            b" c".to_vec(),
            "é".as_bytes().to_vec(),
            b"\\n".to_vec(),
            b"\\u00".to_vec(),
            b"12".to_vec(),
            b"]}".to_vec(),
            b"}]".to_vec(),
            Vec::new(),
            b"\n  ".to_vec(),
            b"      ".to_vec(),
            b",\n    \"".to_vec(),
        ]);
        vocabulary
    }

    fn compiled(scan_capacity: usize, grammar: &str, json: bool) -> (GrammarConstraint, u32) {
        let mut constraint =
            GrammarConstraint::with_scan_cache(byte_vocabulary(), scan_capacity).unwrap();
        if json {
            constraint.compile_json_schema(grammar).unwrap();
        } else {
            constraint.compile_regex(grammar).unwrap();
        }
        let state = constraint.init_state().unwrap();
        (constraint, state)
    }

    #[test]
    fn cached_scans_match_fresh_scans_at_every_byte() {
        // Its parser states repeat, but near the format's own limit of 253
        // characters they allow fewer of them.
        let longest_host = format!("\"{}a\"", "a.".repeat(126));
        let cases = [
            (
                r#"{"type":"object","properties":{"title":{"type":"string"},"summary":{"type":"string"}},"required":["title","summary"],"additionalProperties":false}"#,
                r#"{"title":"ab ab","summary":"a \"q\" é é\n done"}"#,
                true,
            ),
            (
                r#"{"type":"array","items":{"type":"object","properties":{"name":{"type":"string","minLength":2},"note":{"type":"string","maxLength":4}},"required":["name"]},"minItems":2,"maxItems":3}"#,
                r#"[{"name":"aaa","note":"bcd"},{"name":"xy"}]"#,
                true,
            ),
            (r#"{"type":"string","pattern":"^a+b?$"}"#, r#""aaab""#, true),
            (r#"{"type":"string","format":"hostname"}"#, &longest_host, true),
            (
                r#"{"type":"object","properties":{"day":{"type":["string","null"],"format":"date"},"at":{"type":"string","format":"time"}}}"#,
                r#"{"at":"08:30:06Z","day":"2024-02-29"}"#,
                true,
            ),
            (r#"{"enum":["red","green",12]}"#, "12", true),
            (
                r##"{"type":"array","items":{"anyOf":[{"$ref":"#/$defs/note"},{"const":"ab"},{"type":"integer"},{"type":"number"},{"type":"null"}]},"$defs":{"note":{"type":"object","properties":{"text":{"anyOf":[{"type":"string","minLength":2},{"type":"null"}]},"kind":{"const":"n"}},"required":["text"]}}}"##,
                r#"[{"text":"abab","kind":"n"},{"text":null},"ab",12,-2.5,null]"#,
                true,
            ),
            (
                r#"{"type":"array","items":{"anyOf":[{"type":"object","properties":{"a":{"type":"string"},"k":{"const":"x"}},"required":["k"]},{"type":"object","properties":{"a":{"type":"string","maxLength":3},"k":{"const":"y"}},"required":["k"]},{"type":"object","properties":{"a":{"anyOf":[{"const":"aa"},{"type":"integer"}]}}}]}}"#,
                r#"[{"a":"aaa","k":"y"},{"a":"aaaa","k":"x"},{"a":"aa"},{"a":12}]"#,
                true,
            ),
            (
                r#"{"anyOf":[{"const":1},{"type":"integer","minimum":12},{"type":"number"}]}"#,
                "1250",
                true,
            ),
            (r#"{"type":"array","items":{"type":"number"}}"#, "[1,-2.5,30]", true),
            (
                r#"{"type":"object","properties":{"a":{"type":"integer","minimum":-20,"maximum":120},"b":{"type":"integer","minimum":12}}}"#,
                r#"{"a":12,"b":12}"#,
                true,
            ),
            ("(ab|a)+c?", "abaabc", false),
            // Whitespace that runs up to its limit, and shorter runs in the same places.
            (
                r#"{"type":"array","items":{"type":"object","properties":{"a":{"type":"integer"},"b":{"anyOf":[{"enum":[1,12]},{"type":"number"}]}}}}"#,
                "\n\n[\n     {\n         \"a\"          : 1,\n    \"b\": 12       }  , {\"a\" :1, \"b\":\t1}\r\n]",
                true,
            ),
        ];
        for (grammar, document, json) in cases {
            let (mut fresh, mut fresh_state) = compiled(0, grammar, json);
            let (mut cached, mut cached_state) = compiled(256, grammar, json);
            // One entry forces an eviction whenever two states alternate.
            let (mut tiny, mut tiny_state) = compiled(1, grammar, json);
            let tiny_initial = tiny.init_state().unwrap();
            for byte in document.bytes().map(Some).chain(std::iter::once(None)) {
                let expected = fresh.get_valid_token_ids(fresh_state).unwrap();
                for _ in 0..2 {
                    assert_eq!(cached.get_valid_token_ids(cached_state).unwrap(), expected, "{grammar}");
                    let (_, count) = cached.scan_valid_tokens(cached_state).unwrap();
                    assert_eq!(count, expected.len());
                    let mask = cached.blocked_token_mask(cached_state).unwrap();
                    let unblocked: Vec<usize> = (0..mask.len()).filter(|&t| mask[t] == 0).collect();
                    assert_eq!(unblocked, expected);
                    tiny.get_valid_token_ids(tiny_initial).unwrap();
                    assert_eq!(tiny.get_valid_token_ids(tiny_state).unwrap(), expected);
                }
                if let Some(byte) = byte {
                    let token = byte as usize;
                    fresh_state = fresh.advance_state(fresh_state, token).unwrap();
                    cached_state = cached.advance_state(cached_state, token).unwrap();
                    tiny_state = tiny.advance_state(tiny_state, token).unwrap();
                }
            }
        }
    }

    #[test]
    fn plain_string_positions_share_one_scan() {
        let schema = r#"{"type":"object","properties":{"text":{"type":"string"}}}"#;
        let (mut constraint, mut state) = compiled(256, schema, true);
        let mut ids = Vec::new();
        for (index, byte) in br#"{"text":"abcab"#.iter().enumerate() {
            state = constraint.advance_state(state, *byte as usize).unwrap();
            if index >= 8 {
                ids.push(constraint.scan_valid_tokens(state).unwrap().0);
            }
        }
        // The closing `"}` completes the document at every position; its
        // recheck agrees, so every position reuses the first scan.
        assert_eq!(ids.len(), 6);
        assert!(ids.iter().all(|id| *id == ids[0]), "{ids:?}");
    }

    #[test]
    fn whitespace_splits_scans_only_in_its_own_gap() {
        let schema = r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}}}"#;
        let (mut constraint, start) = compiled(256, schema, true);
        let mut scan_after = |text: &str| {
            let mut state = start;
            for byte in text.bytes() {
                state = constraint.advance_state(state, byte as usize).unwrap();
            }
            constraint.scan_valid_tokens(state).unwrap()
        };
        // Compact and pretty-printed output share every scan outside the gaps.
        for (compact, pretty) in [
            ("{", "\n{"),
            ("{\"", "{\n    \""),
            ("{\"a\"", "{\n  \"a\""),
            ("{\"a\":", "{\n  \"a\" :"),
            ("{\"a\":\"x", "{\n  \"a\": \"x"),
            ("{\"a\":\"x\",\"b\":1", "{\n\t\"a\": \"x\",\n\t\"b\": 1"),
        ] {
            assert_eq!(scan_after(compact), scan_after(pretty), "{pretty:?}");
        }
        // Within one, repeated visits do, and fewer tokens fit as it fills up.
        let gaps: Vec<_> = (0..=6).map(|length| scan_after(&format!("{{{}", " ".repeat(length)))).collect();
        assert_eq!(gaps[3], scan_after("{\n\t "));
        assert!(gaps.windows(2).all(|pair| pair[0].0 != pair[1].0 && pair[0].1 >= pair[1].1), "{gaps:?}");
        // At the limit only the closing brace and the start of a key are left.
        assert_eq!(gaps[6].1, 2);
    }

    #[test]
    fn changed_dependent_tokens_reuse_stable_scan_id() {
        // First string ("a") cannot close the object because required "b" is missing;
        // second string ("b") hits the same ScanKey with non-empty `changed` because
        // `"}` becomes valid. Every position in "b" must share one stable scan id.
        let schema = r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a","b"],"additionalProperties":false}"#;
        let (mut constraint, mut state) = compiled(256, schema, true);
        let mut ids_in_a = Vec::new();
        let mut ids_in_b = Vec::new();
        let prefix_a = br#"{"a":"xyz"#;
        let middle = br#"","b":""#;
        let suffix_b = br#"uvwxy"#;
        for (index, &byte) in prefix_a.iter().enumerate() {
            state = constraint.advance_state(state, byte as usize).unwrap();
            if index >= 5 {
                let (id, count, is_match) = constraint.scan_state(state).unwrap();
                assert!(!is_match);
                assert!(count > 0);
                ids_in_a.push(id);
            }
        }
        for &byte in middle {
            state = constraint.advance_state(state, byte as usize).unwrap();
        }
        for &byte in suffix_b {
            state = constraint.advance_state(state, byte as usize).unwrap();
            let (id, _, _) = constraint.scan_state(state).unwrap();
            ids_in_b.push(id);
            // Calling again on the same state must return the exact same id.
            assert_eq!(constraint.scan_valid_tokens(state).unwrap().0, id);
        }
        assert!(ids_in_a.iter().all(|id| *id == ids_in_a[0]), "{ids_in_a:?}");
        assert!(ids_in_b.iter().all(|id| *id == ids_in_b[0]), "{ids_in_b:?}");
        assert_ne!(ids_in_a[0], ids_in_b[0]);
    }

    #[test]
    fn token_vocabulary_shares_across_constraints_and_fills_mask_with_eos() {
        let vocab = TokenVocabulary::new(make_test_vocab()).unwrap();
        assert_eq!(vocab.len(), 10);
        assert!(!vocab.is_empty());
        assert!(TokenVocabulary::new(Vec::new()).is_err());

        let mut c1 = GrammarConstraint::from_vocabulary(&vocab);
        let mut c2 = GrammarConstraint::with_vocabulary_and_scan_cache(&vocab, 16);
        c1.compile_regex("The").unwrap();
        c2.compile_regex("The").unwrap();
        let s1 = c1.init_state().unwrap();
        let s2 = c2.init_state().unwrap();
        assert!(!c1.has_cached_scan(s1));
        let (id, count, is_match) = c1.scan_state(s1).unwrap();
        assert!(c1.has_cached_scan(s1));
        assert_eq!(count, 1);
        assert!(!is_match);
        assert_eq!(c1.scan_valid_tokens(s1).unwrap(), (id, count));

        let mut buf = vec![0u8; vocab.len()];
        c1.fill_blocked_token_mask(s1, &mut buf, &[9]).unwrap();
        let mut expected = c2.blocked_token_mask(s2).unwrap();
        expected[9] = 0;
        assert_eq!(buf, expected);

        let mut wrong_len = vec![0u8; vocab.len() - 1];
        assert!(c1.fill_blocked_token_mask(s1, &mut wrong_len, &[]).is_err());
        assert!(c1.fill_blocked_token_mask(s1, &mut buf, &[10]).is_err());
    }

    #[test]
    fn test_unknown_state_handle_errors() {
        let mut constraint = GrammarConstraint::new(make_test_vocab()).unwrap();
        constraint.compile_regex("The year").unwrap();

        assert!(constraint.get_valid_token_ids(999).is_err());
        assert!(constraint.advance_state(999, 0).is_err());
        assert!(constraint.is_match_state(999).is_err());
        assert!(constraint.is_dead_state(999).is_err());
        assert!(constraint.release_state(999).is_err());
        assert!(constraint.release_states(vec![999]).is_err());
    }
}
