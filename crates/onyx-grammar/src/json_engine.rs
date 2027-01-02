//! JSON schema constraint engine with stack-based architecture
//!
//! this module implements a stack-based state machine for enforcing JSON schema
//! constraints during LLM generation. each level of JSON nesting has its own
//! scope on the stack, enabling proper tracking of nested objects and arrays.

use regex_automata::dfa::Automaton;
use regex_automata::util::primitives::StateID;
use serde_json::Value;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::constraint::{ConstraintEngine, ConstraintError, ScanKey};
use crate::schema::{
    prepare_schema_compiling, IntegerRange, PropertyBlueprint, SchemaBlueprint, SchemaType,
    StringPatterns,
};
use crate::regex_engine::StringPattern;

/// syntax state within an object scope
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectSyntaxState {
    /// expecting '"' to start a key or '}' for empty/end
    ExpectKeyOrEnd,
    /// after a comma, a key is mandatory
    ExpectKey,
    /// inside a key string, accumulating characters
    InKey,
    /// after key closing quote, expecting ':'
    ExpectColon,
    /// after ':', expecting a value
    ExpectValue,
    /// after a value, expecting ',' or '}'
    ExpectCommaOrEnd,
}

/// A decoded JSON character, an unfinished escape/UTF-8 sequence, or a closing quote.
enum StringStep {
    Pending,
    Character(char),
    End,
}

/// The characters a `\u` escape may encode, as ranges of scalars: those a string
/// cannot hold as they are, and all beyond printable ASCII. A surrogate pair
/// encodes the ones above U+FFFF.
///
/// JSON allows escapes for plain characters too, such as `\u0061` for `a`. Where
/// the schema forces a character, that is the only other way to go on, so a model
/// that wanted another one can take it, and then often keeps writing that way.
const ESCAPABLE: [(u32, u32); 5] =
    [(0, 0x1f), (0x22, 0x22), (0x5c, 0x5c), (0x7f, 0xd7ff), (0xe000, 0x10ffff)];

fn is_escapable(character: char) -> bool {
    ESCAPABLE.iter().any(|&(low, high)| (low..=high).contains(&(character as u32)))
}

#[derive(Debug, Clone)]
pub struct StringState {
    pending: Vec<u8>,
    pattern: Option<Arc<StringPattern>>,
    dfa_state: Option<StateID>,
    char_count: usize,
    min_length: Option<usize>,
    max_length: Option<usize>,
}

impl StringState {
    pub fn new_started() -> Self {
        Self {
            pending: Vec::new(),
            pattern: None,
            dfa_state: None,
            char_count: 0,
            min_length: None,
            max_length: None,
        }
    }

    pub fn with_pattern_and_constraints(
        pattern: Option<Arc<StringPattern>>,
        min_length: Option<usize>,
        max_length: Option<usize>,
    ) -> Self {
        let mut state = Self::new_started();
        if let Some(pattern) = pattern {
            state.dfa_state = Some(pattern.initial_state);
            state.pattern = Some(pattern);
        }
        state.min_length = min_length;
        state.max_length = max_length;
        state
    }

    /// Without a maximum length, the count matters only until it reaches the
    /// minimum length; scan-cache keys drop the rest.
    fn canonicalize_count(&mut self) {
        if self.max_length.is_none() {
            self.char_count = self.char_count.min(self.min_length.unwrap_or(0));
        }
    }

    fn same_state(&self, other: &Self) -> bool {
        self.pending == other.pending
            && same_arc(&self.pattern, &other.pattern)
            && self.dfa_state == other.dfa_state
            && self.char_count == other.char_count
            && self.min_length == other.min_length
            && self.max_length == other.max_length
    }

    fn hash_state<H: Hasher>(&self, state: &mut H) {
        self.pending.hash(state);
        self.pattern.as_ref().map(Arc::as_ptr).hash(state);
        self.dfa_state.map(|id| id.as_u32()).hash(state);
        (self.char_count, self.min_length, self.max_length).hash(state);
    }

    fn decode_byte(&mut self, byte: u8) -> Option<StringStep> {
        if self.pending.is_empty() {
            match byte {
                b'"' => return Some(StringStep::End),
                b'\\' | 0xc2..=0xf4 => {
                    self.pending.push(byte);
                    return Some(StringStep::Pending);
                }
                0x20..=0x7f => return Some(StringStep::Character(byte as char)),
                _ => return None,
            }
        }
        self.pending.push(byte);
        let character = if self.pending[0] == b'\\' {
            match self.pending.len() {
                2 => match byte {
                    b'"' | b'\\' | b'/' => byte as char,
                    b'b' => '\u{8}',
                    b'f' => '\u{c}',
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'u' => return Some(StringStep::Pending),
                    _ => return None,
                },
                3..=6 | 9..=12 => {
                    if !byte.is_ascii_hexdigit() {
                        return None;
                    }
                    let length = self.pending.len();
                    if length != 6 && length != 12 {
                        return Some(StringStep::Pending);
                    }
                    let first =
                        u16::from_str_radix(std::str::from_utf8(&self.pending[2..6]).ok()?, 16)
                            .ok()?;
                    if length == 6 {
                        if (0xd800..=0xdbff).contains(&first) {
                            return Some(StringStep::Pending);
                        }
                        char::from_u32(first as u32).filter(|&character| is_escapable(character))?
                    } else {
                        let second = u16::from_str_radix(
                            std::str::from_utf8(&self.pending[8..12]).ok()?,
                            16,
                        )
                        .ok()?;
                        if !(0xdc00..=0xdfff).contains(&second) {
                            return None;
                        }
                        char::from_u32(
                            0x10000 + (((first as u32) - 0xd800) << 10) + (second as u32) - 0xdc00,
                        )?
                    }
                }
                7 if byte == b'\\' => return Some(StringStep::Pending),
                8 if byte == b'u' => return Some(StringStep::Pending),
                _ => return None,
            }
        } else {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => text.chars().next()?,
                Err(error) if error.error_len().is_none() => return Some(StringStep::Pending),
                Err(_) => return None,
            }
        };
        self.pending.clear();
        Some(StringStep::Character(character))
    }

    /// A partial character in a property name must still encode the next
    /// character of an allowed key, not merely be syntactically valid JSON.
    fn can_complete_key(&self, remaining: &str) -> bool {
        if self.pending.is_empty() {
            return true;
        }
        let Some(character) = remaining.chars().next() else {
            return false;
        };
        let mut utf8 = [0; 4];
        if character
            .encode_utf8(&mut utf8)
            .as_bytes()
            .starts_with(&self.pending)
        {
            return true;
        }
        let quoted = serde_json::to_string(&character.to_string()).expect("JSON character");
        if quoted.as_bytes()[1..quoted.len() - 1].starts_with(&self.pending)
            || (character == '/' && b"\\/".starts_with(&self.pending))
        {
            return true;
        }
        if !is_escapable(character) {
            return false;
        }
        let mut utf16 = [0; 2];
        let escaped: String = character
            .encode_utf16(&mut utf16)
            .iter()
            .map(|unit| format!("\\u{unit:04x}"))
            .collect();
        escaped
            .as_bytes()
            .get(..self.pending.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(&self.pending))
    }

    /// Whether the string can still close: an unfinished character must still
    /// encode some scalar, and with a pattern one after which a match of an
    /// allowed length stays reachable.
    fn can_complete(&self) -> bool {
        let pattern = self.pattern.as_ref().zip(self.dfa_state);
        if self.pending.is_empty() {
            return pattern.map_or(true, |(pattern, state)| {
                pattern.can_finish(state, self.char_count)
            });
        }
        let ranges = self.pending_character_ranges();
        match pattern {
            Some((pattern, state)) => ranges.into_iter().any(|(low, high)| {
                pattern.can_finish_after_character(state, low, high, self.char_count)
            }),
            None => !ranges.is_empty(),
        }
    }

    /// Scalar ranges still encodable by this unfinished JSON character; empty
    /// when it can encode none, such as a lone low surrogate or an escape that
    /// only plain characters could finish. The pattern consumes decoded Unicode,
    /// so escape bytes do not spend length.
    fn pending_character_ranges(&self) -> Vec<(u32, u32)> {
        fn hex_range(digits: &[u8]) -> (u32, u32) {
            let prefix = digits.iter().fold(0, |value, &byte| {
                (value << 4) | (byte as char).to_digit(16).expect("validated hex digit")
            });
            let bits = 4 * (4 - digits.len());
            (prefix << bits, (prefix << bits) | ((1 << bits) - 1))
        }

        if self.pending[0] != b'\\' {
            let (width, mask, minimum) = match self.pending[0] {
                0xc2..=0xdf => (2, 0x1f, 0x80),
                0xe0..=0xef => (3, 0x0f, 0x800),
                _ => (4, 0x07, 0x10000),
            };
            let prefix = self.pending[1..]
                .iter()
                .fold((self.pending[0] & mask) as u32, |value, &byte| {
                    (value << 6) | (byte & 0x3f) as u32
                });
            let bits = 6 * (width - self.pending.len());
            let low = prefix << bits;
            return vec![(low.max(minimum), (low | ((1 << bits) - 1)).min(0x10ffff))];
        }
        // A lone backslash can begin any escape, including `\/`, the only one of a
        // plain character.
        if self.pending.len() == 1 {
            return [&ESCAPABLE[..], &[(0x2f, 0x2f)]].concat();
        }
        if self.pending.len() < 6 {
            let (low, high) = hex_range(&self.pending[2..]);
            let mut ranges =
                ESCAPABLE.map(|(first, last)| (low.max(first), high.min(last))).to_vec();
            let (first, last) = (low.max(0xd800), high.min(0xdbff));
            if first <= last {
                ranges.push((
                    0x10000 + ((first - 0xd800) << 10),
                    0x10000 + ((last - 0xd800) << 10) + 0x3ff,
                ));
            }
            ranges.retain(|&(low, high)| low <= high);
            return ranges;
        }
        // A completed high surrogate is pending until its low surrogate ends.
        let (high, _) = hex_range(&self.pending[2..6]);
        let (low_first, low_last) = hex_range(self.pending.get(8..).unwrap_or_default());
        let (first, last) = (low_first.max(0xdc00), low_last.min(0xdfff));
        if first > last {
            return Vec::new();
        }
        let base = 0x10000 + ((high - 0xd800) << 10);
        vec![(base + first - 0xdc00, base + last - 0xdc00)]
    }

    fn advance(&mut self, byte: u8) -> Option<StringStep> {
        if self.pending.is_empty()
            && byte != b'"'
            && self.max_length.is_some_and(|max| self.char_count >= max)
        {
            return None;
        }
        let step = self.decode_byte(byte)?;
        match step {
            StringStep::Character(character) => {
                self.char_count += 1;
                if let (Some(pattern), Some(state)) = (&self.pattern, &mut self.dfa_state) {
                    let dfa = &pattern.dfa;
                    let mut buffer = [0; 4];
                    for &byte in character.encode_utf8(&mut buffer).as_bytes() {
                        *state = dfa.next_state(*state, byte);
                        if dfa.is_dead_state(*state) {
                            return None;
                        }
                    }
                    // A match must stay reachable at a length within
                    // minLength and maxLength, or the string could never close.
                    if !pattern.can_finish(*state, self.char_count) {
                        return None;
                    }
                }
            }
            StringStep::End => {
                if self.min_length.is_some_and(|min| self.char_count < min) {
                    return None;
                }
                if let (Some(pattern), Some(state)) = (&self.pattern, self.dfa_state) {
                    let dfa = &pattern.dfa;
                    if !dfa.is_match_state(dfa.next_eoi_state(state)) {
                        return None;
                    }
                }
            }
            StringStep::Pending => {
                if !self.can_complete() {
                    return None;
                }
            }
        }
        Some(step)
    }
}

/// state for parsing a JSON number value
#[derive(Debug, Clone)]
pub struct NumberState {
    /// buffer of digits seen so far
    buffer: String,
    /// whether we've seen a decimal point
    has_decimal: bool,
    /// whether we've seen an exponent (e/E)
    has_exponent: bool,
    /// whether we're expecting more digits after - or .
    expect_digit: bool,
    /// whether this is an integer (blocks decimal point and exponent)
    is_integer: bool,
    /// for integers: the allowed values
    range: Option<IntegerRange>,
}

impl Default for NumberState {
    fn default() -> Self {
        NumberState {
            buffer: String::new(),
            has_decimal: false,
            has_exponent: false,
            expect_digit: false,
            is_integer: false,
            range: None,
        }
    }
}

/// state for parsing a JSON boolean literal
#[derive(Debug, Clone)]
pub struct BooleanState {
    /// the literal we're matching ("true" or "false")
    target: &'static str,
    /// current position in the target
    position: usize,
}

/// state for parsing a JSON null literal
#[derive(Debug, Clone)]
pub struct NullState {
    /// current position in "null"
    position: usize,
}

/// syntax state within an array scope
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArraySyntaxState {
    /// expecting a value or ']' for empty/end
    ExpectValueOrEnd,
    /// after a comma, a value is mandatory
    ExpectValue,
    /// after a value, expecting ',' or ']'
    ExpectCommaOrEnd,
}

/// state for parsing a json array
#[derive(Debug, Clone)]
pub struct ArrayState {
    /// current syntax state
    pub syntax_state: ArraySyntaxState,
    /// schema for array items
    pub item_blueprint: Option<Arc<PropertyBlueprint>>,
    /// items consumed so far
    pub item_count: usize,
    /// min items required
    pub min_items: Option<usize>,
    /// max items allowed
    pub max_items: Option<usize>,
}

impl ArrayState {
    pub fn new(item_blueprint: Option<Arc<PropertyBlueprint>>) -> Self {
        ArrayState {
            syntax_state: ArraySyntaxState::ExpectValueOrEnd,
            item_blueprint,
            item_count: 0,
            min_items: None,
            max_items: None,
        }
    }

    pub fn with_constraints(
        item_blueprint: Option<Arc<PropertyBlueprint>>,
        min: Option<usize>,
        max: Option<usize>,
    ) -> Self {
        ArrayState {
            syntax_state: ArraySyntaxState::ExpectValueOrEnd,
            item_blueprint,
            item_count: 0,
            min_items: min,
            max_items: max,
        }
    }
}

/// state for parsing an enum value (one of a fixed set of allowed JSON values)
#[derive(Debug, Clone)]
pub struct EnumState {
    /// remaining valid candidates (as serialized JSON bytes)
    pub candidates: Vec<Vec<u8>>,
    /// how many bytes we have matched so far
    pub cursor: usize,
}

/// a scope on the parsing stack
#[derive(Debug, Clone)]
pub enum Scope {
    /// root scope before any value
    Root,
    /// inside a JSON object
    Object {
        /// the blueprint for this object (allowed keys, property types)
        blueprint: Arc<SchemaBlueprint>,
        /// current syntax state
        syntax_state: ObjectSyntaxState,
        /// buffer for the key being matched
        key_buffer: String,
        /// keys that have been used (for detecting duplicates)
        used_keys: Vec<String>,
        /// whether we're in an escape sequence (for key parsing)
        key_state: StringState,
        /// required keys that haven't been provided yet
        missing_required_keys: std::collections::HashSet<String>,
    },
    /// parsing a JSON string value
    String(StringState),
    /// parsing a JSON number value
    Number(NumberState),
    /// parsing a JSON boolean literal (true/false)
    Boolean(BooleanState),
    /// parsing a JSON null literal
    Null(NullState),
    /// inside a JSON array
    Array(ArrayState),
    /// parsing an enum value (one of a fixed set of allowed JSON values)
    Enum(EnumState),
    /// whitespace since the last token, and its length in bytes. The next token
    /// removes this scope, so the length tells no other states apart.
    Whitespace(usize),
}

fn same_arc<T>(left: &Option<Arc<T>>, right: &Option<Arc<T>>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        (None, None) => true,
        _ => false,
    }
}

/// Whether two stacks allow the same continuations. Blueprints and patterns
/// compare by identity. The innermost scopes are the likeliest to differ.
fn same_stack(left: &[Scope], right: &[Scope]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .rev()
            .zip(right.iter().rev())
            .all(|pair| match pair {
                (Scope::Root, Scope::Root) => true,
                (
                    Scope::Object {
                        blueprint: b1,
                        syntax_state: s1,
                        key_buffer: k1,
                        used_keys: u1,
                        key_state: ks1,
                        missing_required_keys: m1,
                    },
                    Scope::Object {
                        blueprint: b2,
                        syntax_state: s2,
                        key_buffer: k2,
                        used_keys: u2,
                        key_state: ks2,
                        missing_required_keys: m2,
                    },
                ) => {
                    Arc::ptr_eq(b1, b2)
                        && s1 == s2
                        && k1 == k2
                        && u1 == u2
                        && ks1.same_state(ks2)
                        && m1 == m2
                }
                (Scope::String(a), Scope::String(b)) => a.same_state(b),
                (Scope::Number(a), Scope::Number(b)) => {
                    a.buffer == b.buffer
                        && a.has_decimal == b.has_decimal
                        && a.has_exponent == b.has_exponent
                        && a.expect_digit == b.expect_digit
                        && a.is_integer == b.is_integer
                        && a.range == b.range
                }
                (Scope::Boolean(a), Scope::Boolean(b)) => {
                    a.target == b.target && a.position == b.position
                }
                (Scope::Null(a), Scope::Null(b)) => a.position == b.position,
                (Scope::Array(a), Scope::Array(b)) => {
                    a.syntax_state == b.syntax_state
                        && same_arc(&a.item_blueprint, &b.item_blueprint)
                        && a.item_count == b.item_count
                        && a.min_items == b.min_items
                        && a.max_items == b.max_items
                }
                (Scope::Enum(a), Scope::Enum(b)) => {
                    a.candidates == b.candidates && a.cursor == b.cursor
                }
                (Scope::Whitespace(a), Scope::Whitespace(b)) => a == b,
                _ => false,
            })
}

/// The parser stacks used as a scan-cache key. Byte validation reads only the
/// stacks, so equal keys have equal scans except for tokens that complete the
/// document, whose final check also reads the output. The key owns its blueprints
/// and patterns, so a cached address cannot be reused by a different one.
#[derive(Clone)]
pub struct JsonScanKey(Vec<Vec<Scope>>);

impl JsonScanKey {
    fn new<'a>(readings: impl Iterator<Item = &'a Vec<Scope>>) -> Self {
        let mut readings: Vec<Vec<Scope>> = readings.cloned().collect();
        for scope in readings.iter_mut().flatten() {
            match scope {
                Scope::String(state) | Scope::Object { key_state: state, .. } => {
                    state.canonicalize_count()
                }
                _ => {}
            }
        }
        Self(readings)
    }
}

impl PartialEq for JsonScanKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().zip(&other.0).all(|(left, right)| same_stack(left, right))
    }
}

impl Eq for JsonScanKey {}

impl Hash for JsonScanKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for stack in &self.0 {
            stack.len().hash(state);
        }
        for scope in self.0.iter().flatten() {
            std::mem::discriminant(scope).hash(state);
            match scope {
                Scope::Root => {}
                Scope::Object {
                    blueprint,
                    syntax_state,
                    key_buffer,
                    used_keys,
                    key_state,
                    missing_required_keys,
                } => {
                    Arc::as_ptr(blueprint).hash(state);
                    (syntax_state, key_buffer, used_keys).hash(state);
                    key_state.hash_state(state);
                    let mut missing: Vec<&String> = missing_required_keys.iter().collect();
                    missing.sort();
                    missing.hash(state);
                }
                Scope::String(string) => string.hash_state(state),
                Scope::Number(number) => (
                    &number.buffer,
                    number.has_decimal,
                    number.has_exponent,
                    number.expect_digit,
                    number.is_integer,
                    number.range,
                )
                    .hash(state),
                Scope::Boolean(boolean) => (boolean.target, boolean.position).hash(state),
                Scope::Null(null) => null.position.hash(state),
                Scope::Array(array) => {
                    array.syntax_state.hash(state);
                    array.item_blueprint.as_ref().map(Arc::as_ptr).hash(state);
                    (array.item_count, array.min_items, array.max_items).hash(state);
                }
                Scope::Enum(values) => (&values.candidates, values.cursor).hash(state),
                Scope::Whitespace(length) => length.hash(state),
            }
        }
    }
}

/// what a token does to the output so far
enum TokenCheck {
    /// allowed, whatever the output
    Allowed,
    /// completes the document, which then does or does not satisfy the schema
    Completes(bool),
    /// not allowed, as no token that starts with this many of its bytes is
    Rejected(usize),
}

/// a JSON schema constraint engine using stack-based scopes
///
/// where several branches of an anyOf or oneOf fit the output so far, the engine
/// follows each on its own stack. An empty stack is a finished document.
pub struct JsonEngine {
    vocab: Arc<Vec<Vec<u8>>>,
    vocab_size: usize,
    root_value_blueprint: Arc<PropertyBlueprint>,
    schema: Arc<Value>,
    output: Vec<u8>,
    readings: Vec<Vec<Scope>>,
    dead: bool,
}

/// A JSON schema resolved, validated and compiled without a vocabulary.
/// Compiling is the expensive step; every engine built from it shares the result.
#[derive(Clone)]
pub struct CompiledJsonSchema {
    root_value_blueprint: Arc<PropertyBlueprint>,
    schema: Arc<Value>,
}

impl CompiledJsonSchema {
    pub fn new(schema_str: &str) -> Result<Self, ConstraintError> {
        let schema: Value = serde_json::from_str(schema_str).map_err(|e| {
            ConstraintError::CompilationError(format!("Invalid JSON schema: {}", e))
        })?;
        // Validation compiles each pattern once; the blueprint reuses it.
        let mut patterns = StringPatterns::default();
        let schema = prepare_schema_compiling(&schema, &mut patterns)?;
        let root_value_blueprint =
            Arc::new(PropertyBlueprint::with_patterns("_root", &schema, &mut patterns));
        Ok(Self {
            root_value_blueprint,
            schema: Arc::new(schema),
        })
    }
}

impl JsonEngine {
    /// create a new JsonEngine with the given vocabulary and schema
    pub fn new(vocabulary: Vec<Vec<u8>>, schema_str: &str) -> Result<Self, ConstraintError> {
        Ok(Self::from_compiled(
            Arc::new(vocabulary),
            &CompiledJsonSchema::new(schema_str)?,
        ))
    }

    /// An engine at the document start; shares the compiled schema and vocabulary.
    pub fn from_compiled(vocab: Arc<Vec<Vec<u8>>>, compiled: &CompiledJsonSchema) -> Self {
        let vocab_size = vocab.len();
        JsonEngine {
            vocab,
            vocab_size,
            root_value_blueprint: Arc::clone(&compiled.root_value_blueprint),
            schema: Arc::clone(&compiled.schema),
            output: Vec::new(),
            readings: vec![vec![Scope::Root]],
            dead: false,
        }
    }

    #[inline]
    fn is_whitespace(byte: u8) -> bool {
        matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
    }

    /// Whether whitespace here only separates JSON tokens. In a string it is
    /// content, and after a number it first has to end that number.
    fn between_tokens(stack: &[Scope]) -> bool {
        match stack.last() {
            Some(Scope::Object { syntax_state, .. }) => *syntax_state != ObjectSyntaxState::InKey,
            Some(Scope::Root | Scope::Array(_) | Scope::Whitespace(_)) => true,
            _ => false,
        }
    }

    /// The most whitespace allowed in a row before or between JSON tokens, in
    /// bytes: a line break, which can be "\r\n", and four columns of indentation
    /// for each object and array around it. Pretty-printing needs no more, at any
    /// depth.
    ///
    /// JSON sets no limit, so a model that the schema keeps from writing what it
    /// wants can repeat whitespace until `max_tokens`. It may do that in one gap
    /// after another, so each allows only what its own depth needs: one limit for
    /// all would have to be 38 bytes to fit the same layout nine levels deep.
    fn whitespace_limit(stack: &[Scope]) -> usize {
        let around = |scope: &&Scope| matches!(scope, Scope::Object { .. } | Scope::Array(_));
        2 + 4 * stack.iter().filter(around).count()
    }

    /// Add a byte of whitespace between tokens. Whether the limit allows it.
    fn push_whitespace(stack: &mut Vec<Scope>) -> bool {
        let limit = Self::whitespace_limit(stack);
        if let Some(Scope::Whitespace(length)) = stack.last_mut() {
            *length += 1;
            return *length <= limit;
        }
        stack.push(Scope::Whitespace(1));
        true
    }

    /// check if a byte ends a number (separator or structural char)
    #[inline]
    fn is_number_terminator(byte: u8) -> bool {
        matches!(byte, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
    }

    #[inline]
    fn number_is_complete(state: &NumberState) -> bool {
        !state.expect_digit
            && serde_json::from_str::<serde_json::Number>(&state.buffer).is_ok()
            && state
                .range
                .map_or(true, |range| range.contains_text(&state.buffer))
    }

    fn complete(stack: &[Scope]) -> bool {
        stack.is_empty()
            || matches!(stack, [Scope::Number(state)] if Self::number_is_complete(state))
            || matches!(stack, [Scope::Enum(state)] if state.candidates.iter().any(|c| c.len() == state.cursor))
    }

    fn valid_completion(&self, bytes: &[u8]) -> bool {
        serde_json::from_slice::<Value>(bytes)
            .is_ok_and(|value| crate::schema::value_matches_schema(&value, &self.schema))
    }

    /// helper to update parent scope state after a value is complete
    fn update_parent_after_value(stack: &mut Vec<Scope>) {
        if let Some(parent) = stack.last_mut() {
            match parent {
                Scope::Object { syntax_state, .. } => {
                    *syntax_state = ObjectSyntaxState::ExpectCommaOrEnd;
                }
                Scope::Array(state) => {
                    state.syntax_state = ArraySyntaxState::ExpectCommaOrEnd;
                }
                _ => {}
            }
        }
    }

    /// Start a value on this stack. Where more than one branch can start with
    /// this byte, each further one continues on a copy of the stack.
    fn open_value(
        stack: &mut Vec<Scope>,
        item_bp: &Option<Arc<PropertyBlueprint>>,
        byte: u8,
        forks: &mut Vec<Vec<Scope>>,
    ) -> bool {
        let mut opened = Vec::new();
        Self::push_value_scope(&mut opened, item_bp, byte);
        let mut opened = opened.into_iter();
        let Some(first) = opened.next() else {
            return false;
        };
        for scope in opened {
            let mut fork = stack.clone();
            fork.push(scope);
            forks.push(fork);
        }
        stack.push(first);
        true
    }

    /// helper function: push a value scope based on schema type, one for each
    /// branch of an anyOf or oneOf that can start with this byte
    fn push_value_scope(
        stack: &mut Vec<Scope>,
        item_bp: &Option<Arc<PropertyBlueprint>>,
        byte: u8,
    ) -> bool {
        // priority: check for enum values first
        if let Some(bp) = item_bp {
            if !bp.any_of.is_empty() {
                for branch in &bp.any_of {
                    Self::push_value_scope(stack, &Some(Arc::clone(branch)), byte);
                }
                return !stack.is_empty();
            }
            if let Some(ref enum_vals) = bp.enum_values {
                // filter candidates that start with this byte
                let matching: Vec<Vec<u8>> = enum_vals
                    .iter()
                    .filter(|v| !v.is_empty() && v[0] == byte)
                    .cloned()
                    .collect();

                if !matching.is_empty() {
                    stack.push(Scope::Enum(EnumState {
                        candidates: matching,
                        cursor: 1, // matched the first byte
                    }));
                    return true;
                }
                return false; // byte doesn't match any enum candidate
            }
        }

        // get the allowed types
        let schema_types = item_bp
            .as_ref()
            .map(|bp| bp.schema_types.clone())
            .unwrap_or_else(|| vec![SchemaType::Any]);

        // helper function: push a scope for a specific type
        fn push_scope_for_type(
            stack: &mut Vec<Scope>,
            schema_type: &SchemaType,
            byte: u8,
            item_bp: &Option<Arc<PropertyBlueprint>>,
        ) -> bool {
            match schema_type {
                SchemaType::String => {
                    if byte == b'"' {
                        // pass constraints from item blueprint
                        let string_state = if let Some(bp) = item_bp {
                            StringState::with_pattern_and_constraints(
                                bp.pattern.clone(),
                                bp.min_length,
                                bp.max_length,
                            )
                        } else {
                            StringState::new_started()
                        };
                        if !string_state.can_complete() {
                            return false;
                        }
                        stack.push(Scope::String(string_state));
                        return true;
                    }
                }
                SchemaType::Number | SchemaType::Integer => {
                    if byte.is_ascii_digit() || byte == b'-' {
                        let mut ns = NumberState::default();
                        ns.buffer.push(byte as char);
                        ns.expect_digit = byte == b'-';
                        ns.is_integer = *schema_type == SchemaType::Integer;
                        if ns.is_integer {
                            ns.range = item_bp.as_ref().and_then(|bp| bp.integer_range);
                            if ns.range.is_some_and(|range| !range.allows_prefix(&ns.buffer)) {
                                return false;
                            }
                        }
                        stack.push(Scope::Number(ns));
                        return true;
                    }
                }
                SchemaType::Boolean => {
                    if byte == b't' {
                        stack.push(Scope::Boolean(BooleanState {
                            target: "true",
                            position: 1,
                        }));
                        return true;
                    }
                    if byte == b'f' {
                        stack.push(Scope::Boolean(BooleanState {
                            target: "false",
                            position: 1,
                        }));
                        return true;
                    }
                }
                SchemaType::Null => {
                    if byte == b'n' {
                        stack.push(Scope::Null(NullState { position: 1 }));
                        return true;
                    }
                }
                SchemaType::Object => {
                    if byte == b'{' {
                        let (nested_blueprint, missing_req) = if let Some(bp) = item_bp {
                            if let Some(obp) = &bp.object_blueprint {
                                (Arc::clone(obp), obp.required.clone())
                            } else {
                                let empty = Arc::new(SchemaBlueprint {
                                    properties: std::collections::HashMap::new(),
                                    required: std::collections::HashSet::new(),
                                    allowed_keys: Vec::new(),
                                });
                                (empty, std::collections::HashSet::new())
                            }
                        } else {
                            let empty = Arc::new(SchemaBlueprint {
                                properties: std::collections::HashMap::new(),
                                required: std::collections::HashSet::new(),
                                allowed_keys: Vec::new(),
                            });
                            (empty, std::collections::HashSet::new())
                        };
                        stack.push(Scope::Object {
                            blueprint: nested_blueprint,
                            syntax_state: ObjectSyntaxState::ExpectKeyOrEnd,
                            key_buffer: String::new(),
                            used_keys: Vec::new(),
                            key_state: StringState::new_started(),
                            missing_required_keys: missing_req,
                        });
                        return true;
                    }
                }
                SchemaType::Array => {
                    if byte == b'[' {
                        let nested_items = item_bp.as_ref().and_then(|bp| bp.items.clone());
                        let min_items = item_bp.as_ref().and_then(|bp| bp.min_items);
                        let max_items = item_bp.as_ref().and_then(|bp| bp.max_items);
                        let arr_state =
                            ArrayState::with_constraints(nested_items, min_items, max_items);
                        stack.push(Scope::Array(arr_state));
                        return true;
                    }
                }
                SchemaType::Any => {
                    // for any, try all types
                    if byte == b'"' {
                        stack.push(Scope::String(StringState::new_started()));
                        return true;
                    }
                    if byte.is_ascii_digit() || byte == b'-' {
                        let mut ns = NumberState::default();
                        ns.buffer.push(byte as char);
                        ns.expect_digit = byte == b'-';
                        stack.push(Scope::Number(ns));
                        return true;
                    }
                    if byte == b't' {
                        stack.push(Scope::Boolean(BooleanState {
                            target: "true",
                            position: 1,
                        }));
                        return true;
                    }
                    if byte == b'f' {
                        stack.push(Scope::Boolean(BooleanState {
                            target: "false",
                            position: 1,
                        }));
                        return true;
                    }
                    if byte == b'n' {
                        stack.push(Scope::Null(NullState { position: 1 }));
                        return true;
                    }
                    if byte == b'{' {
                        let empty = Arc::new(SchemaBlueprint {
                            properties: std::collections::HashMap::new(),
                            required: std::collections::HashSet::new(),
                            allowed_keys: Vec::new(),
                        });
                        stack.push(Scope::Object {
                            blueprint: empty,
                            syntax_state: ObjectSyntaxState::ExpectKeyOrEnd,
                            key_buffer: String::new(),
                            used_keys: Vec::new(),
                            key_state: StringState::new_started(),
                            missing_required_keys: std::collections::HashSet::new(),
                        });
                        return true;
                    }
                    if byte == b'[' {
                        let arr_state = ArrayState::new(None);
                        stack.push(Scope::Array(arr_state));
                        return true;
                    }
                }
            }
            false
        }

        // find which types match this byte
        for schema_type in &schema_types {
            if schema_type.can_start(byte) {
                // a digit opens one number, which keeps the fraction and
                // exponent "number" allows even when "integer" is listed first
                let schema_type = if *schema_type == SchemaType::Integer
                    && schema_types.contains(&SchemaType::Number)
                {
                    &SchemaType::Number
                } else {
                    schema_type
                };
                return push_scope_for_type(stack, schema_type, byte, item_bp);
            }
        }

        false
    }

    /// check if a token is valid from the current state
    fn validate_token(&self, token_bytes: &[u8]) -> bool {
        matches!(
            self.check_token(token_bytes),
            TokenCheck::Allowed | TokenCheck::Completes(true)
        )
    }

    /// A token that completes the document gets the final whole-document check,
    /// and so also depends on the output.
    fn check_token(&self, token_bytes: &[u8]) -> TokenCheck {
        if token_bytes.is_empty() || self.dead {
            return TokenCheck::Rejected(0);
        }

        // Most tokens that any reading allows are allowed by the first, so each
        // is followed alone rather than all together.
        let mut completes = false;
        let mut rejected = 0;
        for reading in self.open_readings() {
            match self.follow(reading, token_bytes) {
                Ok(false) => return TokenCheck::Allowed,
                Ok(true) => completes = true,
                Err(length) => rejected = rejected.max(length),
            }
        }
        if !completes {
            return TokenCheck::Rejected(rejected);
        }
        let mut output = self.output.clone();
        output.extend_from_slice(token_bytes);
        TokenCheck::Completes(self.valid_completion(&output))
    }

    /// Whether these bytes leave this reading, and any it forks into, complete.
    /// If they are not allowed, how many of them are enough to tell. A list is
    /// made only once the reading forks.
    fn follow(&self, reading: &[Scope], bytes: &[u8]) -> Result<bool, usize> {
        let mut stack = reading.to_vec();
        let mut forks = Vec::new();
        let mut bytes = bytes.iter().enumerate();
        while let Some((index, &byte)) = bytes.next() {
            if !Self::validate_byte_static(&self.root_value_blueprint, &mut stack, byte, &mut forks)
            {
                return Err(index + 1);
            }
            if !forks.is_empty() {
                forks.insert(0, stack);
                Self::merge(&mut forks);
                for (index, &byte) in bytes {
                    if !self.advance_readings(&mut forks, byte) {
                        return Err(index + 1);
                    }
                }
                return Ok(forks.iter().all(|stack| Self::complete(stack)));
            }
        }
        Ok(Self::complete(&stack))
    }

    /// Drop readings that equal an earlier one.
    fn merge(readings: &mut Vec<Vec<Scope>>) {
        for index in (1..readings.len()).rev() {
            let (earlier, rest) = readings.split_at(index);
            if earlier.iter().any(|stack| same_stack(stack, &rest[0])) {
                readings.remove(index);
            }
        }
    }

    /// The readings that a further token could extend.
    fn open_readings(&self) -> impl Iterator<Item = &Vec<Scope>> {
        self.readings.iter().filter(|stack| !stack.is_empty())
    }

    /// Advance every reading, dropping those the byte rules out and those that
    /// another now equals. Whether any is left.
    fn advance_readings(&self, readings: &mut Vec<Vec<Scope>>, byte: u8) -> bool {
        let mut forks = Vec::new();
        readings.retain_mut(|stack| {
            Self::validate_byte_static(&self.root_value_blueprint, stack, byte, &mut forks)
        });
        readings.append(&mut forks);
        Self::merge(readings);
        !readings.is_empty()
    }

    /// Advance one stack, adding to `forks` any further readings of this byte.
    fn validate_byte_static(
        root_value_blueprint: &Arc<PropertyBlueprint>,
        stack: &mut Vec<Scope>,
        byte: u8,
        forks: &mut Vec<Vec<Scope>>,
    ) -> bool {
        if stack.is_empty() {
            // No token can follow this one, so its whitespace needs no limit.
            return Self::is_whitespace(byte);
        }
        loop {
            if Self::is_whitespace(byte) && Self::between_tokens(stack) {
                return Self::push_whitespace(stack);
            }
            let scope = match stack.last_mut() {
                Some(s) => s,
                None => return false,
            };

            match scope {
                Scope::Whitespace(_) => {
                    stack.pop();
                    // Re-process this byte with the scope it belongs to
                    continue;
                }

                Scope::Root => {
                    stack.clear();
                    let root = Some(Arc::clone(root_value_blueprint));
                    return Self::open_value(stack, &root, byte, forks);
                }

                Scope::Object {
                    blueprint,
                    syntax_state,
                    key_buffer,
                    used_keys,
                    key_state,
                    missing_required_keys,
                } => {
                    match syntax_state {
                        ObjectSyntaxState::ExpectKeyOrEnd | ObjectSyntaxState::ExpectKey => {
                            if byte == b'"' {
                                // only open a new key if at least one unused key exists
                                let has_unused_key = blueprint
                                    .allowed_keys
                                    .iter()
                                    .any(|k| !used_keys.contains(k));
                                if has_unused_key {
                                    *syntax_state = ObjectSyntaxState::InKey;
                                    key_buffer.clear();
                                    *key_state = StringState::new_started();
                                    return true;
                                }
                                return false;
                            }
                            if byte == b'}' && *syntax_state == ObjectSyntaxState::ExpectKeyOrEnd {
                                // only allow closing if all required keys have been provided
                                if !missing_required_keys.is_empty() {
                                    return false;
                                }
                                stack.pop();
                                Self::update_parent_after_value(stack);
                                return true;
                            }
                            return false;
                        }

                        ObjectSyntaxState::InKey => {
                            match key_state.advance(byte) {
                                Some(StringStep::End) => {
                                    if !blueprint.is_key_allowed(key_buffer)
                                        || used_keys.contains(key_buffer)
                                    {
                                        return false;
                                    }
                                    *syntax_state = ObjectSyntaxState::ExpectColon;
                                    return true;
                                }
                                Some(StringStep::Character(character)) => {
                                    key_buffer.push(character)
                                }
                                Some(StringStep::Pending) => {}
                                None => return false,
                            }
                            return blueprint.allowed_keys.iter().any(|key| {
                                !used_keys.contains(key)
                                    && key.strip_prefix(key_buffer.as_str()).is_some_and(
                                        |remaining| key_state.can_complete_key(remaining),
                                    )
                            });
                        }

                        ObjectSyntaxState::ExpectColon => {
                            if byte == b':' {
                                used_keys.push(key_buffer.clone());
                                // remove this key from missing required keys
                                missing_required_keys.remove(key_buffer.as_str());
                                *syntax_state = ObjectSyntaxState::ExpectValue;
                                return true;
                            }
                            return false;
                        }

                        ObjectSyntaxState::ExpectValue => {
                            let property =
                                blueprint.get_property(key_buffer).cloned().map(Arc::new);
                            *syntax_state = ObjectSyntaxState::ExpectCommaOrEnd;
                            return Self::open_value(stack, &property, byte, forks);
                        }

                        ObjectSyntaxState::ExpectCommaOrEnd => {
                            if byte == b',' {
                                // only accept comma if there are unused keys to follow
                                let has_unused_key = blueprint
                                    .allowed_keys
                                    .iter()
                                    .any(|k| !used_keys.contains(k));
                                if has_unused_key {
                                    *syntax_state = ObjectSyntaxState::ExpectKey;
                                    return true;
                                }
                                return false;
                            }
                            if byte == b'}' {
                                // only allow closing if all required keys have been provided
                                if !missing_required_keys.is_empty() {
                                    return false;
                                }
                                stack.pop();
                                Self::update_parent_after_value(stack);
                                return true;
                            }
                            return false;
                        }
                    }
                }

                Scope::String(state) => match state.advance(byte) {
                    Some(StringStep::End) => {
                        stack.pop();
                        Self::update_parent_after_value(stack);
                        return true;
                    }
                    Some(_) => return true,
                    None => return false,
                },

                Scope::Number(state) => {
                    // Check for terminators first
                    if Self::is_number_terminator(byte) {
                        // Number is complete if we have at least one digit
                        if Self::number_is_complete(state) {
                            stack.pop();
                            // Re-process this byte with parent scope
                            continue;
                        }
                        return false;
                    }

                    // Handle number characters
                    if byte.is_ascii_digit() {
                        if !state.has_decimal
                            && !state.has_exponent
                            && matches!(state.buffer.as_str(), "0" | "-0")
                        {
                            return false;
                        }
                        state.buffer.push(byte as char);
                        state.expect_digit = false;
                        return state
                            .range
                            .map_or(true, |range| range.allows_prefix(&state.buffer));
                    }
                    if byte == b'.'
                        && !state.expect_digit
                        && !state.has_decimal
                        && !state.has_exponent
                        && !state.is_integer
                    {
                        state.buffer.push('.');
                        state.has_decimal = true;
                        state.expect_digit = true;
                        return true;
                    }
                    if (byte == b'e' || byte == b'E')
                        && !state.expect_digit
                        && !state.has_exponent
                        && !state.is_integer
                    {
                        state.buffer.push(byte as char);
                        state.has_exponent = true;
                        state.expect_digit = true;
                        return true;
                    }
                    if (byte == b'+' || byte == b'-')
                        && state.buffer.ends_with(|c| c == 'e' || c == 'E')
                    {
                        state.buffer.push(byte as char);
                        state.expect_digit = true;
                        return true;
                    }
                    return false;
                }

                Scope::Boolean(state) => {
                    let expected_byte = state.target.as_bytes().get(state.position);
                    if expected_byte == Some(&byte) {
                        state.position += 1;
                        if state.position == state.target.len() {
                            // Boolean complete
                            stack.pop();
                        }
                        return true;
                    }
                    return false;
                }

                Scope::Null(state) => {
                    const NULL_LITERAL: &[u8] = b"null";
                    let expected_byte = NULL_LITERAL.get(state.position);
                    if expected_byte == Some(&byte) {
                        state.position += 1;
                        if state.position == 4 {
                            // Null complete
                            stack.pop();
                        }
                        return true;
                    }
                    return false;
                }

                Scope::Array(state) => {
                    match state.syntax_state {
                        ArraySyntaxState::ExpectValueOrEnd | ArraySyntaxState::ExpectValue => {
                            if byte == b']' {
                                if state.syntax_state == ArraySyntaxState::ExpectValue {
                                    return false;
                                }
                                // check minitems before allowing close
                                if let Some(min) = state.min_items {
                                    if state.item_count < min {
                                        return false;
                                    }
                                }
                                stack.pop();
                                Self::update_parent_after_value(stack);
                                return true;
                            }
                            // check maxitems before allowing new item
                            if let Some(max) = state.max_items {
                                if state.item_count >= max {
                                    return false;
                                }
                            }
                            // push scope for item
                            state.syntax_state = ArraySyntaxState::ExpectCommaOrEnd;
                            state.item_count += 1;
                            let item_bp = state.item_blueprint.clone();
                            return Self::open_value(stack, &item_bp, byte, forks);
                        }

                        ArraySyntaxState::ExpectCommaOrEnd => {
                            if byte == b',' {
                                // check maxitems before allowing more
                                if let Some(max) = state.max_items {
                                    if state.item_count >= max {
                                        return false;
                                    }
                                }
                                state.syntax_state = ArraySyntaxState::ExpectValue;
                                return true;
                            }
                            if byte == b']' {
                                // check minitems
                                if let Some(min) = state.min_items {
                                    if state.item_count < min {
                                        return false;
                                    }
                                }
                                stack.pop();
                                Self::update_parent_after_value(stack);
                                return true;
                            }
                            return false;
                        }
                    }
                }

                Scope::Enum(state) => {
                    // check if any candidate expects this byte at current cursor
                    let cursor = state.cursor;

                    // check if we have a complete match at current cursor
                    // if so, pop on delimiters
                    let has_complete = state.candidates.iter().any(|c| c.len() == cursor);

                    if has_complete && Self::is_number_terminator(byte) {
                        stack.pop();
                        if stack.is_empty() {
                            return Self::is_whitespace(byte);
                        }
                        Self::update_parent_after_value(stack);
                        continue;
                    }

                    // check if byte matches any remaining candidate at current cursor
                    let new_candidates: Vec<Vec<u8>> = state
                        .candidates
                        .iter()
                        .filter(|c| c.len() > cursor && c[cursor] == byte)
                        .cloned()
                        .collect();

                    if new_candidates.is_empty() {
                        return false;
                    }

                    // advance cursor and update candidates
                    state.cursor += 1;
                    state.candidates = new_candidates;

                    // Close once no longer candidate remains. A complete prefix
                    // such as 12 in [12, 123] closes at the following delimiter.
                    let new_cursor = state.cursor;
                    if state.candidates.iter().all(|c| c.len() == new_cursor) {
                        stack.pop();
                    }

                    return true;
                }
            }
        }
    }
}

impl ConstraintEngine for JsonEngine {
    fn get_valid_tokens(&self) -> Vec<usize> {
        self.scan().0
    }

    fn scan_key(&self) -> Option<ScanKey> {
        Some(if self.dead || self.open_readings().next().is_none() {
            ScanKey::Empty
        } else {
            ScanKey::Json(JsonScanKey::new(self.open_readings()))
        })
    }

    fn is_valid_token(&self, token_id: usize) -> bool {
        self.vocab.get(token_id).is_some_and(|bytes| self.validate_token(bytes))
    }

    fn scan(&self) -> (Vec<usize>, Vec<usize>) {
        if self.dead {
            return (Vec::new(), Vec::new());
        }

        let mut valid_tokens = Vec::new();
        let mut output_dependent = Vec::new();
        let mut first_bytes = [None; 256];
        // Pairs of first bytes that some rejected token has ruled out.
        let mut rejected_pairs = vec![false; 1 << 16];
        for (token_id, bytes) in self.vocab.iter().enumerate() {
            let Some(&first) = bytes.first() else {
                continue;
            };
            // Reject impossible initial bytes once, rather than cloning the parser
            // for every token with that prefix. Surviving tokens still receive the
            // full parser and completed-document validation.
            let allowed = *first_bytes[first as usize].get_or_insert_with(|| {
                let mut readings = self.open_readings().cloned().collect();
                self.advance_readings(&mut readings, first)
            });
            if !allowed {
                continue;
            }
            let pair = bytes
                .get(1)
                .map(|&second| usize::from(first) << 8 | usize::from(second));
            if pair.is_some_and(|pair| rejected_pairs[pair]) {
                continue;
            }
            match self.check_token(bytes) {
                TokenCheck::Allowed => valid_tokens.push(token_id),
                TokenCheck::Completes(valid) => {
                    if valid {
                        valid_tokens.push(token_id);
                    }
                    output_dependent.push(token_id);
                }
                TokenCheck::Rejected(length) => {
                    if let Some(pair) = pair.filter(|_| length <= 2) {
                        rejected_pairs[pair] = true;
                    }
                }
            }
        }

        (valid_tokens, output_dependent)
    }

    fn advance(&mut self, token_id: usize) -> Result<(), ConstraintError> {
        let bytes = self
            .vocab
            .get(token_id)
            .ok_or_else(|| ConstraintError::InvalidTokenId {
                token_id,
                vocab_size: self.vocab_size,
            })?
            .clone();

        if !self.validate_token(&bytes) {
            self.dead = true;
            return Err(ConstraintError::InvalidState(
                "Token violates the JSON schema".into(),
            ));
        }

        let mut readings: Vec<Vec<Scope>> = self.open_readings().cloned().collect();
        for &byte in &bytes {
            self.advance_readings(&mut readings, byte);
        }
        self.readings = readings;
        self.output.extend_from_slice(&bytes);

        Ok(())
    }

    fn is_finished(&self) -> bool {
        !self.dead
            && self.readings.iter().any(|stack| Self::complete(stack))
            && self.valid_completion(&self.output)
    }

    fn is_dead(&self) -> bool {
        self.dead
    }

    fn clone_box(&self) -> Box<dyn ConstraintEngine> {
        Box::new(JsonEngine {
            vocab: Arc::clone(&self.vocab),
            vocab_size: self.vocab_size,
            root_value_blueprint: Arc::clone(&self.root_value_blueprint),
            schema: Arc::clone(&self.schema),
            output: self.output.clone(),
            readings: self.readings.clone(),
            dead: self.dead,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_filter_matches_full_token_validation() {
        let mut vocabulary: Vec<Vec<u8>> = (0..=255).map(|byte| vec![byte]).collect();
        vocabulary.extend([
            vec![],
            b"true".to_vec(),
            b"null".to_vec(),
            b"1e+2".to_vec(),
            b"01".to_vec(),
            b"\"\\u00e9\"".to_vec(),
            "\"é🚀\"".as_bytes().to_vec(),
            b"[1,]".to_vec(),
            b"{} \n".to_vec(),
            b"\"a\":1}".to_vec(),
            // A token ruled out by its third byte must not rule out the next one.
            b"1,x".to_vec(),
            b"1,1".to_vec(),
            b"[1x".to_vec(),
            b"[1]".to_vec(),
            // Whitespace that fits, or not, depending on what came before it.
            b"\n ".to_vec(),
            b"\n    10".to_vec(),
            b"\n      ".to_vec(),
        ]);
        for (schema, document) in [
            (r#"{"type":"array","items":{"type":"integer"}}"#, "[1,10]"),
            (r#"{"type":"array","items":{"type":"integer"}}"#, "[\n    1\n     ,10]"),
            (
                r#"{"anyOf":[{"type":"array","items":{"type":"integer"}},{"type":"array","items":{"type":"string"}}]}"#,
                "[1,10]",
            ),
            (r#"{"type":"string","maxLength":2}"#, "\"é🚀\""),
            (r#"{"type":"string","pattern":"^é$"}"#, "\"\\u00e9\""),
            (r#"{"enum":[1,10]}"#, "10"),
            (r#"{"type":"number"}"#, "1e+2"),
            (
                r#"{"type":"object","properties":{"a":{"type":"array","items":{"enum":[1,10]},"minItems":2}},"required":["a"]}"#,
                "{\"a\":[1,10]}",
            ),
            (
                r##"{"type":"object","properties":{"a":{"anyOf":[{"$ref":"#/$defs/list"},{"type":"integer"},{"type":"number"},{"const":"é"},{"const":null}]}},"$defs":{"list":{"type":"array","items":{"const":10}}}}"##,
                "{\"a\":1.5}",
            ),
            (
                r#"{"type":"object","properties":{"a":{"anyOf":[{"type":"array","items":{"const":1}},{"type":"array","items":{"type":"integer"},"minItems":2},{"const":[10]}]}},"required":["a"]}"#,
                "{\"a\":[1,10]}",
            ),
            (
                r#"{"anyOf":[{"enum":[1,10]},{"type":"integer","minimum":5},{"type":"number"}]}"#,
                "10",
            ),
        ] {
            let mut engine = JsonEngine::new(vocabulary.clone(), schema).unwrap();
            for byte in document.bytes().map(Some).chain(std::iter::once(None)) {
                let reference: Vec<usize> = engine
                    .vocab
                    .iter()
                    .enumerate()
                    .filter_map(|(id, token)| engine.validate_token(token).then_some(id))
                    .collect();
                assert_eq!(
                    engine.get_valid_tokens(),
                    reference,
                    "{schema}: {:?}",
                    engine.output
                );
                if let Some(byte) = byte {
                    engine.advance(byte as usize).unwrap();
                }
            }
            assert!(engine.is_finished());
        }
    }

    fn make_typed_vocab() -> Vec<Vec<u8>> {
        vec![
            b"{".to_vec(),            // 0
            b"}".to_vec(),            // 1
            b"\"".to_vec(),           // 2
            b":".to_vec(),            // 3
            b",".to_vec(),            // 4
            b" ".to_vec(),            // 5
            b"\"name\"".to_vec(),     // 6 - valid key (string type)
            b"\"age\"".to_vec(),      // 7 - valid key (number type)
            b"\"is_admin\"".to_vec(), // 8 - valid key (boolean type)
            b"\"John\"".to_vec(),     // 9 - string value
            b"25".to_vec(),           // 10 - number value
            b"true".to_vec(),         // 11 - boolean value
            b"false".to_vec(),        // 12 - boolean value
            b"null".to_vec(),         // 13 - null value
            b"t".to_vec(),            // 14 - prefix of true
            b"f".to_vec(),            // 15 - prefix of false
            b"n".to_vec(),            // 16 - prefix of null/name
            b"1".to_vec(),            // 17 - single digit
            b"0".to_vec(),            // 18 - zero
            b"-".to_vec(),            // 19 - minus
            b".".to_vec(),            // 20 - decimal point
            b"123".to_vec(),          // 21 - multi-digit number
        ]
    }

    fn typed_schema() -> &'static str {
        r#"{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "number"}, "is_admin": {"type": "boolean"}}}"#
    }

    #[test]
    fn test_string_type_requires_quotes() {
        let vocab = make_typed_vocab();
        let mut engine = JsonEngine::new(vocab, typed_schema()).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(6).unwrap(); // '"name"'
        engine.advance(3).unwrap(); // ':'

        let valid = engine.get_valid_tokens();

        // for string type, must have quotes
        assert!(valid.contains(&2)); // '"' is valid
        assert!(!valid.contains(&10)); // '25' (unquoted number) is NOT valid
        assert!(!valid.contains(&11)); // 'true' is NOT valid
    }

    #[test]
    fn test_number_type_rejects_quotes() {
        let vocab = make_typed_vocab();
        let mut engine = JsonEngine::new(vocab, typed_schema()).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(7).unwrap(); // '"age"'
        engine.advance(3).unwrap(); // ':'

        let valid = engine.get_valid_tokens();

        // for number type, must NOT have quotes
        assert!(!valid.contains(&2)); // '"' is NOT valid
        assert!(valid.contains(&17)); // '1' is valid
        assert!(valid.contains(&18)); // '0' is valid
        assert!(valid.contains(&19)); // '-' is valid
        assert!(valid.contains(&21)); // '123' is valid
    }

    #[test]
    fn test_boolean_type_only_true_false() {
        let vocab = make_typed_vocab();
        let mut engine = JsonEngine::new(vocab, typed_schema()).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(8).unwrap(); // '"is_admin"'
        engine.advance(3).unwrap(); // ':'

        let valid = engine.get_valid_tokens();

        // for boolean type, only true/false
        assert!(valid.contains(&11)); // 'true' is valid
        assert!(valid.contains(&12)); // 'false' is valid
        assert!(valid.contains(&14)); // 't' (prefix of true) is valid
        assert!(valid.contains(&15)); // 'f' (prefix of false) is valid
        assert!(!valid.contains(&2)); // '"' is NOT valid
        assert!(!valid.contains(&17)); // '1' is NOT valid
    }

    #[test]
    fn test_complete_typed_object() {
        let vocab = make_typed_vocab();
        let mut engine = JsonEngine::new(vocab, typed_schema()).unwrap();

        // {"name":"John","age":25,"is_admin":true}
        engine.advance(0).unwrap(); // '{'
        engine.advance(6).unwrap(); // '"name"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(9).unwrap(); // '"John"'
        engine.advance(4).unwrap(); // ','
        engine.advance(7).unwrap(); // '"age"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(10).unwrap(); // '25'
        engine.advance(4).unwrap(); // ','
        engine.advance(8).unwrap(); // '"is_admin"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(11).unwrap(); // 'true'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_number_with_decimal() {
        let vocab = vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"\"age\"".to_vec(),
            b":".to_vec(),
            b"25".to_vec(),
            b".".to_vec(),
            b"5".to_vec(),
        ];
        let schema = r#"{"type": "object", "properties": {"age": {"type": "number"}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"age"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '25'
        engine.advance(5).unwrap(); // '.'
        engine.advance(6).unwrap(); // '5'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_reject_wrong_type() {
        let vocab = make_typed_vocab();
        let mut engine = JsonEngine::new(vocab, typed_schema()).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(7).unwrap(); // '"age"'
        engine.advance(3).unwrap(); // ':'

        // try to use a string for a number field - should fail
        let result = engine.advance(2); // trying to start a string for number field
        assert!(result.is_err());
    }

    #[test]
    fn test_array_of_strings() {
        let vocab = vec![
            b"{".to_vec(),        // 0
            b"}".to_vec(),        // 1
            b"[".to_vec(),        // 2
            b"]".to_vec(),        // 3
            b"\"tags\"".to_vec(), // 4
            b":".to_vec(),        // 5
            b",".to_vec(),        // 6
            b"\"tag1\"".to_vec(), // 7
            b"\"tag2\"".to_vec(), // 8
        ];
        let schema = r#"{"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"tags":["tag1","tag2"]}
        engine.advance(0).unwrap(); // '{'
        engine.advance(4).unwrap(); // '"tags"'
        engine.advance(5).unwrap(); // ':'
        engine.advance(2).unwrap(); // '['
        engine.advance(7).unwrap(); // '"tag1"'
        engine.advance(6).unwrap(); // ','
        engine.advance(8).unwrap(); // '"tag2"'
        engine.advance(3).unwrap(); // ']'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_empty_array() {
        let vocab = vec![
            b"{".to_vec(),        // 0
            b"}".to_vec(),        // 1
            b"[".to_vec(),        // 2
            b"]".to_vec(),        // 3
            b"\"tags\"".to_vec(), // 4
            b":".to_vec(),        // 5
        ];
        let schema = r#"{"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"tags":[]}
        engine.advance(0).unwrap(); // '{'
        engine.advance(4).unwrap(); // '"tags"'
        engine.advance(5).unwrap(); // ':'
        engine.advance(2).unwrap(); // '['
        engine.advance(3).unwrap(); // ']'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_array_rejects_wrong_item_type() {
        let vocab = vec![
            b"{".to_vec(),        // 0
            b"}".to_vec(),        // 1
            b"[".to_vec(),        // 2
            b"]".to_vec(),        // 3
            b"\"tags\"".to_vec(), // 4
            b":".to_vec(),        // 5
            b"123".to_vec(),      // 6 - number, should fail
        ];
        let schema = r#"{"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(4).unwrap(); // '"tags"'
        engine.advance(5).unwrap(); // ':'
        engine.advance(2).unwrap(); // '['

        // try to add a number to a string array - should fail
        let result = engine.advance(6);
        assert!(result.is_err());
    }

    #[test]
    fn test_required_field_rejects_empty_object() {
        let vocab = vec![
            b"{".to_vec(),     // 0
            b"}".to_vec(),     // 1
            b"\"a\"".to_vec(), // 2
            b"\"b\"".to_vec(), // 3
            b":".to_vec(),     // 4
            b"1".to_vec(),     // 5
            b",".to_vec(),     // 6
        ];
        let schema = r#"{"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a"]}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '{'

        // try to close empty object - should fail because "a" is required
        let result = engine.advance(1); // '}'
        assert!(result.is_err());
    }

    #[test]
    fn test_required_field_rejects_missing_key() {
        let vocab = vec![
            b"{".to_vec(),     // 0
            b"}".to_vec(),     // 1
            b"\"a\"".to_vec(), // 2
            b"\"b\"".to_vec(), // 3
            b":".to_vec(),     // 4
            b"1".to_vec(),     // 5
            b",".to_vec(),     // 6
        ];
        let schema = r#"{"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a"]}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"b":1} - should fail because "a" is required
        engine.advance(0).unwrap(); // '{'
        engine.advance(3).unwrap(); // '"b"'
        engine.advance(4).unwrap(); // ':'
        engine.advance(5).unwrap(); // '1'

        // try to close - should fail because "a" is required
        let result = engine.advance(1); // '}'
        assert!(result.is_err());
    }

    #[test]
    fn test_required_field_accepts_complete_object() {
        let vocab = vec![
            b"{".to_vec(),     // 0
            b"}".to_vec(),     // 1
            b"\"a\"".to_vec(), // 2
            b"\"b\"".to_vec(), // 3
            b":".to_vec(),     // 4
            b"1".to_vec(),     // 5
            b",".to_vec(),     // 6
        ];
        let schema = r#"{"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a"]}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"b":1,"a":1} - should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(3).unwrap(); // '"b"'
        engine.advance(4).unwrap(); // ':'
        engine.advance(5).unwrap(); // '1'
        engine.advance(6).unwrap(); // ','
        engine.advance(2).unwrap(); // '"a"'
        engine.advance(4).unwrap(); // ':'
        engine.advance(5).unwrap(); // '1'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_required_field_accepts_only_required() {
        let vocab = vec![
            b"{".to_vec(),     // 0
            b"}".to_vec(),     // 1
            b"\"a\"".to_vec(), // 2
            b":".to_vec(),     // 3
            b"1".to_vec(),     // 4
        ];
        let schema = r#"{"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a"]}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"a":1} - should succeed (only required key)
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"a"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '1'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_enum_accepts_valid_value() {
        // enum values are serialized as JSON, so "red" becomes b'"red"'
        let vocab = vec![
            b"{".to_vec(),         // 0
            b"}".to_vec(),         // 1
            b"\"color\"".to_vec(), // 2
            b":".to_vec(),         // 3
            b"\"red\"".to_vec(),   // 4
            b"\"blue\"".to_vec(),  // 5
            b"\"green\"".to_vec(), // 6
        ];
        let schema = r#"{"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"color":"red"} - should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"color"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '"red"'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_enum_accepts_second_value() {
        let vocab = vec![
            b"{".to_vec(),         // 0
            b"}".to_vec(),         // 1
            b"\"color\"".to_vec(), // 2
            b":".to_vec(),         // 3
            b"\"red\"".to_vec(),   // 4
            b"\"blue\"".to_vec(),  // 5
        ];
        let schema = r#"{"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"color":"blue"} - should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"color"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(5).unwrap(); // '"blue"'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_enum_rejects_invalid_value() {
        let vocab = vec![
            b"{".to_vec(),         // 0
            b"}".to_vec(),         // 1
            b"\"color\"".to_vec(), // 2
            b":".to_vec(),         // 3
            b"\"red\"".to_vec(),   // 4
            b"\"blue\"".to_vec(),  // 5
            b"\"green\"".to_vec(), // 6 - not in enum
        ];
        let schema = r#"{"type": "object", "properties": {"color": {"enum": ["red", "blue"]}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"color"'
        engine.advance(3).unwrap(); // ':'

        // try to use "green" - not in enum, should fail
        let result = engine.advance(6);
        assert!(result.is_err());
    }

    #[test]
    fn test_enum_prefix_value_does_not_hide_longer_value() {
        let vocab: Vec<Vec<u8>> = (0..=255).map(|byte| vec![byte]).collect();
        let schema = r#"{"type":"array","items":{"enum":[12,123]}}"#;
        for document in ["[123]", "[12,123]", "[12]"] {
            let mut engine = JsonEngine::new(vocab.clone(), schema).unwrap();
            for byte in document.bytes() {
                engine.advance(byte as usize).unwrap();
            }
            assert!(engine.is_finished(), "{document}");
        }

        let mut engine = JsonEngine::new(vocab.clone(), r#"{"enum":[12,123]}"#).unwrap();
        engine.advance(b'1' as usize).unwrap();
        engine.advance(b'2' as usize).unwrap();
        assert!(engine.is_finished());
        let valid = engine.get_valid_tokens();
        assert!(valid.contains(&(b'3' as usize)));
        assert!(!valid.contains(&(b'4' as usize)));
        engine.advance(b'3' as usize).unwrap();
        assert!(engine.is_finished());
        assert!(engine.get_valid_tokens().is_empty());
    }

    #[test]
    fn test_union_type_accepts_string() {
        // union type: ["string", "null"]
        let vocab = vec![
            b"{".to_vec(),               // 0
            b"}".to_vec(),               // 1
            b"\"description\"".to_vec(), // 2
            b":".to_vec(),               // 3
            b"\"text\"".to_vec(),        // 4 - string value
            b"null".to_vec(),            // 5 - null value
        ];
        let schema =
            r#"{"type": "object", "properties": {"description": {"type": ["string", "null"]}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"description":"text"} - string value should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"description"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '"text"'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_union_type_accepts_null() {
        // union type: ["string", "null"]
        let vocab = vec![
            b"{".to_vec(),               // 0
            b"}".to_vec(),               // 1
            b"\"description\"".to_vec(), // 2
            b":".to_vec(),               // 3
            b"\"text\"".to_vec(),        // 4 - string value
            b"null".to_vec(),            // 5 - null value
        ];
        let schema =
            r#"{"type": "object", "properties": {"description": {"type": ["string", "null"]}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"description":null} - null value should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"description"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(5).unwrap(); // 'null'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_union_type_with_number_allows_fractions() {
        // "integer" listed before "number" must not drop the fraction and
        // exponent that "number" allows.
        for types in [
            r#"["integer", "number"]"#,
            r#"["number", "integer"]"#,
            r#"["integer", "null", "number"]"#,
        ] {
            let schema = format!(r#"{{"type": {types}}}"#);
            for doc in ["2.25", "-0.5", "1e5", "7"] {
                assert!(accepts_complete(&schema, doc), "{types} {doc}");
            }
        }
        let schema = r#"{"type": ["integer", "null"]}"#;
        assert_eq!(rejected_at(schema, "2.25"), Some(1));
        assert!(accepts_complete(schema, "7"));
        let property =
            r#"{"type": "object", "properties": {"a": {"type": ["integer", "number"]}}}"#;
        assert!(accepts_complete(property, r#"{"a":-0.5}"#));
    }

    #[test]
    fn test_integer_blocks_decimal_point() {
        let vocab = vec![
            b"{".to_vec(),      // 0
            b"}".to_vec(),      // 1
            b"\"id\"".to_vec(), // 2
            b":".to_vec(),      // 3
            b"10".to_vec(),     // 4
            b".".to_vec(),      // 5 - decimal point
        ];
        let schema = r#"{"type": "object", "properties": {"id": {"type": "integer"}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"id"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '10'

        // decimal point should not be valid for integer
        let valid = engine.get_valid_tokens();
        assert!(!valid.contains(&5)); // '.' should NOT be valid
    }

    #[test]
    fn test_number_allows_decimal_point() {
        let vocab = vec![
            b"{".to_vec(),         // 0
            b"}".to_vec(),         // 1
            b"\"score\"".to_vec(), // 2
            b":".to_vec(),         // 3
            b"10".to_vec(),        // 4
            b".".to_vec(),         // 5 - decimal point
            b"5".to_vec(),         // 6
        ];
        let schema = r#"{"type": "object", "properties": {"score": {"type": "number"}}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        // {"score":10.5} should succeed
        engine.advance(0).unwrap(); // '{'
        engine.advance(2).unwrap(); // '"score"'
        engine.advance(3).unwrap(); // ':'
        engine.advance(4).unwrap(); // '10'
        engine.advance(5).unwrap(); // '.'
        engine.advance(6).unwrap(); // '5'
        engine.advance(1).unwrap(); // '}'

        assert!(engine.is_finished());
    }

    #[test]
    fn test_root_array_schema() {
        let vocab = vec![
            b"[".to_vec(),     // 0
            b"]".to_vec(),     // 1
            b"\"a\"".to_vec(), // 2
            b",".to_vec(),     // 3
            b"\"b\"".to_vec(), // 4
        ];
        let schema = r#"{"type":"array","minItems":2,"maxItems":2,"items":{"type":"string"}}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        engine.advance(0).unwrap(); // '['
        engine.advance(2).unwrap(); // '"a"'
        engine.advance(3).unwrap(); // ','
        engine.advance(4).unwrap(); // '"b"'

        let valid = engine.get_valid_tokens();
        assert!(valid.contains(&1));
        assert!(!valid.contains(&3));

        engine.advance(1).unwrap(); // ']'
        assert!(engine.is_finished());
    }

    #[test]
    fn test_root_integer_schema_finishes_without_delimiter() {
        let vocab = vec![b"42".to_vec(), b".".to_vec()];
        let schema = r#"{"type":"integer"}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        let initial_valid = engine.get_valid_tokens();
        assert!(initial_valid.contains(&0));
        assert!(!initial_valid.contains(&1));

        engine.advance(0).unwrap(); // '42'
        assert!(engine.is_finished());
    }

    #[test]
    fn test_root_string_schema_uses_pattern_and_length_constraints() {
        let vocab = vec![
            b"\"AB\"".to_vec(),  // 0
            b"\"ABC\"".to_vec(), // 1
            b"\"ab\"".to_vec(),  // 2
        ];
        let schema = r#"{"type":"string","pattern":"^[A-Z]+$","minLength":2,"maxLength":2}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();

        let valid = engine.get_valid_tokens();
        assert!(valid.contains(&0));
        assert!(!valid.contains(&1));
        assert!(!valid.contains(&2));

        engine.advance(0).unwrap();
        assert!(engine.is_finished());
    }

    #[test]
    fn test_unbounded_pattern_rejects_characters_that_can_never_match() {
        let vocab = vec![b"\"".to_vec(), b"A".to_vec(), b"B".to_vec(), b"X".to_vec()];
        let mut engine = JsonEngine::new(vocab, r#"{"type":"string","pattern":"^AB"}"#).unwrap();
        engine.advance(0).unwrap();
        // After a leading X the string could never match, so never close.
        assert_eq!(engine.get_valid_tokens(), vec![1]);
        engine.advance(1).unwrap();
        engine.advance(2).unwrap();
        assert_eq!(engine.get_valid_tokens(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_min_length_pattern_rejects_branches_that_end_too_short() {
        let vocab = vec![b"\"".to_vec(), b"A".to_vec(), b"B".to_vec()];
        let schema = r#"{"type":"string","pattern":"^(A|BBB)$","minLength":2}"#;
        let mut engine = JsonEngine::new(vocab, schema).unwrap();
        engine.advance(0).unwrap();
        // "A" matches but is shorter than minLength and cannot grow.
        assert_eq!(engine.get_valid_tokens(), vec![2]);
        engine.advance(2).unwrap();
        engine.advance(2).unwrap();
        assert_eq!(engine.get_valid_tokens(), vec![2]);
        engine.advance(2).unwrap();
        assert_eq!(engine.get_valid_tokens(), vec![0]);
    }

    #[test]
    fn test_min_length_outside_pattern_lengths_is_rejected() {
        let vocab = || vec![b"\"".to_vec(), b"A".to_vec()];
        for (schema, accepted) in [
            (r#"{"type":"string","pattern":"^[A-Z]{3}$","minLength":5}"#, false),
            // Two characters are four bytes: lengths count characters.
            (r#"{"type":"string","pattern":"^é{2}$","minLength":3}"#, false),
            (r#"{"type":"string","pattern":"^é{2}$","minLength":2}"#, true),
            // Lengths 1 and 4 match, but none in 2..=3.
            (r#"{"type":"string","pattern":"^(A|BBBB)$","minLength":2,"maxLength":3}"#, false),
            (r#"{"type":"string","pattern":"^(A|BBBB)$","minLength":2,"maxLength":4}"#, true),
            // Search semantics: anything may follow the match.
            (r#"{"type":"string","pattern":"^AB","minLength":5}"#, true),
        ] {
            assert_eq!(JsonEngine::new(vocab(), schema).is_ok(), accepted, "{schema}");
        }
    }

    fn feed_bytes(schema: &str, doc: impl AsRef<[u8]>) -> Result<JsonEngine, usize> {
        let vocab = (0..=255u8).map(|b| vec![b]).collect();
        let mut engine = JsonEngine::new(vocab, schema).unwrap();
        for (offset, &byte) in doc.as_ref().iter().enumerate() {
            if !engine.get_valid_tokens().contains(&(byte as usize)) {
                return Err(offset);
            }
            engine.advance(byte as usize).unwrap();
        }
        Ok(engine)
    }

    fn rejected_at(schema: &str, doc: impl AsRef<[u8]>) -> Option<usize> {
        feed_bytes(schema, doc).err()
    }

    fn accepts_complete(schema: &str, doc: impl AsRef<[u8]>) -> bool {
        feed_bytes(schema, doc).is_ok_and(|engine| engine.is_finished())
    }

    #[test]
    fn test_invalid_string_contents_are_rejected() {
        let string = r#"{"type":"string"}"#;
        for (doc, offset) in [
            (&br#""\x""#[..], 2),
            (br#""\u00G0""#, 5),
            // A low surrogate cannot stand alone, and a high one needs one
            // next; refused at the first byte that leaves no scalar to encode.
            (br#""\uDC00""#, 4),
            (br#""\uD800x""#, 7),
            (br#""\uD800\u0041""#, 9),
            // Raw control characters must be escaped.
            (b"\"a\nb\"", 2),
            // Invalid UTF-8: a continuation byte alone, and an overlong lead.
            (b"\"\x80\"", 1),
            (b"\"\xc0\xaf\"", 1),
            (b"\"\xed\xa0\x80\"", 2),
        ] {
            assert_eq!(rejected_at(string, doc), Some(offset), "{doc:?}");
        }
        assert!(accepts_complete(string, r#""\u00e9\uD83D\uDE80é🚀""#));
    }

    #[test]
    fn test_partial_escape_must_still_encode_a_character() {
        // Every completion of these prefixes is a lone surrogate, which no
        // string may hold, so offering them would leave no valid next token.
        for schema in [r#"{"type":"string"}"#, r#"{"type":"string","pattern":"B"}"#] {
            for (prefix, token, expected) in [
                (&br#"""#[..], &br"\uDC"[..], false),
                (br#"""#, br"\uD", true),
                (br#"""#, br"\uD83D", true),
                (br#""\uD83D"#, br"\", true),
                (br#""\uD83D"#, br"\uDC", true),
                (br#""\uD83D"#, br"\uD8", false),
                (br#""\uD83D"#, br"\u0", false),
                (br#""\uD83D"#, b"A", false),
                (br#""\uD83D\uDC"#, b"A", true),
            ] {
                let mut engine =
                    JsonEngine::new(vec![prefix.to_vec(), token.to_vec()], schema).unwrap();
                engine.advance(0).unwrap();
                assert_eq!(
                    engine.get_valid_tokens().contains(&1),
                    expected,
                    "{schema} {prefix:?} {token:?}"
                );
            }
        }
    }

    #[test]
    fn test_root_boolean_and_null_schemas() {
        let bool_vocab = vec![b"true".to_vec(), b"false".to_vec(), b"null".to_vec()];
        let mut bool_engine = JsonEngine::new(bool_vocab, r#"{"type":"boolean"}"#).unwrap();
        let valid_bool = bool_engine.get_valid_tokens();
        assert!(valid_bool.contains(&0));
        assert!(valid_bool.contains(&1));
        assert!(!valid_bool.contains(&2));
        bool_engine.advance(0).unwrap();
        assert!(bool_engine.is_finished());

        let null_vocab = vec![b"true".to_vec(), b"null".to_vec()];
        let mut null_engine = JsonEngine::new(null_vocab, r#"{"type":"null"}"#).unwrap();
        let valid_null = null_engine.get_valid_tokens();
        assert!(!valid_null.contains(&0));
        assert!(valid_null.contains(&1));
        null_engine.advance(1).unwrap();
        assert!(null_engine.is_finished());
    }

    #[test]
    fn test_pattern_matches_anywhere_in_the_string() {
        let schema =
            |pattern: &str| serde_json::json!({"type": "string", "pattern": pattern}).to_string();
        assert!(accepts_complete(&schema("AB"), r#""XABX""#));
        assert!(accepts_complete(&schema("^AB"), r#""ABX""#));
        assert!(accepts_complete(&schema("AB$"), r#""XAB""#));
        assert_eq!(rejected_at(&schema("AB$"), r#""ABX""#), Some(4));
        // the search wrapper must not change what the pattern's `.` matches.
        assert_eq!(rejected_at(&schema("^A.B$"), r#""A\nB""#), Some(3));
        assert!(accepts_complete(&schema("^A.B$"), r#""A\tB""#));
    }

    #[test]
    fn test_uncompilable_pattern_is_rejected() {
        // `a)|(b` is unbalanced; spliced into a wrapper it would compile.
        for pattern in ["(", "a)|(b", "[z-a]"] {
            let schema = serde_json::json!({"type": "string", "pattern": pattern}).to_string();
            let error = JsonEngine::new(vec![b"\"".to_vec()], &schema)
                .err()
                .unwrap_or_else(|| panic!("{pattern} compiled"));
            assert!(
                error.to_string().contains("Failed to compile regex"),
                "{pattern}: {error}"
            );
        }
    }

    #[test]
    fn test_unsupported_pattern_syntax_is_rejected() {
        // syntax that Rust reads differently from ECMA-262, or that a schema
        // pattern does not support, fails rather than changing its meaning.
        for (pattern, message) in [
            (r"\s", r"unsupported escape \s"),
            (r"a\b", r"unsupported escape \b"),
            (r"(a)\1", r"unsupported escape \1"),
            (r"\u0041", r"unsupported escape \u"),
            (r"\p{L}", r"unsupported escape \p"),
            (r"\x41", r"unsupported escape \x"),
            (r"a\", "unfinished escape"),
            ("[[a]]", "nested character classes"),
            ("[a-z&&[^x]]", "set operations are unsupported"),
            ("[a--b]", "set operations are unsupported"),
            ("[a~~b]", "set operations are unsupported"),
            ("(?=x)", "noncapturing groups are supported"),
            ("(?<=a)b", "noncapturing groups are supported"),
            ("(?P<n>a)", "noncapturing groups are supported"),
            ("(?i)a", "noncapturing groups are supported"),
        ] {
            let schema = serde_json::json!({"type": "string", "pattern": pattern}).to_string();
            let error = JsonEngine::new(vec![b"\"".to_vec()], &schema)
                .err()
                .unwrap_or_else(|| panic!("{pattern} compiled"));
            assert!(error.to_string().contains(message), "{pattern}: {error}");
        }
    }

    #[test]
    fn test_format_offers_only_characters_that_can_finish() {
        let offered = |schema: &str, prefix: &str| -> String {
            let engine = feed_bytes(schema, prefix).unwrap_or_else(|at| panic!("{prefix} at {at}"));
            let printable = |&token: &usize| (0x20..0x7f).contains(&token) && token != b'\\' as usize;
            engine.get_valid_tokens().into_iter().filter(printable).map(|token| token as u8 as char).collect()
        };
        let date = r#"{"type":["string","null"],"format":"date"}"#;
        let recent = r#"{"type":"string","format":"date","pattern":"^20[12]"}"#;
        let short = r#"{"type":"string","format":"ipv4","maxLength":9}"#;
        let long = r#"{"type":"string","format":"duration","minLength":4}"#;
        for (schema, prefix, expected) in [
            (date, "", " \"n"),
            (date, "\"000", "123456789"),
            (date, "\"2023-02-2", "012345678"),
            (date, "\"2024-02-2", "0123456789"),
            (date, "\"2100-02-2", "012345678"),
            (date, "\"2024-02-29", "\""),
            (recent, "\"", "2"),
            (recent, "\"20", "12"),
            // Each octet still to come takes a digit and a dot.
            (short, "\"25", ".012345"),
            (short, "\"25.25", "."),
            (short, "\"25.25.", "0123456789"),
            // One day or week is too short, and only the day can go on.
            (long, "\"P1", "0123456789DMY"),
            (long, "\"P1D", "T"),
        ] {
            assert_eq!(offered(schema, prefix), expected, "{schema} {prefix}");
        }
    }

    #[test]
    fn test_pattern_shorthand_classes_are_ascii() {
        let schema =
            |pattern: &str| serde_json::json!({"type": "string", "pattern": pattern}).to_string();
        assert!(accepts_complete(&schema(r"^\d\w[\d]$"), r#""7_7""#));
        // other scripts' digits and letters are `\D` and `\W`, as in ECMA-262.
        assert_eq!(rejected_at(&schema(r"^\d$"), r#""٣""#), Some(1));
        assert_eq!(rejected_at(&schema(r"^[\d]$"), r#""٣""#), Some(1));
        assert_eq!(rejected_at(&schema(r"^\w$"), r#""é""#), Some(1));
        assert!(accepts_complete(&schema(r"^\D\W$"), r#""٣é""#));
        assert_eq!(rejected_at(&schema(r"^\D$"), r#""7""#), Some(1));
        assert_eq!(rejected_at(&schema(r"^\W$"), r#""_""#), Some(1));
    }

    #[test]
    fn test_pattern_dot_excludes_line_terminators() {
        let dot = serde_json::json!({"type": "string", "pattern": "^a.b$"}).to_string();
        for doc in [r#""a\tb""#, r#""aéb""#, r#""a🚀b""#, r#""a.b""#] {
            assert!(accepts_complete(&dot, doc), "{doc}");
        }
        assert_eq!(rejected_at(&dot, r#""a\nb""#), Some(3));
        assert_eq!(rejected_at(&dot, r#""a\rb""#), Some(3));
        assert_eq!(rejected_at(&dot, b"\"a\xe2\x80\xa8b\""), Some(4));
        assert_eq!(rejected_at(&dot, b"\"a\xe2\x80\xa9b\""), Some(4));
        assert_eq!(rejected_at(&dot, r#""a\u2028b""#), Some(7));
        assert_eq!(rejected_at(&dot, r#""a\u2029b""#), Some(7));
    }

    #[test]
    fn test_portable_pattern_syntax_keeps_its_meaning() {
        let schema =
            |pattern: &str| serde_json::json!({"type": "string", "pattern": pattern}).to_string();
        let groups = schema("^(?:ab)+(c|d)$");
        assert!(accepts_complete(&groups, r#""ababd""#));
        assert_eq!(rejected_at(&groups, r#""abac""#), Some(4));
        // escaped punctuation is itself, and `.` in a class is literal.
        let punctuation = schema(r"^\.\/\-\$\[\]\{\}[.]$");
        assert!(accepts_complete(&punctuation, r#""./-$[]{}.""#));
        assert_eq!(rejected_at(&punctuation, r#""./-$[]{}x""#), Some(9));
        assert!(accepts_complete(&schema(r"^\t\f$"), r#""\t\f""#));
    }

    #[test]
    fn test_string_lengths_count_characters() {
        let bounded = r#"{"type":"string","minLength":2,"maxLength":2}"#;
        assert!(accepts_complete(bounded, r#""éé""#));
        assert!(accepts_complete(bounded, r#""🚀A""#));
        assert_eq!(rejected_at(bounded, r#""é""#), Some(3));
        assert_eq!(rejected_at(bounded, r#""ééé""#), Some(5));
        // an escape is one character, however many bytes encode it.
        assert!(accepts_complete(bounded, r#""\u00e9\n""#));
        let pattern = r#"{"type":"string","pattern":"^é+$","maxLength":2}"#;
        assert!(accepts_complete(pattern, r#""éé""#));
        assert_eq!(rejected_at(pattern, r#""ééé""#), Some(5));
    }

    #[test]
    fn test_string_escapes_decode_to_the_characters_they_encode() {
        let schema =
            |pattern: &str| serde_json::json!({"type": "string", "pattern": pattern}).to_string();
        for (pattern, doc) in [
            (r"^\n$", r#""\n""#),
            (r"^\t\r$", r#""\t\r""#),
            ("^\x08\\f$", r#""\b\f""#),
            (r#"^"\\/$"#, r#""\"\\\/""#),
            (r#"^"\\$"#, r#""\u0022\u005C""#),
            ("^\x01\x7f$", r#""\u0001\u007F""#),
            ("^é$", r#""\u00E9""#),
            ("^🚀$", r#""\uD83D\uDE80""#),
        ] {
            assert!(accepts_complete(&schema(pattern), doc), "{pattern} {doc}");
        }
        // the escaped byte itself is not the character.
        assert_eq!(rejected_at(&schema(r"^[n\t]$"), r#""\n""#), Some(2));
        assert_eq!(rejected_at(&schema(r"^(u00e9|\t)$"), r#""\u00e9""#), Some(5));
    }

    #[test]
    fn test_pending_characters_must_keep_the_pattern_reachable() {
        // a partial escape or UTF-8 sequence is allowed only if some
        // character it can still become keeps a match reachable.
        for (pattern, token, expected) in [
            // A plain character has no escape, except for `\/`.
            ("^AB", &br"\"[..], false),
            ("^/", br"\", true),
            ("^/", br"\u", false),
            ("^\"", br"\u002", true),
            ("^[#-~]", br"\u005", true),
            ("^[#-~]", br"\u002", false),
            ("^AB", b"\xc3", false),
            ("^é", b"\xc3", true),
            ("^é", b"\xc2", false),
            ("^é", br"\u00E", true),
            ("^é", br"\u00F", false),
            ("^🚀", b"\xf0\x9f", true),
            ("^🚀", b"\xf0\x90", false),
            ("^🚀", br"\uD83", true),
            ("^🚀", br"\uD84", false),
            ("^🚀", br"\uD83D\uDE8", true),
            ("^🚀", br"\uD83D\uDC", false),
        ] {
            let schema = serde_json::json!({"type": "string", "pattern": pattern}).to_string();
            let mut engine =
                JsonEngine::new(vec![b"\"".to_vec(), token.to_vec()], &schema).unwrap();
            engine.advance(0).unwrap();
            assert_eq!(
                engine.get_valid_tokens().contains(&1),
                expected,
                "{pattern} {token:?}"
            );
        }
    }

    const INT_ARRAY: &str = r#"{"type":"array","items":{"type":"integer"}}"#;
    const INT_OBJECT: &str =
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}"#;
    const INTEGER: &str = r#"{"type":"integer"}"#;
    const NUMBER: &str = r#"{"type":"number"}"#;

    #[test]
    fn test_array_rejects_trailing_comma() {
        assert!(serde_json::from_str::<serde_json::Value>("[1,]").is_err());
        assert_eq!(rejected_at(INT_ARRAY, "[1,]"), Some(3));
        assert_eq!(rejected_at(INT_ARRAY, "[1, ]"), Some(4));
        assert_eq!(rejected_at(INT_ARRAY, "[1,2,]"), Some(5));
    }

    #[test]
    fn test_object_rejects_trailing_comma() {
        assert!(serde_json::from_str::<serde_json::Value>(r#"{"a":1,}"#).is_err());
        assert_eq!(rejected_at(INT_OBJECT, r#"{"a":1,}"#), Some(7));
        assert_eq!(rejected_at(INT_OBJECT, r#"{"a":1, }"#), Some(8));
    }

    fn keyed_schema(key: &str) -> String {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {key: {"type": "integer"}},
            "required": [key]
        });
        schema.to_string()
    }

    #[test]
    fn test_key_escapes_decode_to_the_characters_they_encode() {
        for (key, doc) in [
            ("name", r#"{"name":1}"#),
            ("a\u{1}\u{7f}", r#"{"a\u0001\u007F":1}"#),
            ("é", r#"{"é":1}"#),
            ("é", r#"{"\u00e9":1}"#),
            ("🚀", r#"{"🚀":1}"#),
            ("🚀", r#"{"\uD83D\uDE80":1}"#),
            ("a/b", r#"{"a\/b":1}"#),
            ("a\"b", r#"{"a\"b":1}"#),
            ("a\"b", r#"{"a\u0022b":1}"#),
            ("a\nb", r#"{"a\nb":1}"#),
        ] {
            assert!(accepts_complete(&keyed_schema(key), doc), "{key:?} {doc}");
        }
    }

    #[test]
    fn test_key_prefixes_must_still_spell_an_allowed_key() {
        for (key, doc, offset) in [
            // "\n" is a newline, not the "n" of "name".
            ("\tname", &br#"{"\name":1}"#[..], 3),
            ("\tname", br#"{"\q"#, 3),
            ("name", br#"{"\"#, 2),
            ("name", br#"{"name\"#, 6),
            // a UTF-8 lead byte is allowed only if it starts the next character.
            ("é", b"{\"\xc2", 2),
            ("é", b"{\"\xc3\xa8", 3),
            ("🚀", br#"{"\ud83d\udc"#, 11),
        ] {
            assert_eq!(
                rejected_at(&keyed_schema(key), doc),
                Some(offset),
                "{key:?} {doc:?}"
            );
        }
        // an escaped key is used once decoded, so it cannot repeat raw.
        let schema =
            r#"{"type":"object","properties":{"é":{"type":"integer"},"b":{"type":"integer"}}}"#;
        assert_eq!(rejected_at(schema, r#"{"\u00e9":1,"é"#), Some(13));
    }

    #[test]
    fn test_plain_characters_are_written_directly() {
        for character in ' '..='~' {
            let plain = !matches!(character, '"' | '\\');
            let quoted = serde_json::json!(format!("a{character}b")).to_string();
            let escaped = format!("\"a\\u{:04x}b\"", character as u32);
            // "a", this character and "b", in each kind of string a schema can ask for.
            for (string, listed) in [
                (serde_json::json!({"type": "string"}), false),
                (serde_json::json!({"type": "string", "minLength": 3, "maxLength": 3}), false),
                (serde_json::json!({"type": "string", "pattern": "^a[ -~]b$"}), false),
                (serde_json::json!({"type": "string", "pattern": "b$", "maxLength": 3}), false),
                (serde_json::json!({"const": format!("a{character}b")}), true),
                (serde_json::json!({"enum": [format!("a{character}b"), "a"]}), true),
            ] {
                let schema = string.to_string();
                assert!(accepts_complete(&schema, &quoted), "{schema} {quoted}");
                // A listed value is only ever written one way.
                let accepted = accepts_complete(&schema, &escaped);
                assert_eq!(accepted, !plain && !listed, "{schema} {escaped}");
                // Finished output, which anything may have written, can hold any escape.
                assert!(crate::validate_json_output(&schema, &escaped).is_ok(), "{schema} {escaped}");
            }
            let schema = keyed_schema(&format!("a{character}b"));
            assert!(accepts_complete(&schema, format!("{{{quoted}:1}}")), "{quoted}");
            let document = format!("{{{escaped}:1}}");
            // In a key, the escape is refused as soon as it can only be this character.
            let refused = plain.then_some(if character == '/' { 4 } else { 3 });
            assert_eq!(rejected_at(&schema, &document), refused, "{escaped}");
            assert!(crate::validate_json_output(&schema, &document).is_ok(), "{escaped}");
        }
    }

    #[test]
    fn test_escapes_are_refused_once_no_character_that_needs_one_is_left() {
        // Every `\u` escape of one UTF-16 unit and every beginning of one, each
        // with the units it can still become.
        let mut tokens = vec![Vec::new()];
        let mut units = vec![0..0];
        for digits in 0..=4 {
            let rest = 4 * (4 - digits);
            for value in 0..1usize << (4 * digits) {
                for text in [format!("{value:0digits$x}"), format!("{value:0digits$X}")] {
                    let text = if digits == 0 { "" } else { &text };
                    tokens.push(format!("\\u{text}").into_bytes());
                    units.push(value << rest..(value + 1) << rest);
                }
            }
        }
        // A pair of surrogates encodes one character, and the first half comes first.
        fn low(unit: usize) -> bool {
            (0xdc00..=0xdfff).contains(&unit)
        }
        fn needed(unit: usize) -> bool {
            matches!(unit, 0..=0x1f | 0x22 | 0x5c | 0x7f..) && !low(unit)
        }
        let keys = serde_json::json!({"type": "object", "properties": {
            "name": {}, "\u{1}": {}, "\"": {}, "é": {}, "🚀": {}}});
        let text = |schema: &str| format!(r#"{{"type":"string",{schema}}}"#);
        let cases: [(String, &str, fn(usize) -> bool); 12] = [
            (r#"{"type":"string"}"#.into(), "\"", needed),
            (text(r#""minLength":2,"maxLength":2"#), "\"a", needed),
            (text(r#""minLength":2,"maxLength":2"#), "\"ab", |_| false),
            (text(r#""pattern":"^[a-z]""#), "\"", |_| false),
            (text(r#""pattern":"^[ -~]""#), "\"", |unit| matches!(unit, 0x22 | 0x5c)),
            (text(r#""pattern":"^[^é]""#), "\"", |unit| needed(unit) && unit != 0xe9),
            (text(r#""pattern":"a.é$""#), "\"", needed),
            // Only the line break leaves a match that is neither too short nor too long.
            (text(r#""pattern":"^(é|\n{3}|\"{5})$","minLength":2,"maxLength":4"#), "\"", |unit| unit == 0xa),
            (text(r#""pattern":"é$","maxLength":2"#), "\"a", |unit| unit == 0xe9),
            (keys.to_string(), "{\"", |unit| matches!(unit, 0x1 | 0x22 | 0xe9 | 0xd83d)),
            (r#"{"type":"string"}"#.into(), "\"\\ud83d", low),
            (keys.to_string(), "{\"\\ud83d", |unit| unit == 0xde80),
        ];
        for (schema, prefix, allowed) in cases {
            tokens[0] = prefix.into();
            let mut engine = JsonEngine::new(tokens.clone(), &schema).unwrap();
            engine.advance(0).unwrap();
            let mut valid = vec![false; tokens.len()];
            engine.get_valid_tokens().into_iter().for_each(|token| valid[token] = true);
            // A few wrong tokens are enough to tell; there could be thousands.
            let wrong = (1..tokens.len())
                .filter(|&token| valid[token] != units[token].clone().any(allowed))
                .map(|token| String::from_utf8_lossy(&tokens[token]));
            assert_eq!(wrong.take(5).collect::<Vec<_>>(), [""; 0], "{schema} {prefix}");
        }
    }

    #[test]
    fn test_number_rejects_leading_zeros() {
        assert!(serde_json::from_str::<serde_json::Value>("007").is_err());
        assert_eq!(rejected_at(INTEGER, "007"), Some(1));
        assert_eq!(rejected_at(INTEGER, "-01"), Some(2));
        assert_eq!(rejected_at(NUMBER, "00.5"), Some(1));
        assert_eq!(rejected_at(INT_ARRAY, "[01]"), Some(2));
        // zeros after the integer part are fine
        assert!(accepts_complete(NUMBER, "0.05"));
        assert!(accepts_complete(NUMBER, "1e05"));
    }

    #[test]
    fn test_number_requires_digit_before_decimal_or_exponent() {
        assert_eq!(rejected_at(NUMBER, "-.5"), Some(1));
        assert_eq!(rejected_at(NUMBER, "-e5"), Some(1));
        assert_eq!(rejected_at(NUMBER, "1.e5"), Some(2));
        assert_eq!(rejected_at(NUMBER, "1.E5"), Some(2));
    }

    #[test]
    fn test_enum_value_rejects_trailing_comma_and_defers_to_parent() {
        // single-byte candidates stay on the stack until a delimiter arrives
        let enum_object =
            r#"{"type":"object","properties":{"n":{"enum":[1,2]},"b":{"type":"integer"}}}"#;
        let enum_array = r#"{"type":"array","items":{"enum":[1,2]}}"#;
        let enum_array_min = r#"{"type":"array","minItems":2,"items":{"enum":[1,2]}}"#;
        let root_enum = r#"{"enum":[1,2]}"#;

        assert_eq!(rejected_at(enum_object, r#"{"n":1,}"#), Some(7));
        assert_eq!(rejected_at(enum_array, "[1,]"), Some(3));
        // the parent's minitems check applies after an enum item
        assert_eq!(rejected_at(enum_array_min, "[1]"), Some(2));
        // a root value cannot be followed by a delimiter
        assert_eq!(rejected_at(root_enum, "1,"), Some(1));
        assert_eq!(rejected_at(root_enum, "1]"), Some(1));

        assert!(accepts_complete(enum_object, r#"{"n":1,"b":2}"#));
        assert!(accepts_complete(enum_object, r#"{"n":2 }"#));
        assert!(accepts_complete(enum_array, "[1,2]"));
        assert!(accepts_complete(enum_array_min, "[1, 2]"));
        assert!(accepts_complete(root_enum, "1"));
        assert!(accepts_complete(root_enum, "2 "));
    }

    #[test]
    fn test_accepts_valid_json_documents() {
        let cases = [
            (INT_ARRAY, "[1,2]"),
            (INT_ARRAY, "[ 1 , 2 ]"),
            (INT_ARRAY, "[]"),
            (INT_ARRAY, "[0,-0,10]"),
            (INT_OBJECT, r#"{"a":1,"b":2}"#),
            (INT_OBJECT, r#"{ "a" : 1 , "b" : 2 }"#),
            (INT_OBJECT, "{}"),
            (INTEGER, "0"),
            (INTEGER, "-0"),
            (INTEGER, "10"),
            (NUMBER, "-0.5"),
            (NUMBER, "1e+2"),
            (NUMBER, "1E-2"),
            (NUMBER, "0e5"),
            (NUMBER, "12.50e10"),
        ];
        for (schema, doc) in cases {
            assert!(
                serde_json::from_str::<serde_json::Value>(doc).is_ok(),
                "{doc} is not JSON"
            );
            assert!(accepts_complete(schema, doc), "rejected {doc} for {schema}");
        }
    }

    /// This many bytes of whitespace, of every kind in turn.
    fn whitespace(length: usize) -> String {
        "\n \t\r".chars().cycle().take(length).collect()
    }

    /// Whether the engine takes a document split into tokens of this size.
    fn accepts_in_tokens_of(schema: &str, document: &str, size: usize) -> bool {
        let tokens: Vec<Vec<u8>> = document.as_bytes().chunks(size).map(<[u8]>::to_vec).collect();
        let count = tokens.len();
        let mut engine = JsonEngine::new(tokens, schema).unwrap();
        (0..count).all(|token| engine.advance(token).is_ok()) && engine.is_finished()
    }

    #[test]
    fn test_whitespace_is_limited_in_every_gap() {
        // After 12, one reading is in an open number and another at the end of a
        // listed value; whitespace ends each in its own way.
        let schema = r#"{"type":"object","properties":{"a":{"type":"array","items":{"anyOf":[{"type":"integer"},{"enum":[1,12]},{"type":"object","properties":{"b":{"type":"string"}}},{"type":"array"}]}},"c":{"type":"boolean"}}}"#;
        let tokens = [
            "{", "\"a\"", ":", "[", "12", ",", "{", "\"b\"", ":", "\"x  y\"", "}", ",", "[", "]", ",",
            "{", "}", "]", ",", "\"c\"", ":", "true", "}",
        ];
        let mut depth = 0;
        let mut padded = String::new();
        for (index, token) in tokens.iter().enumerate() {
            let (before, after) = (tokens[..index].concat(), tokens[index..].concat());
            let limit = 2 + 4 * depth;
            let full = whitespace(limit);
            // With the gap full, the next token is still there to go on with.
            assert!(accepts_complete(schema, format!("{before}{full}{after}")), "{before}");
            let over = format!("{before}{}{after}", whitespace(limit + 1));
            assert_eq!(rejected_at(schema, &over), Some(before.len() + limit), "{before}");
            assert!(!accepts_in_tokens_of(schema, &over, over.len()), "{before}");
            // It is valid JSON all the same.
            assert!(crate::validate_json_output(schema, &over).is_ok(), "{before}");

            padded += &(full + token);
            match *token {
                "{" | "[" => depth += 1,
                "}" | "]" => depth -= 1,
                _ => {}
            }
        }
        // Every gap has a limit of its own, however the tokens divide them.
        for size in [1, 2, 3, 7, padded.len()] {
            assert!(accepts_in_tokens_of(schema, &padded, size), "{size}");
        }
    }

    #[test]
    fn test_whitespace_limit_counts_across_tokens() {
        // Token n is n bytes of whitespace, and token 10 + n is that and a quote.
        let mut vocab = vec![b"{".to_vec()];
        vocab.extend((1..10).map(|length| whitespace(length).into_bytes()));
        vocab.extend((0..10).map(|length| (whitespace(length) + "\"").into_bytes()));
        for first in 0..=6 {
            for second in 0..=6 - first {
                let mut engine = JsonEngine::new(vocab.clone(), INT_OBJECT).unwrap();
                engine.advance(0).unwrap();
                for length in [first, second].into_iter().filter(|&length| length > 0) {
                    engine.advance(length).unwrap();
                }
                // Six bytes fit in an object that nothing else is around.
                let left = 6 - first - second;
                let expected: Vec<usize> = (1..=left).chain(10..=10 + left).collect();
                assert_eq!(engine.get_valid_tokens(), expected, "{first} {second}");
                assert!(engine.advance(left + 1).is_err());
            }
        }
        // Whitespace after the document ends it, so it cannot be repeated.
        let vocab = vec![(String::from("{}") + &whitespace(99)).into_bytes(), b" ".to_vec()];
        let mut engine = JsonEngine::new(vocab, INT_OBJECT).unwrap();
        engine.advance(0).unwrap();
        assert!(engine.is_finished());
        assert!(engine.get_valid_tokens().is_empty());
    }

    #[test]
    fn test_pretty_printed_documents_are_accepted_at_any_depth() {
        let mut schema = serde_json::json!({"type": "integer"});
        let mut value = serde_json::json!(1);
        for _ in 0..6 {
            schema = serde_json::json!({"type": "array", "items": {"type": "object", "properties": {
                "a": schema, "b": {"type": "array", "items": {"type": "string"}}}}});
            value = serde_json::json!([{"a": value, "b": ["x", ""]}, {"b": []}, {}]);
        }
        let pretty = serde_json::to_string_pretty(&value).unwrap();
        for unit in ["  ", "    ", "\t"] {
            for line_break in ["\n", "\r\n"] {
                let lines = pretty.lines().map(|line| {
                    let text = line.trim_start();
                    unit.repeat((line.len() - text.len()) / 2) + text
                });
                let document = lines.collect::<Vec<_>>().join(line_break);
                for size in [1, 5, document.len()] {
                    assert!(accepts_in_tokens_of(&schema.to_string(), &document, size), "{document}");
                }
            }
        }
        // An empty line, or a space before the line break, also fits.
        for document in ["{\n\n    \"a\": 1,\n\n    \"b\": 2\n\n}", "{ \n    \"a\": 1, \n    \"b\": 2 \n}"] {
            assert!(accepts_complete(INT_OBJECT, document), "{document:?}");
        }
    }

    #[test]
    fn test_whitespace_in_strings_is_not_limited() {
        let (key, text) = (" ".repeat(50), " ".repeat(200));
        let schema = serde_json::json!({"type": "object", "properties": {
            &key: {"anyOf": [{"type": "string"}, {"enum": [format!("a{text}b")]}]}}});
        for value in [text.clone(), format!("a{text}b"), "\n\t".repeat(50)] {
            let document = serde_json::json!({&key: value}).to_string();
            assert!(accepts_complete(&schema.to_string(), &document), "{document}");
        }
    }

    #[test]
    fn test_number_syntax_matches_serde() {
        // every string up to 4 bytes over the number alphabet completes a
        // number schema exactly when serde parses it as a JSON number
        let alphabet = b"01-+.eE";
        let mut docs = Vec::new();
        let mut frontier = vec![String::new()];
        for _ in 0..4 {
            frontier = frontier
                .iter()
                .flat_map(|doc| alphabet.iter().map(move |&b| format!("{doc}{}", b as char)))
                .collect();
            docs.extend(frontier.iter().cloned());
        }
        for doc in &docs {
            let is_number = serde_json::from_str::<serde_json::Number>(doc).is_ok();
            let is_integer = is_number && !doc.contains(['.', 'e', 'E']);
            assert_eq!(accepts_complete(NUMBER, doc), is_number, "number {doc}");
            assert_eq!(accepts_complete(INTEGER, doc), is_integer, "integer {doc}");
        }
    }

    #[test]
    fn test_pattern_character_class_edges_through_engine() {
        let group_chars = r#"{"type":"string","pattern":"^[(?]+$"}"#;
        assert!(accepts_complete(group_chars, r#""(?""#));
        assert_eq!(rejected_at(group_chars, r#""a""#), Some(1));

        let escaped_bracket = r#"{"type":"string","pattern":"^[\\]a]+$"}"#;
        assert!(accepts_complete(escaped_bracket, r#""]a""#));
        assert_eq!(rejected_at(escaped_bracket, r#""b""#), Some(1));

        for pattern in ["[]a]", "[^]a]", "[].]"] {
            let schema = serde_json::json!({"type": "string", "pattern": pattern}).to_string();
            let err = JsonEngine::new(vec![b"\"".to_vec()], &schema)
                .err()
                .unwrap_or_else(|| panic!("{pattern} should fail to compile"))
                .to_string();
            assert!(err.contains("start of character class"), "{pattern}: {err}");
        }
    }

    #[test]
    fn test_const_and_enum_numeric_equality_through_engine() {
        let const_in_enum = r#"{"const":1,"enum":[1.0,2]}"#;
        assert!(accepts_complete(const_in_enum, "1"));
        assert_eq!(rejected_at(const_in_enum, "2"), Some(0));

        let dup_enum = r#"{"enum":[1,1.0]}"#;
        let err = JsonEngine::new(vec![b"1".to_vec()], dup_enum)
            .err()
            .expect("duplicate numeric enum must be rejected")
            .to_string();
        assert!(err.contains("enum values must be unique"), "{err}");
    }
}
