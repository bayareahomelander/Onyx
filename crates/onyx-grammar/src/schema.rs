//! JSON schema parsing and blueprint extraction
//!
//! this module parses raw JSON schema definitions and extracts
//! the structural information needed for constraint enforcement.

use serde_json::{Map, Value};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::constraint::ConstraintError;
use crate::formats::Format;
use crate::regex_engine::{check_string_satisfiable, StringPattern};

fn invalid(path: &str, message: impl std::fmt::Display) -> ConstraintError {
    ConstraintError::CompilationError(format!("JSON schema {path}: {message}"))
}

/// Keywords that describe a value without constraining it.
const ANNOTATIONS: [&str; 5] = ["title", "description", "default", "examples", "$comment"];

/// serde_json parses documents up to this deep, so a deeper schema could
/// require output that cannot be validated. JSON text holding a schema without
/// references never reaches it.
const MAX_SCHEMA_DEPTH: usize = 127;

/// Schema nodes and enum values that references may expand to. Definitions that
/// refer to each other repeatedly can otherwise grow exponentially.
const MAX_REFERENCED_NODES: usize = 10_000;

/// Branches the parser may follow at once, which bounds the work per token.
const MAX_READINGS: usize = 64;

/// Branches of a oneOf, every two of which are compared.
const MAX_EXCLUSIVE_BRANCHES: usize = 1_000;

fn is_annotation(key: &str) -> bool {
    ANNOTATIONS.contains(&key)
}

/// Dialects whose meaning agrees with the supported keywords, without a final '#'.
const DIALECTS: [&str; 3] = [
    "https://json-schema.org/draft/2020-12/schema",
    "https://json-schema.org/draft/2019-09/schema",
    "http://json-schema.org/draft-07/schema",
];

/// Rewrite a schema without references: each `$ref` becomes the definition it
/// names, each `const` a one-value `enum`, and a `discriminator` a required
/// property of every branch. Annotations and the dialect are dropped; every other
/// keyword is kept for `validate_schema` to check.
pub fn resolve_schema(schema: &Value) -> Result<Value, ConstraintError> {
    if let Some(dialect) = schema.get("$schema") {
        let known = dialect
            .as_str()
            .is_some_and(|name| DIALECTS.contains(&name.strip_suffix('#').unwrap_or(name)));
        if !known {
            return Err(invalid("$", format!("unsupported $schema {dialect}")));
        }
    }
    for key in ["$defs", "definitions"] {
        if schema.get(key).is_some_and(|value| !value.is_object()) {
            return Err(invalid("$", format!("{key} must be an object")));
        }
    }
    let mut resolver = Resolver {
        root: schema,
        active: Vec::new(),
        referenced_nodes: 0,
    };
    resolver.resolve(schema, "$", 0)
}

/// Resolve and validate a schema, returning the resolved form.
pub fn prepare_schema(schema: &Value) -> Result<Value, ConstraintError> {
    let schema = resolve_schema(schema)?;
    validate_schema(&schema, "$")?;
    Ok(schema)
}

/// `prepare_schema`, keeping each string pattern it compiles in `patterns`
/// for the blueprint to share instead of compiling it again.
pub fn prepare_schema_compiling(
    schema: &Value,
    patterns: &mut StringPatterns,
) -> Result<Value, ConstraintError> {
    let schema = resolve_schema(schema)?;
    validate_node(&schema, "$", &mut Some(patterns))?;
    Ok(schema)
}

/// The schema's `format`, if it has one.
fn string_format(schema: &Value) -> Result<Option<&'static Format>, String> {
    let Some(name) = schema.get("format") else {
        return Ok(None);
    };
    Format::named(name.as_str().ok_or("format must be a string")?).map(Some)
}

/// What a schema asks of a string.
struct StringRule {
    format: Option<&'static Format>,
    /// Normalized.
    pattern: Option<String>,
    min_length: Option<usize>,
    /// The schema's maxLength, or its format's own limit if that is lower.
    max_length: Option<usize>,
}

impl StringRule {
    fn from_schema(schema: &Value) -> Result<Self, String> {
        let format = string_format(schema)?;
        let pattern = match schema.get("pattern") {
            None => None,
            Some(pattern) => Some(
                schema_pattern(pattern.as_str().ok_or("pattern must be a string")?)
                    .map_err(|error| error.to_string())?,
            ),
        };
        let length = |key| schema.get(key).and_then(Value::as_u64).map(|n| n as usize);
        Ok(Self {
            format,
            pattern,
            min_length: length("minLength"),
            max_length: length("maxLength")
                .into_iter()
                .chain(format.and_then(|format| format.max_length))
                .min(),
        })
    }

    /// Whether more than the length is restricted, which takes a DFA to follow.
    fn restricts_text(&self) -> bool {
        self.format.is_some() || self.pattern.is_some()
    }
}

/// The compiled string patterns and formats of one schema, by format,
/// normalized pattern and length limits: each distinct one is compiled once,
/// however often references repeat it.
#[derive(Default)]
pub struct StringPatterns(HashMap<StringKey, Arc<StringPattern>>);

type StringKey = (Option<&'static str>, String, Option<usize>, Option<usize>);

impl StringPatterns {
    fn compile(&mut self, rule: StringRule) -> Result<Arc<StringPattern>, String> {
        let StringRule { format, pattern, min_length, max_length } = rule;
        let name = format.map(|format| format.name);
        match self.0.entry((name, pattern.unwrap_or_default(), min_length, max_length)) {
            Entry::Occupied(entry) => Ok(Arc::clone(entry.get())),
            Entry::Vacant(entry) => {
                let pattern =
                    StringPattern::compile(format, &entry.key().1, min_length, max_length)?;
                Ok(Arc::clone(entry.insert(Arc::new(pattern))))
            }
        }
    }
}

struct Resolver<'a> {
    root: &'a Value,
    /// References being expanded; meeting one again means it is recursive.
    active: Vec<&'a str>,
    referenced_nodes: usize,
}

impl<'a> Resolver<'a> {
    fn resolve(
        &mut self,
        schema: &'a Value,
        path: &str,
        depth: usize,
    ) -> Result<Value, ConstraintError> {
        // validate_schema reports a schema that is not an object.
        let Some(object) = schema.as_object() else {
            return Ok(schema.clone());
        };
        if depth >= MAX_SCHEMA_DEPTH {
            return Err(invalid(path, "schema is nested too deeply"));
        }
        if !self.active.is_empty() {
            let values = object.get("enum").and_then(Value::as_array);
            self.referenced_nodes += 1 + values.map_or(0, Vec::len);
            if self.referenced_nodes > MAX_REFERENCED_NODES {
                return Err(invalid(path, "references expand to too many schemas"));
            }
        }
        let is_ignored = |key: &str| {
            is_annotation(key)
                || (depth == 0 && matches!(key, "$schema" | "$defs" | "definitions"))
        };

        if let Some(reference) = object.get("$ref") {
            let reference = reference
                .as_str()
                .ok_or_else(|| invalid(path, "$ref must be a string"))?;
            if let Some(key) = object.keys().find(|&key| key != "$ref" && !is_ignored(key)) {
                return Err(invalid(path, format!("$ref cannot be combined with '{key}'")));
            }
            let target = self.definition(reference, path)?;
            if self.active.contains(&reference) {
                return Err(invalid(path, format!("recursive $ref '{reference}' is unsupported")));
            }
            self.active.push(reference);
            let resolved = self.resolve(target, path, depth + 1);
            self.active.pop();
            return resolved;
        }

        let mut resolved = Map::new();
        for (key, value) in object {
            let value = match (key.as_str(), value) {
                (key, _) if key == "const" || is_ignored(key) => continue,
                ("properties", Value::Object(children)) => {
                    let mut properties = Map::new();
                    for (name, child) in children {
                        let path = format!("{path}.properties[{name:?}]");
                        properties.insert(name.clone(), self.resolve(child, &path, depth + 1)?);
                    }
                    Value::Object(properties)
                }
                ("items", items) => self.resolve(items, &format!("{path}.items"), depth + 1)?,
                ("discriminator", _) if union(schema).is_some() => continue,
                ("anyOf" | "oneOf", Value::Array(branches)) => {
                    let mut alternatives = Vec::with_capacity(branches.len());
                    for (index, branch) in branches.iter().enumerate() {
                        let path = format!("{path}.{key}[{index}]");
                        alternatives.push(self.resolve(branch, &path, depth + 1)?);
                    }
                    Value::Array(alternatives)
                }
                _ => value.clone(),
            };
            resolved.insert(key.clone(), value);
        }
        if let Some(constant) = object.get("const") {
            let listed = match object.get("enum") {
                None => true,
                Some(values) => values
                    .as_array()
                    .is_some_and(|v| v.iter().any(|listed| same_value(listed, constant))),
            };
            if !listed {
                return Err(invalid(path, "const is not one of the enum values"));
            }
            resolved.insert("enum".into(), Value::Array(vec![constant.clone()]));
        }
        let mut resolved = Value::Object(resolved);
        if let (Some(discriminator), Some(_)) = (object.get("discriminator"), union(schema)) {
            require_property(&mut resolved, discriminator_name(discriminator, path)?, path)?;
        }
        Ok(resolved)
    }

    /// The definition named by a `#/$defs/<name>` or `#/definitions/<name>`.
    fn definition(&self, reference: &str, path: &str) -> Result<&'a Value, ConstraintError> {
        ["$defs", "definitions"]
            .into_iter()
            .find_map(|key| {
                let name = reference.strip_prefix(&format!("#/{key}/"))?;
                // A further '/' points inside a definition, and '%' is URI encoding.
                if name.contains(['/', '%']) {
                    return None;
                }
                let name = name.replace("~1", "/").replace("~0", "~");
                self.root.get(key)?.get(name)
            })
            .ok_or_else(|| {
                invalid(
                    path,
                    format!("$ref '{reference}' does not name a definition in $defs or definitions"),
                )
            })
    }
}

/// The property that tells the branches of a union apart. The mapping from its
/// values to branches adds nothing to what the branches say themselves.
fn discriminator_name<'a>(discriminator: &'a Value, path: &str) -> Result<&'a str, ConstraintError> {
    discriminator
        .as_object()
        .filter(|object| {
            object
                .keys()
                .all(|key| matches!(key.as_str(), "propertyName" | "mapping"))
        })
        .and_then(|object| object.get("propertyName")?.as_str())
        .ok_or_else(|| {
            invalid(path, "discriminator must have a propertyName, and otherwise only a mapping")
        })
}

/// Require a property in every branch, as a discriminator does. Pydantic leaves
/// it optional where it has a default, and yet refuses objects without it.
fn require_property(schema: &mut Value, name: &str, path: &str) -> Result<(), ConstraintError> {
    for key in UNION_KEYS {
        if let Some(branches) = schema.get_mut(key).and_then(Value::as_array_mut) {
            return branches
                .iter_mut()
                .try_for_each(|branch| require_property(branch, name, path));
        }
    }
    let is_object = schema.get("type").is_some_and(|kind| kind == "object");
    let declared = schema.get("properties").and_then(|p| p.get(name)).is_some();
    let Some(object) = schema.as_object_mut().filter(|_| is_object && declared) else {
        return Err(invalid(
            path,
            format!("every branch must be an object that declares the discriminator '{name}'"),
        ));
    };
    let required = object
        .entry("required")
        .or_insert_with(|| Value::Array(Vec::new()));
    // validate_schema reports a list that is not an array.
    if let Some(names) = required.as_array_mut() {
        if !names.iter().any(|value| value == name) {
            names.push(name.into());
        }
    }
    Ok(())
}

const RANGE_KEYS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

/// The whole numbers an `integer` schema allows. Bounds are 64-bit, so 128-bit
/// arithmetic on values within them cannot overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntegerRange {
    min: Option<i128>,
    max: Option<i128>,
}

impl IntegerRange {
    /// The range of a schema whose bounds are valid; None without any bound.
    pub fn from_schema(schema: &Value) -> Option<Self> {
        let bound = |key| schema.get(key).and_then(Value::as_i64).map(i128::from);
        let range = Self {
            min: bound("minimum")
                .into_iter()
                .chain(bound("exclusiveMinimum").map(|value| value + 1))
                .max(),
            max: bound("maximum")
                .into_iter()
                .chain(bound("exclusiveMaximum").map(|value| value - 1))
                .min(),
        };
        (range.min.is_some() || range.max.is_some()).then_some(range)
    }

    fn is_empty(&self) -> bool {
        matches!((self.min, self.max), (Some(min), Some(max)) if min > max)
    }

    fn is_exclusive_of(&self, other: &Self) -> bool {
        let above = |low: &Self, high: &Self| {
            low.max.zip(high.min).is_some_and(|(max, min)| max < min)
        };
        above(self, other) || above(other, self)
    }

    fn contains(&self, value: i128) -> bool {
        self.min.map_or(true, |min| value >= min) && self.max.map_or(true, |max| value <= max)
    }

    /// Whether this complete JSON integer, written without a fraction or
    /// exponent, is in range.
    pub fn contains_text(&self, text: &str) -> bool {
        let (negative, digits) = split_sign(text);
        // Longer than any bound: too large to parse, and equally far outside.
        let magnitude = digits.parse().unwrap_or(i128::MAX);
        self.contains(if negative { -magnitude } else { magnitude })
    }

    /// Whether adding digits, or none, to this start of a JSON integer can
    /// still give one in range. A '-' must lead to a negative number, so it is
    /// not offered merely to write -0.
    pub fn allows_prefix(&self, text: &str) -> bool {
        let (negative, digits) = split_sign(text);
        // The allowed magnitudes of this sign, other than zero.
        let (least, most) = if negative {
            (self.max.map(|max| -max), self.min.map(|min| -min))
        } else {
            (self.min, self.max)
        };
        let least = least.unwrap_or(1).max(1);
        if digits.is_empty() {
            return most.map_or(true, |most| least <= most);
        }
        if digits == "0" {
            return self.contains(0);
        }
        let Some(most) = most else {
            return true;
        };
        // Each further digit widens what the prefix can become tenfold.
        let mut first: i128 = digits.parse().unwrap_or(i128::MAX);
        let mut width = 1;
        while first <= most {
            if first + width > least {
                return true;
            }
            first *= 10;
            width *= 10;
        }
        false
    }
}

fn split_sign(text: &str) -> (bool, &str) {
    match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text),
    }
}

/// The value of a number that `is_integer` accepts, limited to what i128 holds.
fn integer_value(number: &serde_json::Number) -> i128 {
    let text = number.to_string();
    let (negative, text) = split_sign(&text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut digits = format!("{whole}{fraction}");
    let magnitude = if digits.bytes().all(|digit| digit == b'0') {
        0
    } else {
        // An exponent too large for i64 leaves a nonzero integer past any bound.
        match exponent.parse::<i64>() {
            Err(_) => i128::MAX,
            Ok(exponent) => {
                let zeros = exponent.saturating_sub(fraction.len() as i64);
                if zeros < 0 {
                    // Integrality means that the digits cut off are all zeros.
                    digits.truncate(digits.len().saturating_sub(zeros.unsigned_abs() as usize));
                    digits.parse().unwrap_or(i128::MAX)
                } else if zeros > 40 {
                    i128::MAX
                } else {
                    digits.push_str(&"0".repeat(zeros as usize));
                    digits.parse().unwrap_or(i128::MAX)
                }
            }
        }
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassState {
    Outside,
    Start,
    AfterNegation,
    Inside,
}

/// Restrict patterns to a portable subset, with JSON Schema's search semantics.
pub fn schema_pattern(pattern: &str) -> Result<String, ConstraintError> {
    let mut normalized = String::new();
    let mut chars = pattern.chars().peekable();
    let mut class = ClassState::Outside;
    while let Some(ch) = chars.next() {
        let in_class = class != ClassState::Outside;
        match ch {
            '\\' => {
                let escaped = chars
                    .next()
                    .ok_or_else(|| invalid("pattern", "unfinished escape"))?;
                match escaped {
                    'd' => normalized.push_str("[0-9]"),
                    'D' => normalized.push_str("[^0-9]"),
                    'w' => normalized.push_str("[A-Za-z0-9_]"),
                    'W' => normalized.push_str("[^A-Za-z0-9_]"),
                    'n' | 'r' | 't' | 'f' => {
                        normalized.push('\\');
                        normalized.push(escaped);
                    }
                    c if "\\/.*+?()[]{}^$|-".contains(c) => {
                        if c != '/' {
                            normalized.push('\\');
                        }
                        normalized.push(c);
                    }
                    _ => {
                        return Err(invalid(
                            "pattern",
                            format!("unsupported escape \\{escaped}"),
                        ))
                    }
                }
                if in_class {
                    class = ClassState::Inside;
                }
            }
            '[' if in_class => {
                return Err(invalid(
                    "pattern",
                    "nested character classes are unsupported",
                ))
            }
            '[' => {
                class = ClassState::Start;
                normalized.push(ch);
            }
            '^' if class == ClassState::Start => {
                class = ClassState::AfterNegation;
                normalized.push(ch);
            }
            ']' if matches!(class, ClassState::Start | ClassState::AfterNegation) => {
                return Err(invalid(
                    "pattern",
                    "unescaped ] at start of character class is unsupported",
                ));
            }
            ']' if in_class => {
                class = ClassState::Outside;
                normalized.push(ch);
            }
            '&' | '-' | '~' if in_class && chars.peek() == Some(&ch) => {
                return Err(invalid(
                    "pattern",
                    "character class set operations are unsupported",
                ));
            }
            '(' if !in_class && chars.peek() == Some(&'?') => {
                chars.next();
                if chars.next() != Some(':') {
                    return Err(invalid(
                        "pattern",
                        "only ordinary and noncapturing groups are supported",
                    ));
                }
                normalized.push_str("(?:");
            }
            '.' if !in_class => normalized.push_str("[^\\n\\r\\u{2028}\\u{2029}]"),
            _ => {
                if in_class {
                    class = ClassState::Inside;
                }
                normalized.push(ch);
            }
        }
    }
    regex::Regex::new(&normalized)
        .map_err(|e| invalid("pattern", format!("Failed to compile regex: {e}")))?;
    Ok(normalized)
}

/// Fail closed: accepting a schema must never silently discard a validation keyword.
pub fn validate_schema(schema: &Value, path: &str) -> Result<(), ConstraintError> {
    validate_node(schema, path, &mut None)
}

/// With `patterns`, each string pattern or format is compiled whole and kept;
/// without, only its satisfiability is checked.
fn validate_node(
    schema: &Value,
    path: &str,
    patterns: &mut Option<&mut StringPatterns>,
) -> Result<(), ConstraintError> {
    let object = schema
        .as_object()
        .ok_or_else(|| invalid(path, "expected a schema object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "type"
                | "properties"
                | "required"
                | "additionalProperties"
                | "items"
                | "enum"
                | "pattern"
                | "format"
                | "minLength"
                | "maxLength"
                | "minItems"
                | "maxItems"
                | "anyOf"
                | "oneOf"
                | "minimum"
                | "maximum"
                | "exclusiveMinimum"
                | "exclusiveMaximum"
        ) && !is_annotation(key)
        {
            return Err(invalid(path, format!("unsupported keyword '{key}'")));
        }
    }
    if let Some((keyword, branches)) = union(schema) {
        if let Some(key) = object
            .keys()
            .find(|&key| key != keyword && !is_annotation(key))
        {
            return Err(invalid(path, format!("{keyword} cannot be combined with '{key}'")));
        }
        let branches = branches
            .as_array()
            .filter(|branches| !branches.is_empty())
            .ok_or_else(|| invalid(path, format!("{keyword} must be a nonempty array")))?;
        for (index, branch) in branches.iter().enumerate() {
            validate_node(branch, &format!("{path}.{keyword}[{index}]"), patterns)?;
        }
        if readings(schema) > MAX_READINGS {
            return Err(invalid(
                path,
                format!("more than {MAX_READINGS} {keyword} branches can start the same way"),
            ));
        }
        if keyword == "oneOf" {
            check_exclusive(branches, path)?;
        }
        return Ok(());
    }
    if let Some(value) = schema.get("type") {
        let types: Vec<&Value> = match value {
            Value::String(_) => vec![value],
            Value::Array(values) if !values.is_empty() => values.iter().collect(),
            _ => {
                return Err(invalid(
                    path,
                    "type must be a name or a nonempty array of names",
                ))
            }
        };
        let mut seen = HashSet::new();
        for kind in types {
            let name = kind
                .as_str()
                .ok_or_else(|| invalid(path, "type names must be strings"))?;
            if !matches!(
                name,
                "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
            ) || !seen.insert(name)
            {
                return Err(invalid(path, format!("invalid or duplicate type '{name}'")));
            }
        }
    }
    // Before the type: an integer's `int64` is best reported as an unsupported format.
    string_format(schema).map_err(|e| invalid(path, e))?;
    let types = SchemaType::types_from_value(schema);
    for (kind, keys) in [
        (
            SchemaType::Object,
            &["properties", "required", "additionalProperties"][..],
        ),
        (SchemaType::Array, &["items", "minItems", "maxItems"][..]),
        (
            SchemaType::String,
            &["pattern", "format", "minLength", "maxLength"][..],
        ),
        (SchemaType::Integer, &RANGE_KEYS[..]),
    ] {
        if keys.iter().any(|key| object.contains_key(*key)) && !types.contains(&kind) {
            return Err(invalid(
                path,
                format!("{keys:?} require an explicit {kind:?} type"),
            ));
        }
    }
    if let Some(props) = schema.get("properties") {
        let props = props
            .as_object()
            .ok_or_else(|| invalid(path, "properties must be an object"))?;
        for (name, child) in props {
            validate_node(child, &format!("{path}.properties[{name:?}]"), patterns)?;
        }
    }
    if let Some(required) = schema.get("required") {
        let required = required
            .as_array()
            .ok_or_else(|| invalid(path, "required must be an array"))?;
        let mut seen = HashSet::new();
        for name in required {
            let name = name
                .as_str()
                .ok_or_else(|| invalid(path, "required names must be strings"))?;
            if !seen.insert(name) || schema.get("properties").and_then(|p| p.get(name)).is_none() {
                return Err(invalid(
                    path,
                    "required names must be unique and declared in properties",
                ));
            }
        }
    }
    if schema
        .get("additionalProperties")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err(invalid(
            path,
            "only boolean additionalProperties is supported",
        ));
    }
    if let Some(items) = schema.get("items") {
        validate_node(items, &format!("{path}.items"), patterns)?;
    }
    for (min_key, max_key) in [("minLength", "maxLength"), ("minItems", "maxItems")] {
        for key in [min_key, max_key] {
            if schema.get(key).is_some_and(|v| v.as_u64().is_none()) {
                return Err(invalid(
                    path,
                    format!("{key} must be a nonnegative integer"),
                ));
            }
        }
        if let (Some(min), Some(max)) = (
            schema.get(min_key).and_then(Value::as_u64),
            schema.get(max_key).and_then(Value::as_u64),
        ) {
            if min > max {
                return Err(invalid(path, format!("{min_key} exceeds {max_key}")));
            }
        }
    }
    for key in RANGE_KEYS {
        let Some(bound) = schema.get(key) else {
            continue;
        };
        if types.contains(&SchemaType::Number) {
            return Err(invalid(
                path,
                format!("{key} is supported for integer, not for number"),
            ));
        }
        if bound.as_i64().is_none() {
            return Err(invalid(path, format!("{key} must be a 64-bit whole number")));
        }
    }
    if IntegerRange::from_schema(schema).is_some_and(|range| range.is_empty()) {
        return Err(invalid(path, "no whole number is within the range"));
    }
    let rule = StringRule::from_schema(schema).map_err(|e| invalid(path, e))?;
    if rule.restricts_text() {
        match patterns {
            Some(patterns) => patterns.compile(rule).map(drop),
            None => check_string_satisfiable(
                rule.format,
                &rule.pattern.unwrap_or_default(),
                rule.min_length,
                rule.max_length,
            ),
        }
        .map_err(|e| invalid(path, e))?;
    }
    if let Some(values) = schema.get("enum") {
        let values = values
            .as_array()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid(path, "enum must be a nonempty array"))?;
        if values
            .iter()
            .enumerate()
            .any(|(i, value)| values[..i].iter().any(|prior| same_value(prior, value)))
        {
            return Err(invalid(path, "enum values must be unique"));
        }
        if !values
            .iter()
            .any(|value| value_matches_schema(value, schema))
        {
            return Err(invalid(
                path,
                "enum has no value satisfying the other constraints",
            ));
        }
    }
    Ok(())
}

const UNION_KEYS: [&str; 2] = ["anyOf", "oneOf"];

/// The keyword that makes this schema a union, and its value.
fn union(schema: &Value) -> Option<(&'static str, &Value)> {
    UNION_KEYS
        .into_iter()
        .find_map(|key| Some((key, schema.get(key)?)))
}

/// The branches of a union, flattening any that are themselves unions. A schema
/// that is not a union is its own only branch.
fn alternatives(schema: &Value) -> Vec<&Value> {
    match union(schema).and_then(|(_, branches)| branches.as_array()) {
        Some(branches) => branches.iter().flat_map(alternatives).collect(),
        None => vec![schema],
    }
}

/// The kinds of value whose first bytes differ. Any integer is also a number.
const KINDS: [SchemaType; 6] = [
    SchemaType::Object,
    SchemaType::Array,
    SchemaType::String,
    SchemaType::Number,
    SchemaType::Boolean,
    SchemaType::Null,
];

/// Whether a schema that is not a union allows values of this kind.
fn allows_kind(schema: &Value, kind: &SchemaType) -> bool {
    SchemaType::types_from_value(schema).iter().any(|allowed| {
        allowed == kind
            || *allowed == SchemaType::Any
            || (*allowed == SchemaType::Integer && *kind == SchemaType::Number)
    })
}

/// The most ways the parser may have to read a start of a value at once: one for
/// each branch that a value of one kind could belong to, times those within it.
/// Enum branches are parsed as one.
fn readings(schema: &Value) -> usize {
    let (enums, typed): (Vec<&Value>, Vec<&Value>) = alternatives(schema)
        .into_iter()
        .partition(|branch| branch.get("enum").is_some());
    let within = |branch: &Value, kind: &SchemaType| match kind {
        SchemaType::Object => branch
            .get("properties")
            .and_then(Value::as_object)
            .and_then(|properties| properties.values().map(readings).max())
            .unwrap_or(1),
        SchemaType::Array => branch.get("items").map_or(1, readings),
        _ => 1,
    };
    let most = KINDS
        .iter()
        .map(|kind| {
            typed
                .iter()
                .filter(|branch| allows_kind(branch, kind))
                .map(|branch| within(branch, kind))
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0);
    most + usize::from(!enums.is_empty())
}

/// Refuse a oneOf unless its branches provably exclude each other. Output is
/// generated to match a branch, and could otherwise match a second one too.
fn check_exclusive(branches: &[Value], path: &str) -> Result<(), ConstraintError> {
    if branches.len() > MAX_EXCLUSIVE_BRANCHES {
        return Err(invalid(
            path,
            format!("oneOf has more than {MAX_EXCLUSIVE_BRANCHES} branches"),
        ));
    }
    for (index, branch) in branches.iter().enumerate() {
        for (earlier, other) in branches[..index].iter().enumerate() {
            if !exclusive(branch, other) {
                return Err(invalid(
                    path,
                    format!(
                        "oneOf branches {earlier} and {index} could both match. Give objects a required property whose fixed values differ, or use anyOf"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Whether no value can match both schemas. False if that cannot be shown.
fn exclusive(left: &Value, right: &Value) -> bool {
    if union(left).is_some() || union(right).is_some() {
        let others = alternatives(right);
        return alternatives(left)
            .into_iter()
            .all(|branch| others.iter().all(|other| exclusive(branch, other)));
    }
    for (listed, other) in [(left, right), (right, left)] {
        if let Some(values) = listed.get("enum").and_then(Value::as_array) {
            return !values
                .iter()
                .any(|value| value_matches_schema(value, listed) && value_matches_schema(value, other));
        }
    }
    KINDS
        .iter()
        .filter(|kind| allows_kind(left, kind) && allows_kind(right, kind))
        .all(|kind| match kind {
            SchemaType::Object => objects_exclusive(left, right),
            SchemaType::Array => {
                let nonempty = |schema: &Value| {
                    schema.get("minItems").and_then(Value::as_u64).is_some_and(|min| min > 0)
                };
                lengths_exclusive(left, right, "minItems", "maxItems")
                    || ((nonempty(left) || nonempty(right))
                        && left
                            .get("items")
                            .zip(right.get("items"))
                            .is_some_and(|(left, right)| exclusive(left, right)))
            }
            SchemaType::String => {
                let format = |schema| string_format(schema).ok().flatten();
                lengths_exclusive(left, right, "minLength", "maxLength")
                    || format(left)
                        .zip(format(right))
                        .is_some_and(|(left, right)| left.excludes(right))
            }
            // Only schemas whose numbers are all integers have a range.
            SchemaType::Number => IntegerRange::from_schema(left)
                .zip(IntegerRange::from_schema(right))
                .is_some_and(|(left, right)| left.is_exclusive_of(&right)),
            _ => false,
        })
}

fn lengths_exclusive(left: &Value, right: &Value, min_key: &str, max_key: &str) -> bool {
    let length = |schema: &Value, key| schema.get(key).and_then(Value::as_u64);
    [(left, right), (right, left)].into_iter().any(|(longer, shorter)| {
        length(longer, min_key)
            .zip(length(shorter, max_key))
            .is_some_and(|(min, max)| min > max)
    })
}

/// Objects exclude each other if one requires a property that the other forbids,
/// or that cannot hold a value both allow.
fn objects_exclusive(left: &Value, right: &Value) -> bool {
    fn required(schema: &Value) -> impl Iterator<Item = &str> {
        let names = schema.get("required").and_then(Value::as_array);
        names.into_iter().flatten().filter_map(Value::as_str)
    }
    let property = |schema, name| Value::get(schema, "properties")?.get(name);
    let forbids_others =
        |schema: &Value| schema.get("additionalProperties") == Some(&Value::Bool(false));
    // Each name once: comparing nested properties twice would double at every level.
    let names: HashSet<&str> = required(left).chain(required(right)).collect();
    names
        .into_iter()
        .any(|name| match (property(left, name), property(right, name)) {
            (Some(left), Some(right)) => exclusive(left, right),
            (Some(_), None) => forbids_others(right),
            (None, Some(_)) => forbids_others(left),
            (None, None) => false,
        })
}

/// The serialized enum values that satisfy the enum's sibling constraints.
fn enum_candidates(schema: &Value) -> Vec<Vec<u8>> {
    schema
        .get("enum")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|value| value_matches_schema(value, schema))
        .filter_map(|value| serde_json::to_vec(value).ok())
        .collect()
}

fn is_integer(value: &Value) -> bool {
    let Value::Number(number) = value else {
        return false;
    };
    // Decimal placement, not a floating-point conversion, determines integrality.
    let text = number.to_string();
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((&text, "0"));
    if mantissa.chars().all(|c| matches!(c, '-' | '.' | '0')) {
        return true;
    }
    let exponent = exponent.parse::<i64>().unwrap_or_else(|_| {
        if exponent.starts_with('-') {
            i64::MIN
        } else {
            i64::MAX
        }
    });
    let decimals = mantissa
        .split_once('.')
        .map_or(0, |(_, fraction)| fraction.len());
    let trailing_zeros = mantissa
        .chars()
        .rev()
        .filter(|&c| c != '.')
        .take_while(|&c| c == '0')
        .count();
    exponent >= decimals as i64 - trailing_zeros as i64
}

/// Equality as JSON Schema defines it, in which 1, 1.0, and 10e-1 are one value.
fn same_value(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => {
            left == right || decimal(left) == decimal(right)
        }
        (Value::Array(left), Value::Array(right)) => {
            left.len() == right.len() && left.iter().zip(right).all(|(l, r)| same_value(l, r))
        }
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .all(|(key, l)| right.get(key).is_some_and(|r| same_value(l, r)))
        }
        _ => left == right,
    }
}

/// A number's sign, its digits without outer zeros, and the power of ten of the
/// last one. Zero has no digits or sign.
fn decimal(number: &serde_json::Number) -> (bool, String, i128) {
    let text = number.to_string();
    let (negative, text) = split_sign(&text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let trimmed = digits.trim_end_matches('0');
    let significant = trimmed.trim_start_matches('0');
    if significant.is_empty() {
        return (false, String::new(), 0);
    }
    // An exponent beyond i64 saturates, which only makes extreme numbers equal.
    let exponent = exponent.parse::<i64>().unwrap_or(if exponent.starts_with('-') {
        i64::MIN
    } else {
        i64::MAX
    });
    let power = exponent as i128 - fraction.len() as i128 + (digits.len() - trimmed.len()) as i128;
    (negative, significant.to_string(), power)
}

/// Used for intersecting enums with their sibling constraints and checking completion.
pub fn value_matches_schema(value: &Value, schema: &Value) -> bool {
    if let Some((keyword, Value::Array(branches))) = union(schema) {
        let mut matching = branches
            .iter()
            .filter(|branch| value_matches_schema(value, branch));
        return matching.next().is_some() && (keyword == "anyOf" || matching.next().is_none());
    }
    let types = SchemaType::types_from_value(schema);
    if !types.iter().any(|kind| match kind {
        SchemaType::Any => true,
        SchemaType::Object => value.is_object(),
        SchemaType::Array => value.is_array(),
        SchemaType::String => value.is_string(),
        SchemaType::Number => value.is_number(),
        SchemaType::Integer => is_integer(value),
        SchemaType::Boolean => value.is_boolean(),
        SchemaType::Null => value.is_null(),
    }) {
        return false;
    }
    if schema
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|values| !values.iter().any(|listed| same_value(listed, value)))
    {
        return false;
    }
    if let (Some(range), Value::Number(number)) = (IntegerRange::from_schema(schema), value) {
        if !range.contains(integer_value(number)) {
            return false;
        }
    }
    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if schema
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|min| length < min)
            || schema
                .get("maxLength")
                .and_then(Value::as_u64)
                .is_some_and(|max| length > max)
        {
            return false;
        }
        if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
            if !schema_pattern(pattern)
                .ok()
                .and_then(|p| regex::Regex::new(&p).ok())
                .is_some_and(|p| p.is_match(text))
            {
                return false;
            }
        }
        if !string_format(schema).is_ok_and(|format| format.map_or(true, |f| f.allows(text))) {
            return false;
        }
    }
    if let Some(items) = value.as_array() {
        let length = items.len() as u64;
        if schema
            .get("minItems")
            .and_then(Value::as_u64)
            .is_some_and(|min| length < min)
            || schema
                .get("maxItems")
                .and_then(Value::as_u64)
                .is_some_and(|max| length > max)
        {
            return false;
        }
        if let Some(child) = schema.get("items") {
            if !items.iter().all(|item| value_matches_schema(item, child)) {
                return false;
            }
        }
    }
    if let Some(object) = value.as_object() {
        if schema
            .get("required")
            .and_then(Value::as_array)
            .is_some_and(|keys| {
                keys.iter()
                    .any(|k| !object.contains_key(k.as_str().unwrap()))
            })
        {
            return false;
        }
        for (key, item) in object {
            if let Some(child) = schema.get("properties").and_then(|p| p.get(key)) {
                if !value_matches_schema(item, child) {
                    return false;
                }
            } else if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
                return false;
            }
        }
    }
    true
}

/// the type of a JSON schema node
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaType {
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
    Null,
    Any, // when type is not specified
}

impl SchemaType {
    /// parse a schema type from a type string
    pub fn from_str(s: &str) -> Self {
        match s {
            "object" => SchemaType::Object,
            "array" => SchemaType::Array,
            "string" => SchemaType::String,
            "number" => SchemaType::Number,
            "integer" => SchemaType::Integer,
            "boolean" => SchemaType::Boolean,
            "null" => SchemaType::Null,
            _ => SchemaType::Any,
        }
    }

    /// whether a value of this type can start with this byte
    pub fn can_start(&self, byte: u8) -> bool {
        match self {
            SchemaType::String => byte == b'"',
            SchemaType::Number | SchemaType::Integer => byte.is_ascii_digit() || byte == b'-',
            SchemaType::Boolean => byte == b't' || byte == b'f',
            SchemaType::Null => byte == b'n',
            SchemaType::Object => byte == b'{',
            SchemaType::Array => byte == b'[',
            SchemaType::Any => {
                byte.is_ascii_digit()
                    || matches!(byte, b'"' | b'-' | b't' | b'f' | b'n' | b'{' | b'[')
            }
        }
    }

    /// parse a single schema type from a JSON value (legacy)
    pub fn from_value(value: &Value) -> Self {
        match value.get("type").and_then(|v| v.as_str()) {
            Some(s) => Self::from_str(s),
            _ => SchemaType::Any,
        }
    }

    /// parse potentially multiple types from a JSON value
    /// handles both "type": "string" and "type": ["string", "null"]
    pub fn types_from_value(value: &Value) -> Vec<Self> {
        match value.get("type") {
            Some(Value::String(s)) => vec![Self::from_str(s)],
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .map(Self::from_str)
                .collect(),
            _ => vec![SchemaType::Any],
        }
    }
}

/// a parsed property definition from a JSON schema
#[derive(Debug, Clone, Default)]
pub struct PropertyBlueprint {
    /// for anyOf and oneOf: the branches; nothing else applies
    pub any_of: Vec<Arc<PropertyBlueprint>>,
    /// allowed types (supports union types)
    pub schema_types: Vec<SchemaType>,
    /// for arrays: item schema
    pub items: Option<Arc<PropertyBlueprint>>,
    pub required: bool,
    /// for enums: allowed values (serialized json bytes)
    pub enum_values: Option<Vec<Vec<u8>>>,
    /// for strings: shared compiled pattern or format, its length limits and completion distances
    pub pattern: Option<Arc<StringPattern>>,
    /// for strings: min char count
    pub min_length: Option<usize>,
    /// for strings: max char count
    pub max_length: Option<usize>,
    /// for integers: the allowed values
    pub integer_range: Option<IntegerRange>,
    /// for arrays: min item count
    pub min_items: Option<usize>,
    /// for arrays: max item count
    pub max_items: Option<usize>,
    pub object_blueprint: Option<Arc<SchemaBlueprint>>,
}

impl PropertyBlueprint {
    /// create the blueprint of a union, with its enum branches as one
    fn from_alternatives(value: &Value, patterns: &mut StringPatterns) -> Self {
        let (enums, typed): (Vec<&Value>, Vec<&Value>) = alternatives(value)
            .into_iter()
            .partition(|branch| branch.get("enum").is_some());
        let mut any_of: Vec<Arc<PropertyBlueprint>> = typed
            .into_iter()
            .map(|branch| Arc::new(PropertyBlueprint::with_patterns("_branch", branch, patterns)))
            .collect();
        if !enums.is_empty() {
            any_of.push(Arc::new(PropertyBlueprint {
                enum_values: Some(enums.into_iter().flat_map(enum_candidates).collect()),
                ..Default::default()
            }));
        }
        PropertyBlueprint {
            any_of,
            ..Default::default()
        }
    }

    /// create a property blueprint from a validated JSON schema value
    pub fn from_value(name: &str, value: &Value) -> Self {
        Self::with_patterns(name, value, &mut StringPatterns::default())
    }

    /// `from_value`, sharing the patterns compiled while validating the schema
    pub fn with_patterns(_name: &str, value: &Value, patterns: &mut StringPatterns) -> Self {
        if union(value).is_some() {
            return Self::from_alternatives(value, patterns);
        }
        let schema_types = SchemaType::types_from_value(value);

        let mut properties = HashMap::new();
        // parse nested properties if any type is Object
        if schema_types.contains(&SchemaType::Object) {
            if let Some(props) = value.get("properties").and_then(|v| v.as_object()) {
                for (prop_name, prop_value) in props {
                    properties.insert(
                        prop_name.clone(),
                        PropertyBlueprint::with_patterns(prop_name, prop_value, patterns),
                    );
                }
            }
        }

        let mut required_keys = HashSet::new();
        if schema_types.contains(&SchemaType::Object) {
            if let Some(req_array) = value.get("required").and_then(|v| v.as_array()) {
                for item in req_array {
                    if let Some(name) = item.as_str() {
                        required_keys.insert(name.to_string());
                        if let Some(prop) = properties.get_mut(name) {
                            prop.required = true;
                        }
                    }
                }
            }
        }

        // parse items for arrays
        let items = if schema_types.contains(&SchemaType::Array) {
            value.get("items").map(|item_schema| {
                Arc::new(PropertyBlueprint::with_patterns("_item", item_schema, patterns))
            })
        } else {
            None
        };

        // parse enum values if present
        let enum_values = value.get("enum").map(|_| enum_candidates(value));

        // parse string constraints
        let rule = StringRule::from_schema(value).expect("validated string rule");
        let (min_length, max_length) = (rule.min_length, rule.max_length);

        // Share compilation and completion distances across candidate tokens,
        // parser clones, repeated array items and repeated references.
        let pattern = rule
            .restricts_text()
            .then(|| patterns.compile(rule).expect("validated string rule"));

        // parse array length constraints
        let min_items = value
            .get("minItems")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let max_items = value
            .get("maxItems")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let object_blueprint = if schema_types.contains(&SchemaType::Object) {
            let mut allowed_keys: Vec<String> = properties.keys().cloned().collect();
            allowed_keys.sort();
            Some(Arc::new(SchemaBlueprint {
                properties: properties.clone(),
                required: required_keys.clone(),
                allowed_keys,
            }))
        } else {
            None
        };

        PropertyBlueprint {
            any_of: Vec::new(),
            schema_types,
            items,
            required: false,
            enum_values,
            pattern,
            min_length,
            max_length,
            integer_range: IntegerRange::from_schema(value),
            min_items,
            max_items,
            object_blueprint,
        }
    }
}

/// a parsed JSON schema blueprint
///
/// this struct extracts and stores the structural information
/// from a JSON schema that is needed for constraint enforcement
#[derive(Debug, Clone)]
pub struct SchemaBlueprint {
    pub properties: HashMap<String, PropertyBlueprint>,
    pub required: HashSet<String>,
    pub allowed_keys: Vec<String>,
}

impl SchemaBlueprint {
    /// parse a JSON schema from a serde_json::Value
    pub fn from_value(schema: &Value) -> Result<Self, ConstraintError> {
        validate_schema(schema, "$")?;
        let root_type = SchemaType::from_value(schema);

        let mut properties = HashMap::new();
        let mut allowed_keys = Vec::new();

        if root_type == SchemaType::Object {
            if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
                for (name, prop_value) in props {
                    properties.insert(
                        name.clone(),
                        PropertyBlueprint::from_value(name, prop_value),
                    );
                    allowed_keys.push(name.clone());
                }
            }
        }

        // Extract required fields
        let mut required = HashSet::new();
        if let Some(req_array) = schema.get("required").and_then(|v| v.as_array()) {
            for item in req_array {
                if let Some(name) = item.as_str() {
                    required.insert(name.to_string());
                    if let Some(prop) = properties.get_mut(name) {
                        prop.required = true;
                    }
                }
            }
        }

        // Sort keys for consistent ordering
        allowed_keys.sort();

        Ok(SchemaBlueprint {
            properties,
            required,
            allowed_keys,
        })
    }

    /// get the blueprint for a specific property
    pub fn get_property(&self, name: &str) -> Option<&PropertyBlueprint> {
        self.properties.get(name)
    }

    /// check if a key is allowed
    pub fn is_key_allowed(&self, key: &str) -> bool {
        self.properties.contains_key(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_schema_blueprint_simple_object() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            }
        });

        let blueprint = SchemaBlueprint::from_value(&schema).unwrap();

        assert_eq!(blueprint.allowed_keys.len(), 2);
        assert!(blueprint.is_key_allowed("name"));
        assert!(blueprint.is_key_allowed("age"));
        assert!(!blueprint.is_key_allowed("unknown"));
    }

    #[test]
    fn test_schema_blueprint_required() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            },
            "required": ["name"]
        });

        let blueprint = SchemaBlueprint::from_value(&schema).unwrap();

        assert!(blueprint.required.contains("name"));
        assert!(!blueprint.required.contains("age"));
        assert!(blueprint.properties.get("name").unwrap().required);
        assert!(!blueprint.properties.get("age").unwrap().required);
    }

    #[test]
    fn test_schema_blueprint_nested_object() {
        let schema = json!({
            "type": "object",
            "properties": {
                "person": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"}
                    }
                }
            }
        });

        let blueprint = SchemaBlueprint::from_value(&schema).unwrap();

        let person_prop = blueprint.get_property("person").unwrap();
        assert!(person_prop.schema_types.contains(&SchemaType::Object));
        let person = person_prop.object_blueprint.as_ref().unwrap();
        assert!(person.properties.contains_key("name"));
        assert!(person.properties.contains_key("age"));
    }

    #[test]
    fn test_one_of_matches_exactly_one_branch() {
        // validate_schema refuses branches that overlap; this check does not rely on it.
        let branches = json!([
            {"type": "integer", "maximum": 5},
            {"type": "integer", "minimum": 5}
        ]);
        let one_of = json!({ "oneOf": branches });
        let any_of = json!({ "anyOf": branches });
        for (value, one, any) in [
            (json!(4), true, true),
            (json!(5), false, true),
            (json!(6), true, true),
            (json!("5"), false, false),
        ] {
            assert_eq!(value_matches_schema(&value, &one_of), one, "{value}");
            assert_eq!(value_matches_schema(&value, &any_of), any, "{value}");
        }
    }

    #[test]
    fn test_format_must_be_supported_and_describe_a_string() {
        let supported = "supported formats are date, time, date-time, duration, email, hostname, ipv4, ipv6, uuid";
        for (schema, message) in [
            (json!({"type": "string", "format": "uri"}), "unsupported format 'uri'; "),
            (json!({"type": "string", "format": "uri"}), supported),
            (json!({"type": "string", "format": "uuid4"}), supported),
            (json!({"type": "string", "format": "Date"}), supported),
            (json!({"type": "string", "format": ""}), supported),
            (json!({"type": "integer", "format": "int64"}), "unsupported format 'int64'; "),
            (json!({"type": "string", "format": null}), "format must be a string"),
            (json!({"type": "string", "format": ["date"]}), "format must be a string"),
            (json!({"type": "integer", "format": "date"}), "require an explicit String type"),
            (json!({"format": "date"}), "require an explicit String type"),
            (json!({"anyOf": [{"type": "null"}], "format": "date"}), "anyOf cannot be combined with 'format'"),
            (
                json!({"type": "array", "items": {"type": "string", "format": "binary"}}),
                "$.items: unsupported format 'binary'",
            ),
        ] {
            let error = prepare_schema(&schema).unwrap_err().to_string();
            assert!(error.contains(message), "{schema}: {error}");
        }
    }

    #[test]
    fn test_format_combines_with_lengths_and_patterns() {
        for (schema, reason) in [
            (json!({"type": ["string", "null"], "format": "date"}), None),
            (json!({"type": "string", "format": "date", "minLength": 10, "maxLength": 10}), None),
            (json!({"type": "string", "format": "hostname", "minLength": 253}), None),
            (json!({"type": "string", "format": "date", "pattern": "^20"}), None),
            (json!({"type": "string", "format": "date", "pattern": ""}), None),
            (json!({"type": "string", "format": "ipv4", "pattern": "^10\\.", "maxLength": 8}), None),
            (
                json!({"type": "string", "format": "date", "maxLength": 9}),
                Some("format 'date' needs at least 10 characters, more than maxLength"),
            ),
            (
                json!({"type": "string", "format": "uuid", "minLength": 37}),
                Some("format 'uuid' cannot match a string within minLength and maxLength"),
            ),
            (
                json!({"type": "string", "format": "hostname", "minLength": 254}),
                Some("format 'hostname' cannot match a string within minLength and maxLength"),
            ),
            (
                // A full time has an offset, which this pattern leaves no room for.
                json!({"type": "string", "format": "time", "pattern": "^\\d\\d:\\d\\d:\\d\\d$"}),
                Some("pattern with format 'time' can never match"),
            ),
            (
                json!({"type": "string", "format": "ipv4", "pattern": "^255\\.", "maxLength": 8}),
                Some("pattern with format 'ipv4' needs at least 9 characters, more than maxLength"),
            ),
            (json!({"type": "string", "format": "date", "pattern": "("}), Some("Failed to compile regex")),
        ] {
            let error = prepare_schema(&schema).err().map(|error| error.to_string());
            match reason {
                None => assert_eq!(error, None, "{schema}"),
                Some(reason) => assert!(error.as_ref().is_some_and(|e| e.contains(reason)), "{schema}: {error:?}"),
            }
        }
    }

    #[test]
    fn test_values_are_checked_against_the_standard_format() {
        let schema = json!({"type": ["string", "integer"], "format": "email", "enum": ["a@localhost", "a", 5]});
        for (value, expected) in [(json!("a@localhost"), true), (json!("a"), false), (json!(5), true)] {
            assert_eq!(value_matches_schema(&value, &schema), expected, "{value}");
        }
        let error = prepare_schema(&json!({"type": "string", "format": "date", "const": "2023-02-29"}));
        assert!(error.unwrap_err().to_string().contains("enum has no value satisfying"));
        // An unchecked schema's unknown format allows nothing.
        assert!(!value_matches_schema(&json!("a"), &json!({"type": "string", "format": "uri"})));
    }

    #[test]
    fn test_one_of_branches_can_differ_by_format() {
        let format = |name: &str| json!({"type": "string", "format": name});
        for (left, right, excluded) in [
            (format("date"), format("date-time"), true),
            (format("date"), format("date"), false),
            (format("hostname"), format("ipv6"), true),
            (format("hostname"), format("ipv4"), false),
            (format("date"), json!({"type": "string"}), false),
            (format("date"), json!({"type": "string", "pattern": "^x$"}), false),
            (format("date"), json!({"const": "unknown"}), true),
            (format("date"), json!({"const": "2024-01-01"}), false),
            // Never generated for the format, but valid, so it matches both.
            (format("email"), json!({"const": "a@localhost"}), false),
        ] {
            for branches in [json!([left, right]), json!([right, left])] {
                let verdict = prepare_schema(&json!({ "oneOf": branches }));
                assert_eq!(verdict.is_ok(), excluded, "{branches}");
            }
        }
    }

    #[test]
    fn test_schema_pattern_character_class_edges() {
        // `(?` inside a character class is literal characters, not a group opener.
        for pattern in ["^[(?]+$", "^[^(?]+$", "^[a(?=)]+$", "^[(?:]+$"] {
            let normalized = schema_pattern(pattern).unwrap_or_else(|e| panic!("{pattern}: {e}"));
            assert_eq!(normalized, pattern);
        }
        // A group modifier outside a class after a class containing `(?` is still rejected.
        let err = schema_pattern("[(?:](?i)a").unwrap_err().to_string();
        assert!(err.contains("noncapturing groups are supported"), "{err}");

        // Unescaped leading `]` disagrees between ECMA-262 (empty class) and Rust regex.
        for pattern in ["[]", "[^]", "[]a]", "[^]a]", "[].]", "[]a-z&&[^x]]"] {
            let err = schema_pattern(pattern)
                .err()
                .unwrap_or_else(|| panic!("{pattern} should be rejected"))
                .to_string();
            assert!(err.contains("start of character class"), "{pattern}: {err}");
        }

        // Escaped `\]` at class start, negated caret, and leading hyphen stay portable.
        for (pattern, matches, rejects) in [
            (r"^[\]a]$", vec!["]", "a"], vec!["b", ""]),
            (r"^[^\]a]$", vec!["b", "["], vec!["]", "a"]),
            ("^[^^]$", vec!["a"], vec!["^"]),
            ("^[-a]$", vec!["-", "a"], vec!["b"]),
        ] {
            let normalized = schema_pattern(pattern).unwrap_or_else(|e| panic!("{pattern}: {e}"));
            let re = regex::Regex::new(&normalized).unwrap();
            for text in matches {
                assert!(re.is_match(text), "{pattern} should match {text:?}");
            }
            for text in rejects {
                assert!(!re.is_match(text), "{pattern} should reject {text:?}");
            }
        }
    }

    #[test]
    fn test_const_and_enum_compare_numbers_by_value() {
        for raw in [
            r#"{"const": 1, "enum": [1.0, 2]}"#,
            r#"{"const": 1.0, "enum": [1, 2]}"#,
            r#"{"const": 0, "enum": [-0.0, 1]}"#,
            r#"{"const": 10, "enum": [1e1, 20]}"#,
            r#"{"const": {"a": 1}, "enum": [{"a": 1.0}, {"a": 2}]}"#,
            r#"{"enum": [1, "1", true]}"#,
        ] {
            let schema: Value = serde_json::from_str(raw).unwrap();
            prepare_schema(&schema).unwrap_or_else(|e| panic!("{raw}: {e}"));
        }

        let missing: Value = serde_json::from_str(r#"{"const": 1, "enum": [2, 3]}"#).unwrap();
        let err = prepare_schema(&missing).unwrap_err().to_string();
        assert!(err.contains("const is not one of the enum values"), "{err}");

        for raw in [
            r#"{"enum": [1, 1.0]}"#,
            r#"{"enum": [0, -0.0]}"#,
            r#"{"enum": [10, 1e1]}"#,
            r#"{"enum": [[1], [1.0]]}"#,
            r#"{"enum": [{"a": 1}, {"a": 1.0}]}"#,
        ] {
            let schema: Value = serde_json::from_str(raw).unwrap();
            let err = prepare_schema(&schema)
                .err()
                .unwrap_or_else(|| panic!("{raw} should fail uniqueness"))
                .to_string();
            assert!(err.contains("enum values must be unique"), "{raw}: {err}");
        }
    }
}
