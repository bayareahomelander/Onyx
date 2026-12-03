//! JSON schema parsing and blueprint extraction
//!
//! this module parses raw JSON schema definitions and extracts
//! the structural information needed for constraint enforcement.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::constraint::ConstraintError;
use crate::regex_engine::StringPattern;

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
/// names, and each `const` a one-value `enum`. Annotations and the dialect are
/// dropped; every other keyword is kept for `validate_schema` to check.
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
                ("anyOf", Value::Array(branches)) => {
                    let mut alternatives = Vec::with_capacity(branches.len());
                    for (index, branch) in branches.iter().enumerate() {
                        let path = format!("{path}.anyOf[{index}]");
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
                Some(values) => values.as_array().is_some_and(|v| v.contains(constant)),
            };
            if !listed {
                return Err(invalid(path, "const is not one of the enum values"));
            }
            resolved.insert("enum".into(), Value::Array(vec![constant.clone()]));
        }
        Ok(Value::Object(resolved))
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

/// Restrict patterns to a portable subset, with JSON Schema's search semantics.
pub fn schema_pattern(pattern: &str) -> Result<String, ConstraintError> {
    let mut normalized = String::new();
    let mut chars = pattern.chars().peekable();
    let mut in_class = false;
    while let Some(ch) = chars.next() {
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
            }
            '[' if in_class => {
                return Err(invalid(
                    "pattern",
                    "nested character classes are unsupported",
                ))
            }
            '[' => {
                in_class = true;
                normalized.push(ch);
            }
            ']' => {
                in_class = false;
                normalized.push(ch);
            }
            '&' | '-' | '~' if in_class && chars.peek() == Some(&ch) => {
                return Err(invalid(
                    "pattern",
                    "character class set operations are unsupported",
                ));
            }
            '(' if chars.peek() == Some(&'?') => {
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
            _ => normalized.push(ch),
        }
    }
    regex::Regex::new(&normalized).map_err(|e| invalid("pattern", e))?;
    Ok(normalized)
}

/// Fail closed: accepting a schema must never silently discard a validation keyword.
pub fn validate_schema(schema: &Value, path: &str) -> Result<(), ConstraintError> {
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
                | "minLength"
                | "maxLength"
                | "minItems"
                | "maxItems"
                | "anyOf"
                | "minimum"
                | "maximum"
                | "exclusiveMinimum"
                | "exclusiveMaximum"
        ) && !is_annotation(key)
        {
            return Err(invalid(path, format!("unsupported keyword '{key}'")));
        }
    }
    if let Some(branches) = schema.get("anyOf") {
        if let Some(key) = object
            .keys()
            .find(|&key| key != "anyOf" && !is_annotation(key))
        {
            return Err(invalid(path, format!("anyOf cannot be combined with '{key}'")));
        }
        let branches = branches
            .as_array()
            .filter(|branches| !branches.is_empty())
            .ok_or_else(|| invalid(path, "anyOf must be a nonempty array"))?;
        for (index, branch) in branches.iter().enumerate() {
            validate_schema(branch, &format!("{path}.anyOf[{index}]"))?;
        }
        return check_alternatives(schema, path);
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
    let types = SchemaType::types_from_value(schema);
    for (kind, keys) in [
        (
            SchemaType::Object,
            &["properties", "required", "additionalProperties"][..],
        ),
        (SchemaType::Array, &["items", "minItems", "maxItems"][..]),
        (
            SchemaType::String,
            &["pattern", "minLength", "maxLength"][..],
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
            validate_schema(child, &format!("{path}.properties[{name:?}]"))?;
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
        validate_schema(items, &format!("{path}.items"))?;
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
    if let Some(pattern) = schema.get("pattern") {
        let pattern = pattern
            .as_str()
            .ok_or_else(|| invalid(path, "pattern must be a string"))?;
        let normalized = schema_pattern(pattern).map_err(|e| invalid(path, e))?;
        let length = |key| schema.get(key).and_then(Value::as_u64).map(|n| n as usize);
        crate::regex_engine::check_pattern_satisfiable(
            &normalized,
            length("minLength"),
            length("maxLength"),
        )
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
            .any(|(i, value)| values[..i].contains(value))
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

/// The branches of an `anyOf`, flattening an `anyOf` that is itself a branch.
fn alternatives(schema: &Value) -> Vec<&Value> {
    match schema.get("anyOf").and_then(Value::as_array) {
        Some(branches) => branches.iter().flat_map(alternatives).collect(),
        None => vec![schema],
    }
}

/// Whether a value of this schema, which is neither an enum nor an anyOf, can
/// start with this byte.
fn can_start(schema: &Value, byte: u8) -> bool {
    let range = IntegerRange::from_schema(schema);
    SchemaType::types_from_value(schema).iter().any(|kind| {
        kind.can_start(byte)
            && (*kind != SchemaType::Integer
                || range.map_or(true, |range| {
                    range.allows_prefix((byte as char).encode_utf8(&mut [0; 4]))
                }))
    })
}

/// The parser follows one branch, chosen by a value's first byte, so no byte may
/// start values of two branches that need different rules from there on. Enum
/// branches are parsed as one, and literals carry no rules. Numbers may overlap
/// if a branch without a range covers them; it is tried first.
fn check_alternatives(schema: &Value, path: &str) -> Result<(), ConstraintError> {
    let (enums, typed): (Vec<&Value>, Vec<&Value>) = alternatives(schema)
        .into_iter()
        .partition(|branch| branch.get("enum").is_some());
    let enum_bytes: HashSet<u8> = enums
        .iter()
        .flat_map(|branch| enum_candidates(branch))
        .filter_map(|value| value.first().copied())
        .collect();
    for byte in 0..=u8::MAX {
        let claims: Vec<&Value> = typed
            .iter()
            .copied()
            .filter(|branch| can_start(branch, byte))
            .collect();
        let ambiguous = match byte {
            b'"' | b'{' | b'[' => claims.len() > 1,
            b'-' | b'0'..=b'9' => {
                claims.len() > 1
                    && claims
                        .iter()
                        .all(|branch| IntegerRange::from_schema(branch).is_some())
            }
            _ => false,
        };
        if ambiguous || (!claims.is_empty() && enum_bytes.contains(&byte)) {
            return Err(invalid(
                path,
                format!(
                    "anyOf branches must differ in their first character, but more than one can start with '{}'",
                    byte as char
                ),
            ));
        }
    }
    Ok(())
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

/// Used for intersecting enums with their sibling constraints and checking completion.
pub fn value_matches_schema(value: &Value, schema: &Value) -> bool {
    if let Some(branches) = schema.get("anyOf").and_then(Value::as_array) {
        return branches
            .iter()
            .any(|branch| value_matches_schema(value, branch));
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
        .is_some_and(|values| !values.contains(value))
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
    /// for anyOf: the branches, in the order to try them; nothing else applies
    pub any_of: Vec<Arc<PropertyBlueprint>>,
    /// allowed types (supports union types)
    pub schema_types: Vec<SchemaType>,
    /// for arrays: item schema
    pub items: Option<Arc<PropertyBlueprint>>,
    pub required: bool,
    /// for enums: allowed values (serialized json bytes)
    pub enum_values: Option<Vec<Vec<u8>>>,
    /// for strings: shared compiled pattern, its length limits and completion distances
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
    /// create the blueprint of an anyOf that check_alternatives accepted
    fn from_alternatives(value: &Value) -> Self {
        let (enums, mut typed): (Vec<&Value>, Vec<&Value>) = alternatives(value)
            .into_iter()
            .partition(|branch| branch.get("enum").is_some());
        // a digit must open the branch that allows the most numbers: one with
        // fractions if there is one, and any other before one with a range
        typed.sort_by_key(|branch| {
            let fractions = SchemaType::types_from_value(branch)
                .iter()
                .any(|kind| matches!(kind, SchemaType::Number | SchemaType::Any));
            (!fractions, IntegerRange::from_schema(branch).is_some())
        });
        let mut any_of: Vec<Arc<PropertyBlueprint>> = typed
            .into_iter()
            .map(|branch| Arc::new(PropertyBlueprint::from_value("_branch", branch)))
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

    /// create a property blueprint from a JSON schema value
    pub fn from_value(_name: &str, value: &Value) -> Self {
        if value.get("anyOf").is_some() {
            return Self::from_alternatives(value);
        }
        let schema_types = SchemaType::types_from_value(value);

        let mut properties = HashMap::new();
        // parse nested properties if any type is Object
        if schema_types.contains(&SchemaType::Object) {
            if let Some(props) = value.get("properties").and_then(|v| v.as_object()) {
                for (prop_name, prop_value) in props {
                    properties.insert(
                        prop_name.clone(),
                        PropertyBlueprint::from_value(prop_name, prop_value),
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
            value
                .get("items")
                .map(|item_schema| Arc::new(PropertyBlueprint::from_value("_item", item_schema)))
        } else {
            None
        };

        // parse enum values if present
        let enum_values = value.get("enum").map(|_| enum_candidates(value));

        // parse string length constraints
        let min_length = value
            .get("minLength")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let max_length = value
            .get("maxLength")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        // Share compilation and completion distances across candidate tokens,
        // parser clones and repeated array items.
        let pattern = value.get("pattern").and_then(Value::as_str).map(|pattern| {
            let normalized = schema_pattern(pattern).expect("validated pattern");
            Arc::new(StringPattern::new(&normalized, min_length, max_length))
        });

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
}
