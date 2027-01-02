//! Pure-Rust grammar constraint engine shared by Onyx backends.

pub mod constraint;
pub mod formats;
pub mod grammar;
pub mod json_engine;
pub mod regex_engine;
pub mod schema;

pub use constraint::{ConstraintEngine, ConstraintError, ScanKey};
pub use grammar::{CompiledGrammar, GrammarConstraint, TokenVocabulary, DEFAULT_SCAN_CACHE_ENTRIES};
pub use json_engine::{CompiledJsonSchema, JsonEngine};
pub use regex_engine::{CompiledRegex, RegexEngine};

/// Parse, resolve, and validate a JSON Schema string.
pub fn parse_schema(schema: &str) -> Result<serde_json::Value, String> {
    let value = serde_json::from_str(schema).map_err(|error| error.to_string())?;
    schema::prepare_schema(&value).map_err(|error| error.to_string())
}

/// Validate a JSON Schema string against the supported schema subset.
pub fn validate_json_schema(schema: &str) -> Result<(), String> {
    parse_schema(schema).map(drop)
}

/// Validate that a JSON output string is valid JSON matching the schema, returning compact JSON.
/// An invalid schema is an error, as in `validate_json_schema`.
pub fn validate_json_output(schema: &str, output: &str) -> Result<String, String> {
    match_json_output(&parse_schema(schema)?, output)
}

/// `validate_json_output` for a schema already accepted by `validate_json_schema`
/// or a JSON schema compilation. Only references are resolved: the schema
/// checks would rebuild pattern DFAs, while matching uses ordinary regexes.
/// Unchecked, an unsupported keyword would be ignored rather than rejected.
pub fn validate_json_output_trusted(schema: &str, output: &str) -> Result<String, String> {
    let value = serde_json::from_str(schema).map_err(|error| error.to_string())?;
    let schema = schema::resolve_schema(&value).map_err(|error| error.to_string())?;
    match_json_output(&schema, output)
}

fn match_json_output(schema: &serde_json::Value, output: &str) -> Result<String, String> {
    let value = serde_json::from_str(output).map_err(|error| {
        format!("JSON generation did not produce a complete valid document: {error}")
    })?;
    if !schema::value_matches_schema(&value, schema) {
        return Err("Generated JSON does not satisfy the requested schema".to_string());
    }
    // Preserve exact numeric values when the API requests compact JSON.
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regex_engine::{check_string_satisfiable, dfa_builds, StringPattern};

    /// The work's result and the DFAs it determinized on this thread.
    fn counting_builds<T>(work: impl FnOnce() -> T) -> (T, usize) {
        let before = dfa_builds();
        let value = work();
        (value, dfa_builds() - before)
    }

    // Three references inline one pattern; a fourth use differs in its limits.
    const REPEATED_PATTERNS: &str = r##"{
        "type": "object",
        "properties": {
            "home": {"$ref": "#/$defs/Zip"},
            "work": {"$ref": "#/$defs/Zip"},
            "codes": {"type": "array", "items": {"$ref": "#/$defs/Zip"}},
            "short": {"type": "string", "pattern": "^[0-9]+$", "maxLength": 3}
        },
        "required": ["home"],
        "$defs": {"Zip": {"type": "string", "pattern": "^[0-9]+$"}}
    }"##;

    fn vocabulary() -> Vec<Vec<u8>> {
        [&b"{"[..], b"}", b"\"", b":", b",", b"1", b"home", b"x"]
            .iter()
            .map(|token| token.to_vec())
            .collect()
    }

    #[test]
    fn json_schema_compilation_builds_each_distinct_pattern_once() {
        // Validation and the blueprint used to compile every occurrence twice: 8.
        let (engine, builds) = counting_builds(|| JsonEngine::new(vocabulary(), REPEATED_PATTERNS));
        engine.unwrap();
        assert_eq!(builds, 2);
    }

    #[test]
    fn compiled_grammars_install_without_recompiling() {
        let (grammar, builds) = counting_builds(|| CompiledGrammar::json_schema(REPEATED_PATTERNS));
        let grammar = grammar.unwrap();
        assert_eq!(builds, 2);
        let (regex, builds) = counting_builds(|| CompiledGrammar::regex("1+"));
        let regex = regex.unwrap();
        assert_eq!(builds, 1);

        let ((), builds) = counting_builds(|| {
            for _ in 0..2 {
                let mut constraint = GrammarConstraint::new(vocabulary()).unwrap();
                constraint.install(&grammar);
                let state = constraint.init_state().unwrap();
                assert_eq!(constraint.get_valid_token_ids(state).unwrap(), vec![0]);
                constraint.install(&regex);
                let state = constraint.init_state().unwrap();
                assert_eq!(constraint.get_valid_token_ids(state).unwrap(), vec![5]);
            }
        });
        assert_eq!(builds, 0);

        // Compiling in place is compilation plus installation.
        let mut constraint = GrammarConstraint::new(vocabulary()).unwrap();
        let (compiled, builds) = counting_builds(|| constraint.compile_regex("1+"));
        compiled.unwrap();
        assert_eq!(builds, 1);
    }

    #[test]
    fn trusted_output_validation_builds_no_dfa() {
        let documents = [
            r#"{"home":"12","codes":["3"],"short":"456"}"#,
            r#"{"home":"12","short":"4567"}"#,
            r#"{"home":"1x"}"#,
            r#"{"work":"1"}"#,
            r#"{"home":"#,
        ];
        for document in documents {
            let (trusted, builds) =
                counting_builds(|| validate_json_output_trusted(REPEATED_PATTERNS, document));
            assert_eq!(builds, 0, "{document}");
            assert_eq!(trusted, validate_json_output(REPEATED_PATTERNS, document), "{document}");
        }
        assert!(validate_json_output_trusted(REPEATED_PATTERNS, documents[0]).is_ok());
        // Direct callers keep full validation, which rejects an unsatisfiable schema.
        let unsatisfiable = r#"{"type":"string","pattern":"^[0-9]{5}$","maxLength":3}"#;
        let (rejected, builds) = counting_builds(|| validate_json_output(unsatisfiable, r#""123""#));
        assert!(rejected.unwrap_err().contains("more than maxLength"));
        assert_eq!(builds, 1);
    }

    #[test]
    fn compiled_patterns_reject_exactly_as_the_satisfiability_check() {
        let mut verdicts = Vec::new();
        for (pattern, min_length, max_length) in [
            ("^[0-9]{5}$", None, Some(3)),
            ("^[0-9]{5}$", Some(6), None),
            ("^[0-9]{5}$", Some(5), Some(5)),
            ("^(A|BBBB)$", Some(2), Some(3)),
            ("^(A|BBBB)$", Some(2), None),
            ("é{2}", None, Some(2)),
            ("é{3}", None, Some(2)),
            ("a$b", None, None),
            ("^ab", None, None),
            ("x", Some(0), Some(0)),
        ] {
            let normalized = schema::schema_pattern(pattern).unwrap();
            let checked = check_string_satisfiable(None, &normalized, min_length, max_length);
            let (compiled, builds) = counting_builds(|| {
                StringPattern::compile(None, &normalized, min_length, max_length).map(drop)
            });
            assert_eq!(compiled, checked, "{pattern} {min_length:?} {max_length:?}");
            assert_eq!(builds, 1, "{pattern}");
            verdicts.push(checked);
            let mut schema = serde_json::json!({
                "type": "string",
                "pattern": pattern,
                "minLength": min_length,
                "maxLength": max_length,
            });
            schema.as_object_mut().unwrap().retain(|_, value| !value.is_null());
            // HTTP requests now report the compiled grammar's error, not validation's.
            let schema = schema.to_string();
            assert_eq!(
                CompiledGrammar::json_schema(&schema).err().map(|error| error.to_string()),
                validate_json_schema(&schema).err(),
                "{schema}"
            );
        }
        assert!(verdicts.iter().any(Result::is_ok));
        for reason in ["can never match", "within minLength", "more than maxLength"] {
            let rejected = |verdict: &Result<(), String>| verdict.as_ref().is_err_and(|e| e.contains(reason));
            assert!(verdicts.iter().any(rejected), "{reason}");
        }
    }

    #[test]
    fn formats_are_compiled_once_for_all_schemas() {
        let schema = r#"{"type":"array","items":{"type":"string","format":"email","maxLength":9}}"#;
        CompiledGrammar::json_schema(schema).unwrap();
        let (again, builds) = counting_builds(|| CompiledGrammar::json_schema(schema).map(drop));
        again.unwrap();
        assert_eq!(builds, 0);
        for (output, valid) in [(r#"["a@b.co"]"#, true), (r#"["a@b.co","a@b"]"#, true), (r#"["ab.co"]"#, false)] {
            let (trusted, builds) = counting_builds(|| validate_json_output_trusted(schema, output));
            assert_eq!(builds, 0, "{output}");
            assert_eq!(trusted.is_ok(), valid, "{output}");
            assert_eq!(trusted, validate_json_output(schema, output), "{output}");
        }
    }

    #[test]
    fn compiled_formats_reject_exactly_as_the_satisfiability_check() {
        for (rule, accepted) in [
            (r#""format":"date""#, true),
            (r#""format":"date","maxLength":9"#, false),
            (r#""format":"date","minLength":11"#, false),
            (r#""format":"date","pattern":"^2""#, true),
            (r#""format":"date","pattern":"^x""#, false),
            (r#""format":"ipv6","pattern":"^1","maxLength":2"#, false),
            (r#""format":"ipv6","pattern":"^1","minLength":4,"maxLength":4"#, true),
        ] {
            let schema = format!(r#"{{"type":"string",{rule}}}"#);
            let compiled = CompiledGrammar::json_schema(&schema).err().map(|error| error.to_string());
            assert_eq!(compiled, validate_json_schema(&schema).err(), "{schema}");
            assert_eq!(compiled.is_none(), accepted, "{schema}");
        }
    }

    #[test]
    fn validate_json_schema_accepts_valid_and_rejects_invalid() {
        assert!(validate_json_schema(r#"{"type":"integer","minimum":0}"#).is_ok());
        assert!(validate_json_schema(r#"{"type":"string","pattern":"("}"#).is_err());
        assert!(validate_json_schema("{").is_err());
    }

    #[test]
    fn validate_json_output_compacts_valid_and_rejects_mismatch() {
        let schema = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}"#;
        assert_eq!(
            validate_json_output(schema, "{ \"n\": 123456789012345678901234567890 }").unwrap(),
            r#"{"n":123456789012345678901234567890}"#
        );
        assert!(validate_json_output(schema, r#"{"n":"oops"}"#).is_err());
        assert!(validate_json_output(schema, r#"{"n":"#).is_err());
    }
}
