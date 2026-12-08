//! Pure-Rust grammar constraint engine shared by Onyx backends.

pub mod constraint;
pub mod grammar;
pub mod json_engine;
pub mod regex_engine;
pub mod schema;

pub use constraint::{ConstraintEngine, ConstraintError, ScanKey};
pub use grammar::{GrammarConstraint, DEFAULT_SCAN_CACHE_ENTRIES};
pub use json_engine::JsonEngine;
pub use regex_engine::RegexEngine;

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
pub fn validate_json_output(schema: &str, output: &str) -> Result<String, String> {
    let schema = parse_schema(schema)?;
    let value = serde_json::from_str(output).map_err(|error| {
        format!("JSON generation did not produce a complete valid document: {error}")
    })?;
    if !schema::value_matches_schema(&value, &schema) {
        return Err("Generated JSON does not satisfy the requested schema".to_string());
    }
    // Preserve exact numeric values when the API requests compact JSON.
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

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
