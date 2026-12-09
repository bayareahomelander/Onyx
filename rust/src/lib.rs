//! Onyx Rust backend (Apple Silicon / MLX PyO3 wrapper).
//!
//! Thin PyO3 binding over the shared `onyx-grammar` core crate, plus
//! legacy utility exports kept for `onyx/__init__.py` compatibility.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use regex::Regex;

use onyx_grammar::{
    ConstraintError, GrammarConstraint as CoreGrammarConstraint, DEFAULT_SCAN_CACHE_ENTRIES,
};

fn constraint_error_to_value_error(error: ConstraintError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(module = "onyx._rust")]
pub struct GrammarConstraint {
    inner: CoreGrammarConstraint,
    pattern: Option<String>,
    engine_type: Option<&'static str>,
}

#[pymethods]
impl GrammarConstraint {
    #[new]
    #[pyo3(signature = (vocabulary, scan_cache_entries = DEFAULT_SCAN_CACHE_ENTRIES))]
    fn new(vocabulary: Vec<Vec<u8>>, scan_cache_entries: usize) -> PyResult<Self> {
        let inner = CoreGrammarConstraint::with_scan_cache(vocabulary, scan_cache_entries)
            .map_err(constraint_error_to_value_error)?;
        Ok(Self {
            inner,
            pattern: None,
            engine_type: None,
        })
    }

    // Heavy methods release the GIL around the borrowed engine and arguments.
    fn compile_regex(&mut self, py: Python<'_>, pattern: &str) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.compile_regex(pattern))
            .map_err(constraint_error_to_value_error)?;
        self.pattern = Some(pattern.to_string());
        self.engine_type = Some("regex");
        Ok(())
    }

    fn compile_json_schema(&mut self, py: Python<'_>, schema: &str) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.compile_json_schema(schema))
            .map_err(constraint_error_to_value_error)?;
        self.pattern = Some(schema.to_string());
        self.engine_type = Some("json_schema");
        Ok(())
    }

    fn init_state(&mut self) -> PyResult<u32> {
        self.inner
            .init_state()
            .map_err(constraint_error_to_value_error)
    }

    fn advance_state(&mut self, state: u32, token_id: usize) -> PyResult<u32> {
        self.inner
            .advance_state(state, token_id)
            .map_err(constraint_error_to_value_error)
    }

    fn get_valid_token_ids(&mut self, py: Python<'_>, state: u32) -> PyResult<Vec<usize>> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.get_valid_token_ids(state))
            .map_err(constraint_error_to_value_error)
    }

    /// (id, count) of the state's valid tokens; equal ids mean equal sets.
    fn scan_valid_tokens(&mut self, py: Python<'_>, state: u32) -> PyResult<(u64, usize)> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.scan_valid_tokens(state))
            .map_err(constraint_error_to_value_error)
    }

    /// One byte per vocabulary token, 1 where the token is not selectable.
    fn blocked_token_mask<'py>(
        &mut self,
        py: Python<'py>,
        state: u32,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let inner = &mut self.inner;
        let mask = py
            .allow_threads(|| inner.blocked_token_mask(state))
            .map_err(constraint_error_to_value_error)?;
        Ok(PyByteArray::new_bound(py, &mask))
    }

    fn is_match_state(&self, state: u32) -> PyResult<bool> {
        self.inner
            .is_match_state(state)
            .map_err(constraint_error_to_value_error)
    }

    fn is_dead_state(&self, state: u32) -> PyResult<bool> {
        self.inner
            .is_dead_state(state)
            .map_err(constraint_error_to_value_error)
    }

    fn reset(&mut self) -> PyResult<()> {
        self.inner.reset().map_err(constraint_error_to_value_error)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn release_state(&mut self, state: u32) -> PyResult<()> {
        self.inner
            .release_state(state)
            .map_err(constraint_error_to_value_error)
    }

    fn release_states(&mut self, states: Vec<u32>) -> PyResult<()> {
        self.inner
            .release_states(states)
            .map_err(constraint_error_to_value_error)
    }

    fn __repr__(&self) -> String {
        match (&self.pattern, self.engine_type) {
            (Some(pattern), Some(engine_type)) => {
                let display = if pattern.chars().count() > 50 {
                    let prefix: String = pattern.chars().take(50).collect();
                    format!("{prefix}...")
                } else {
                    pattern.clone()
                };
                format!(
                    "GrammarConstraint(vocab_size={}, type='{}', pattern='{}')",
                    self.inner.vocab_size(),
                    engine_type,
                    display
                )
            }
            _ => format!(
                "GrammarConstraint(vocab_size={}, pattern=None)",
                self.inner.vocab_size()
            ),
        }
    }
}

#[pyfunction]
fn validate_json_schema(py: Python<'_>, schema: &str) -> PyResult<()> {
    py.allow_threads(|| onyx_grammar::validate_json_schema(schema))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn validate_json_output(py: Python<'_>, schema: &str, output: &str) -> PyResult<String> {
    py.allow_threads(|| onyx_grammar::validate_json_output(schema, output))
        .map_err(PyValueError::new_err)
}

/// Pre-compiled regex validator retained for legacy `onyx.__init__` / FFI benchmark compatibility.
#[pyclass(module = "onyx._rust")]
pub struct RegexValidator {
    pattern: Regex,
    pattern_str: String,
}

#[pymethods]
impl RegexValidator {
    #[new]
    fn new(pattern: &str) -> PyResult<Self> {
        let compiled = Regex::new(pattern)
            .map_err(|e| PyValueError::new_err(format!("Invalid regex pattern: {}", e)))?;

        Ok(RegexValidator {
            pattern: compiled,
            pattern_str: pattern.to_string(),
        })
    }

    fn validate(&self, text: &str) -> bool {
        self.pattern.is_match(text)
    }

    fn pattern(&self) -> &str {
        &self.pattern_str
    }

    fn __repr__(&self) -> String {
        format!("RegexValidator(pattern='{}')", self.pattern_str)
    }
}

/// Returns a greeting message to verify the Rust extension is working.
#[pyfunction]
fn hello() -> PyResult<String> {
    Ok("Hello from Onyx Rust backend! Grammar engine ready.".to_string())
}

/// Returns version information about the Rust backend.
#[pyfunction]
fn version() -> PyResult<String> {
    Ok(env!("CARGO_PKG_VERSION").to_string())
}

/// Lightweight grammar validation helper.
#[pyfunction]
fn validate_grammar(input: &str, grammar_type: &str) -> PyResult<bool> {
    match grammar_type.to_ascii_lowercase().as_str() {
        "json" => Ok(serde_json::from_str::<serde_json::Value>(input).is_ok()),
        "sql" => {
            let upper = input.trim_start().to_ascii_uppercase();
            Ok(upper.starts_with("SELECT")
                || upper.starts_with("INSERT")
                || upper.starts_with("UPDATE")
                || upper.starts_with("DELETE"))
        }
        _ => Ok(false),
    }
}

/// Validate a string against a regex pattern (one-shot, no pre-compilation).
#[pyfunction]
fn validate_regex_oneshot(text: &str, pattern: &str) -> PyResult<bool> {
    let re = Regex::new(pattern)
        .map_err(|e| PyValueError::new_err(format!("Invalid regex pattern: {}", e)))?;
    Ok(re.is_match(text))
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(validate_grammar, m)?)?;
    m.add_function(wrap_pyfunction!(validate_regex_oneshot, m)?)?;
    m.add_function(wrap_pyfunction!(validate_json_schema, m)?)?;
    m.add_function(wrap_pyfunction!(validate_json_output, m)?)?;

    m.add_class::<RegexValidator>()?;
    m.add_class::<GrammarConstraint>()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_grammar_json() {
        assert!(validate_grammar(r#"{"key":"value"}"#, "json").unwrap());
        assert!(validate_grammar("[1, 2, 3]", "JSON").unwrap());
        assert!(!validate_grammar(r#"{"key":"#, "json").unwrap());
        assert!(!validate_grammar("not json", "json").unwrap());
    }

    #[test]
    fn test_validate_grammar_sql() {
        assert!(validate_grammar("SELECT * FROM users", "sql").unwrap());
        assert!(validate_grammar("  select * from users", "SQL").unwrap());
        assert!(!validate_grammar("DROP TABLE users", "sql").unwrap());
        assert!(!validate_grammar("not sql", "sql").unwrap());
    }

    #[test]
    fn test_validate_grammar_unknown_type() {
        assert!(!validate_grammar("anything", "unknown").unwrap());
    }

    fn with_python<T>(test: impl FnOnce(Python<'_>) -> T) -> T {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(test)
    }

    #[test]
    fn test_repr_truncates_multibyte_utf8_safely() {
        let mut constraint =
            GrammarConstraint::new(vec![b"x".to_vec()], DEFAULT_SCAN_CACHE_ENTRIES).unwrap();
        assert_eq!(
            constraint.__repr__(),
            "GrammarConstraint(vocab_size=1, pattern=None)"
        );
        let long_pattern = "é🚀".repeat(30);
        with_python(|py| constraint.compile_regex(py, &long_pattern)).unwrap();
        let repr = constraint.__repr__();
        assert!(repr.starts_with("GrammarConstraint(vocab_size=1, type='regex', pattern='"));
        assert!(repr.ends_with("...')"));
    }

    #[test]
    fn test_gil_released_methods_delegate() {
        with_python(|py| {
            validate_json_schema(py, r#"{"type":"integer"}"#).unwrap();
            assert_eq!(validate_json_output(py, r#"{"type":"integer"}"#, " 7 ").unwrap(), "7");
            let mut constraint =
                GrammarConstraint::new(vec![b"1".to_vec(), b"x".to_vec()], 0).unwrap();
            constraint.compile_json_schema(py, r#"{"type":"integer"}"#).unwrap();
            let state = constraint.init_state().unwrap();
            assert_eq!(constraint.get_valid_token_ids(py, state).unwrap(), vec![0]);
            assert_eq!(constraint.scan_valid_tokens(py, state).unwrap().1, 1);
            assert_eq!(constraint.blocked_token_mask(py, state).unwrap().to_vec(), vec![0, 1]);
        });
    }
}
