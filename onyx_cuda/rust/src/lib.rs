//! Native extension entry point for Onyx CUDA.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

use onyx_grammar::{
    ConstraintError, GrammarConstraint as CoreGrammarConstraint, DEFAULT_SCAN_CACHE_ENTRIES,
};

fn constraint_error_to_value_error(error: ConstraintError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(module = "onyx_cuda._rust")]
pub struct GrammarConstraint {
    inner: CoreGrammarConstraint,
}

#[pymethods]
impl GrammarConstraint {
    #[new]
    #[pyo3(signature = (vocabulary, scan_cache_entries = DEFAULT_SCAN_CACHE_ENTRIES))]
    fn new(vocabulary: Vec<Vec<u8>>, scan_cache_entries: usize) -> PyResult<Self> {
        let inner = CoreGrammarConstraint::with_scan_cache(vocabulary, scan_cache_entries)
            .map_err(constraint_error_to_value_error)?;
        Ok(Self { inner })
    }

    fn compile_regex(&mut self, pattern: &str) -> PyResult<()> {
        self.inner
            .compile_regex(pattern)
            .map_err(constraint_error_to_value_error)
    }

    fn compile_json_schema(&mut self, schema: &str) -> PyResult<()> {
        self.inner
            .compile_json_schema(schema)
            .map_err(constraint_error_to_value_error)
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

    fn get_valid_token_ids(&mut self, state: u32) -> PyResult<Vec<usize>> {
        self.inner
            .get_valid_token_ids(state)
            .map_err(constraint_error_to_value_error)
    }

    /// (id, count) of the state's valid tokens; equal ids mean equal sets.
    fn scan_valid_tokens(&mut self, state: u32) -> PyResult<(u64, usize)> {
        self.inner
            .scan_valid_tokens(state)
            .map_err(constraint_error_to_value_error)
    }

    /// One byte per vocabulary token, 1 where the token is not selectable.
    fn blocked_token_mask<'py>(
        &mut self,
        py: Python<'py>,
        state: u32,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let mask = self
            .inner
            .blocked_token_mask(state)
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
}

#[pyfunction]
fn validate_json_schema(schema: &str) -> PyResult<()> {
    onyx_grammar::validate_json_schema(schema).map_err(PyValueError::new_err)
}

#[pyfunction]
fn validate_json_output(schema: &str, output: &str) -> PyResult<String> {
    onyx_grammar::validate_json_output(schema, output).map_err(PyValueError::new_err)
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GrammarConstraint>()?;
    module.add_function(wrap_pyfunction!(validate_json_schema, module)?)?;
    module.add_function(wrap_pyfunction!(validate_json_output, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapper_delegates_regex_and_validation() {
        validate_json_schema(r#"{"type":"integer"}"#).unwrap();
        assert_eq!(
            validate_json_output(r#"{"type":"integer"}"#, " 42 ").unwrap(),
            "42"
        );
        let mut constraint =
            GrammarConstraint::new(vec![b"a".to_vec(), b"b".to_vec()], DEFAULT_SCAN_CACHE_ENTRIES)
                .unwrap();
        assert_eq!(constraint.vocab_size(), 2);
        constraint.compile_regex("ab").unwrap();
        let s0 = constraint.init_state().unwrap();
        assert_eq!(constraint.get_valid_token_ids(s0).unwrap(), vec![0]);
        let s1 = constraint.advance_state(s0, 0).unwrap();
        let s2 = constraint.advance_state(s1, 1).unwrap();
        assert!(constraint.is_match_state(s2).unwrap());
        constraint.release_states(vec![s0, s1, s2]).unwrap();
    }
}
