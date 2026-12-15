//! Native extension entry point for Onyx CUDA.
//!
//! Compilation, vocabulary scans and validation release the GIL: a DFA can take
//! about a second to build and a scan covers the whole vocabulary, and holding
//! the GIL would stall the server's event loop and every other Python thread.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

use onyx_grammar::{
    CompiledGrammar as CoreCompiledGrammar, ConstraintError,
    GrammarConstraint as CoreGrammarConstraint, TokenVocabulary as CoreTokenVocabulary,
    DEFAULT_SCAN_CACHE_ENTRIES,
};

fn constraint_error_to_value_error(error: ConstraintError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A regex or JSON schema compiled once, without a vocabulary, for
/// `GrammarConstraint.install_grammar`. Compiling validates it as
/// `compile_regex` and `compile_json_schema` do.
#[pyclass(module = "onyx_cuda._rust", frozen)]
pub struct CompiledGrammar {
    inner: CoreCompiledGrammar,
    kind: &'static str,
    source: String,
}

#[pymethods]
impl CompiledGrammar {
    #[staticmethod]
    fn regex(py: Python<'_>, pattern: &str) -> PyResult<Self> {
        let inner = py
            .allow_threads(|| CoreCompiledGrammar::regex(pattern))
            .map_err(constraint_error_to_value_error)?;
        Ok(Self {
            inner,
            kind: "regex",
            source: pattern.to_owned(),
        })
    }

    #[staticmethod]
    fn json_schema(py: Python<'_>, schema: &str) -> PyResult<Self> {
        let inner = py
            .allow_threads(|| CoreCompiledGrammar::json_schema(schema))
            .map_err(constraint_error_to_value_error)?;
        Ok(Self {
            inner,
            kind: "json_schema",
            source: schema.to_owned(),
        })
    }

    /// "regex" or "json_schema".
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// The pattern or schema text the grammar was compiled from.
    #[getter]
    fn source(&self) -> &str {
        &self.source
    }
}

/// An immutable token-byte vocabulary shared across `GrammarConstraint`
/// instances so constrained requests do not re-marshal Python `list[bytes]`.
#[pyclass(module = "onyx_cuda._rust", frozen)]
pub struct TokenVocabulary {
    inner: CoreTokenVocabulary,
}

#[pymethods]
impl TokenVocabulary {
    #[new]
    fn new(vocabulary: Vec<Vec<u8>>) -> PyResult<Self> {
        let inner =
            CoreTokenVocabulary::new(vocabulary).map_err(constraint_error_to_value_error)?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn vocab_size(&self) -> usize {
        self.inner.len()
    }
}

#[pyclass(module = "onyx_cuda._rust")]
pub struct GrammarConstraint {
    inner: CoreGrammarConstraint,
}

// Methods that release the GIL first borrow the engine and their arguments; the
// borrowed Python strings stay alive for the call. Another thread using the same
// constraint meanwhile gets a borrow error rather than racing.
#[pymethods]
impl GrammarConstraint {
    #[new]
    #[pyo3(signature = (vocabulary, scan_cache_entries = DEFAULT_SCAN_CACHE_ENTRIES))]
    fn new(vocabulary: &Bound<'_, PyAny>, scan_cache_entries: usize) -> PyResult<Self> {
        if let Ok(vocab) = vocabulary.extract::<PyRef<'_, TokenVocabulary>>() {
            let inner = CoreGrammarConstraint::with_vocabulary_and_scan_cache(
                &vocab.inner,
                scan_cache_entries,
            );
            return Ok(Self { inner });
        }
        let raw: Vec<Vec<u8>> = vocabulary.extract()?;
        let inner = CoreGrammarConstraint::with_scan_cache(raw, scan_cache_entries)
            .map_err(constraint_error_to_value_error)?;
        Ok(Self { inner })
    }

    fn compile_regex(&mut self, py: Python<'_>, pattern: &str) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.compile_regex(pattern))
            .map_err(constraint_error_to_value_error)
    }

    fn compile_json_schema(&mut self, py: Python<'_>, schema: &str) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.compile_json_schema(schema))
            .map_err(constraint_error_to_value_error)
    }

    /// Install a compiled grammar as compiling its source here would, without
    /// compiling it again.
    fn install_grammar(&mut self, grammar: PyRef<'_, CompiledGrammar>) {
        self.inner.install(&grammar.inner);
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
        if inner.has_cached_scan(state) {
            return inner
                .scan_valid_tokens(state)
                .map_err(constraint_error_to_value_error);
        }
        py.allow_threads(|| inner.scan_valid_tokens(state))
            .map_err(constraint_error_to_value_error)
    }

    /// (id, count, is_match) in one call; equal ids mean equal valid-token sets.
    fn scan_state(&mut self, py: Python<'_>, state: u32) -> PyResult<(u64, usize, bool)> {
        let inner = &mut self.inner;
        if inner.has_cached_scan(state) {
            return inner
                .scan_state(state)
                .map_err(constraint_error_to_value_error);
        }
        py.allow_threads(|| inner.scan_state(state))
            .map_err(constraint_error_to_value_error)
    }

    /// One byte per vocabulary token, 1 where the token is not selectable.
    fn blocked_token_mask<'py>(
        &mut self,
        py: Python<'py>,
        state: u32,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let inner = &mut self.inner;
        let mask = if inner.has_cached_scan(state) {
            inner.blocked_token_mask(state)
        } else {
            py.allow_threads(|| inner.blocked_token_mask(state))
        }
        .map_err(constraint_error_to_value_error)?;
        Ok(PyByteArray::new_bound(py, &mask))
    }

    /// Write the blocked mask (1 = blocked, 0 = valid or EOS) directly into a
    /// writable C-contiguous 1-byte buffer (e.g. pinned host memoryview).
    #[pyo3(signature = (state, buffer, eos_token_ids = Vec::new()))]
    fn fill_blocked_token_mask(
        &mut self,
        py: Python<'_>,
        state: u32,
        buffer: &Bound<'_, PyAny>,
        eos_token_ids: Vec<usize>,
    ) -> PyResult<()> {
        let vocab_size = self.inner.vocab_size();
        let py_buf = PyBuffer::<u8>::get_bound(buffer)?;
        if py_buf.readonly() {
            return Err(PyValueError::new_err("Mask buffer must be writable"));
        }
        if !py_buf.is_c_contiguous() || py_buf.item_size() != 1 {
            return Err(PyValueError::new_err(
                "Mask buffer must be a C-contiguous 1-byte buffer",
            ));
        }
        if py_buf.len_bytes() != vocab_size {
            return Err(PyValueError::new_err(format!(
                "Mask buffer length {} does not match vocabulary size {}",
                py_buf.len_bytes(),
                vocab_size
            )));
        }
        if self.inner.has_cached_scan(state) {
            // SAFETY: GIL is held, buffer is writable, C-contiguous, 1-byte items,
            // and `py_buf` keeps the underlying Python buffer pinned for this scope.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(py_buf.buf_ptr() as *mut u8, vocab_size) };
            self.inner
                .fill_blocked_token_mask(state, slice, &eos_token_ids)
                .map_err(constraint_error_to_value_error)?;
            return Ok(());
        }
        let inner = &mut self.inner;
        let tmp = py
            .allow_threads(|| {
                let mut mask = vec![1u8; vocab_size];
                inner.fill_blocked_token_mask(state, &mut mask, &eos_token_ids)?;
                Ok::<Vec<u8>, ConstraintError>(mask)
            })
            .map_err(constraint_error_to_value_error)?;
        // SAFETY: Same invariants as above; GIL is reacquired before writing.
        let slice =
            unsafe { std::slice::from_raw_parts_mut(py_buf.buf_ptr() as *mut u8, vocab_size) };
        slice.copy_from_slice(&tmp);
        Ok(())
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
fn validate_json_schema(py: Python<'_>, schema: &str) -> PyResult<()> {
    py.allow_threads(|| onyx_grammar::validate_json_schema(schema))
        .map_err(PyValueError::new_err)
}

/// Validate output against a schema, returning compact JSON. With
/// `schema_validated=True` the schema must already have passed
/// `validate_json_schema` or a JSON schema compilation; its checks, which
/// rebuild pattern DFAs, are skipped.
#[pyfunction]
#[pyo3(signature = (schema, output, *, schema_validated = false))]
fn validate_json_output(
    py: Python<'_>,
    schema: &str,
    output: &str,
    schema_validated: bool,
) -> PyResult<String> {
    py.allow_threads(|| {
        if schema_validated {
            onyx_grammar::validate_json_output_trusted(schema, output)
        } else {
            onyx_grammar::validate_json_output(schema, output)
        }
    })
    .map_err(PyValueError::new_err)
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CompiledGrammar>()?;
    module.add_class::<TokenVocabulary>()?;
    module.add_class::<GrammarConstraint>()?;
    module.add_function(wrap_pyfunction!(validate_json_schema, module)?)?;
    module.add_function(wrap_pyfunction!(validate_json_output, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyList;

    fn with_python<T>(test: impl FnOnce(Python<'_>) -> T) -> T {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(test)
    }

    #[test]
    fn wrapper_delegates_regex_and_validation() {
        with_python(|py| {
            validate_json_schema(py, r#"{"type":"integer"}"#).unwrap();
            assert_eq!(
                validate_json_output(py, r#"{"type":"integer"}"#, " 42 ", false).unwrap(),
                "42"
            );
            let py_vocab = PyList::new_bound(py, [b"a".as_slice(), b"b".as_slice()]);
            let mut constraint =
                GrammarConstraint::new(py_vocab.as_any(), DEFAULT_SCAN_CACHE_ENTRIES).unwrap();
            assert_eq!(constraint.vocab_size(), 2);
            constraint.compile_regex(py, "ab").unwrap();
            let s0 = constraint.init_state().unwrap();
            assert_eq!(constraint.get_valid_token_ids(py, s0).unwrap(), vec![0]);
            assert_eq!(constraint.scan_valid_tokens(py, s0).unwrap().1, 1);
            assert_eq!(constraint.scan_state(py, s0).unwrap().1, 1);
            assert!(!constraint.scan_state(py, s0).unwrap().2);
            assert_eq!(constraint.blocked_token_mask(py, s0).unwrap().to_vec(), vec![0, 1]);
            let buf = PyByteArray::new_bound(py, &[0u8; 2]);
            constraint
                .fill_blocked_token_mask(py, s0, buf.as_any(), vec![1])
                .unwrap();
            assert_eq!(buf.to_vec(), vec![0, 0]);
            let s1 = constraint.advance_state(s0, 0).unwrap();
            let s2 = constraint.advance_state(s1, 1).unwrap();
            assert!(constraint.is_match_state(s2).unwrap());
            constraint.release_states(vec![s0, s1, s2]).unwrap();
        });
    }

    #[test]
    fn compiled_grammar_and_shared_vocabulary_install_cleanly() {
        with_python(|py| {
            let schema = r#"{"type":"string","pattern":"^a+$","maxLength":2}"#;
            let grammar = Py::new(py, CompiledGrammar::json_schema(py, schema).unwrap()).unwrap();
            assert_eq!(grammar.get().kind(), "json_schema");
            assert_eq!(grammar.get().source(), schema);
            let vocab =
                Py::new(py, TokenVocabulary::new(vec![b"\"".to_vec(), b"a".to_vec()]).unwrap())
                    .unwrap();
            assert_eq!(vocab.get().__len__(), 2);
            assert_eq!(vocab.get().vocab_size(), 2);
            let mut constraint = GrammarConstraint::new(vocab.bind(py).as_any(), 0).unwrap();
            constraint.install_grammar(grammar.borrow(py));
            let state = constraint.init_state().unwrap();
            assert_eq!(constraint.get_valid_token_ids(py, state).unwrap(), vec![0]);
            let buf = PyByteArray::new_bound(py, &[0u8; 2]);
            constraint
                .fill_blocked_token_mask(py, state, buf.as_any(), vec![])
                .unwrap();
            assert_eq!(buf.to_vec(), vec![0, 1]);

            assert_eq!(validate_json_output(py, schema, r#""aa""#, true).unwrap(), r#""aa""#);
            assert!(validate_json_output(py, schema, r#""aaa""#, true).is_err());
            let regex = CompiledGrammar::regex(py, "a+").unwrap();
            assert_eq!((regex.kind(), regex.source()), ("regex", "a+"));
            for error in [
                CompiledGrammar::regex(py, "(").err(),
                CompiledGrammar::json_schema(py, r#"{"type":"string","pattern":"a$b"}"#).err(),
            ] {
                assert!(error.unwrap().is_instance_of::<PyValueError>(py));
            }
        });
    }
}
