use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    typeneo_core::version()
}

#[pyfunction]
fn xiaohe_syllable_count() -> usize {
    typeneo_core::XIAOHE_SYLLABLE_COUNT
}

#[pymodule]
fn typeneo_core_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(xiaohe_syllable_count, m)?)?;
    Ok(())
}
