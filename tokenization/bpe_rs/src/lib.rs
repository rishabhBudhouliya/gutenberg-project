use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod bpe_rs {
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use pyo3::types::PyList;
    use pyo3::types::PyTuple;
    use std::collections::HashMap;

    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }
    // ok what am i seeding? a byte pair index and a frequency dict
    #[pyfunction]
    fn seed(
        py: Python,
        map: HashMap<Vec<u8>, usize>,
    ) -> PyResult<(Bound<'_, PyDict>, Bound<'_, PyDict>)> {
        let mut byte_pairs = HashMap::<Vec<u8>, Vec<Vec<u8>>>::new();
        let mut frequency_table = HashMap::new();
        for (key, value) in &map {
            // for the byte pair index, I need to iterate through each key as if they are pairs
            for pair in key.windows(2) {
                if let Some(list) = byte_pairs.get(pair) {
                    if list.contains(&key) {
                        continue;
                    }
                    byte_pairs
                        .entry(pair.to_vec())
                        .or_default()
                        .push(key.clone());
                    *frequency_table.entry(pair.to_vec()).or_default() +=
                        count_pairs(pair, key) * value;
                } else {
                    byte_pairs
                        .entry(pair.to_vec())
                        .or_insert_with(Vec::new)
                        .push(key.clone());
                    *frequency_table.entry(pair.to_vec()).or_insert(0) +=
                        count_pairs(pair, key) * value;
                }
            }
        }
        let pairs_dict = PyDict::new(py);
        for (bytes, list_words) in &byte_pairs {
            let key = PyTuple::new(py, bytes)?;
            let tuples: Vec<_> = list_words
                .iter()
                .map(|word| PyTuple::new(py, word))
                .collect::<PyResult<Vec<_>>>()?;
            let value = PyList::new(py, tuples)?;
            pairs_dict.set_item(key, value)?;
        }
        let frequency_dict = PyDict::new(py);
        for (bytes, freq) in &frequency_table {
            let key = PyTuple::new(py, bytes)?;
            frequency_dict.set_item(key, freq)?;
        }
        return Ok((pairs_dict, frequency_dict));
    }

    fn count_pairs(input: &[u8], word: &Vec<u8>) -> usize {
        let mut count = 0;
        for pair in word.windows(2) {
            if input == pair {
                count += 1;
            }
        }
        return count;
    }
}

// question 1: how do I represent a word in Rust? In Python, it was
