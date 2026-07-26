use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod bpe_rs {
    use pyo3::prelude::*;
    use std::collections::HashMap;
    use std::collections::HashSet;

    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }

    // Should train on the given corpus and return a learned vocabulary and encoding table
    #[pyfunction]
    fn train(py: Python, input_corpus: HashMap<Vec<u32>, u32>, iterations: u32) {
        let (byte_pair_index, frequency_table) = seed(input_corpus);
        let lookahead = 256;
        for _ in 0..iterations {
            single_step_train()
        }
    }

    // runs for each merge iteration, updates a LOT of data structures
    fn single_step_train(
        mut input_corpus: HashMap<Vec<u32>, u32>,
        mut vocab: HashMap<u32, Vec<u32>>,
        mut encoding_table: HashMap<[u32; 2], u32>,
        mut byte_pair_index: HashMap<[u32; 2], HashSet<Vec<u32>>>,
        mut frequency_table: HashMap<[u32; 2], u32>,
        lookahead: u32,
    ) {
        // find the merge candidate
        let merge_candidate = frequency_table
            .iter()
            .max_by_key(|(key, value)| (*value, *key));

        if merge_candidate.is_none() {
            // TODO: think about how to return
            return;
        }

        let (pair, _) = merge_candidate.unwrap();
        let merge_id = lookahead;
        let mut new_token = vocab[&pair[0]].clone();
        new_token.extend_from_slice(&vocab[&pair[1]]);
        vocab.insert(merge_id, new_token);
        encoding_table.insert(*pair, merge_id);

        // Now, that the allocation step is done, we need to adjust  all the data structures to
        // align with the new merge and vocabulary change: input_corpus, byte_pair_index and frequency_table
        // First, the byte pair index needs a change
        let old_words = byte_pair_index.remove(pair).unwrap();
        let mut new_words = Vec::with_capacity(old_words.len());

        for word in &old_words {
            let mut idx = 0;
            let mut new_word = Vec::with_capacity(word.len());
            while idx < word.len() {
                if (idx < word.len() - 1 && &[word[idx], word[idx + 1]] == pair) {
                    new_word.push(merge_id);
                    idx += 2;
                } else {
                    new_word.push(word[idx]);
                    idx += 1
                }
            }
            new_words.push(new_word)
        }

        // direct old associations with the merge pair are already gone
        // now let's remove old associations for neighboring/associated byte pairs
        for word in &old_words {
            for pair in word.windows(2) {
                // get a mutable reference that can be modified in-place
                if let Some(words) = byte_pair_index.get_mut(pair) {
                    words.remove(word);
                }
            }
        }

        // set new associations inside the byte pair index
        for new_word in &new_words {
            for pair in new_word.windows(2) {
                byte_pair_index
                    .entry(pair.try_into().unwrap())
                    .or_default()
                    .insert(new_word.clone());
            }
        }

        // now, our vocab is word and frequency of that word (input_corpus: HashMap<Vec<u32>, u32>)
        for (old_word, new_word) in old_words.iter().zip(&new_words) {
            if let Some(value) = input_corpus.remove(old_word) {
                input_corpus.insert(new_word.clone(), value);
                for old_pair in old_word.windows(2) {
                    if let Some(old_value) = frequency_table.get_mut(old_pair) {
                        *old_value -= value
                    }
                }
                for new_pair in new_word.windows(2) {
                    *frequency_table
                        .entry(new_pair.try_into().unwrap())
                        .or_default() += value
                }
            }
        }
    }

    // Populates the byte pair index and frequency map
    fn seed(
        map: HashMap<Vec<u32>, u32>,
    ) -> (HashMap<[u32; 2], HashSet<Vec<u32>>>, HashMap<[u32; 2], u32>) {
        let mut byte_pairs = HashMap::<[u32; 2], HashSet<Vec<u32>>>::new();
        let mut frequency_table = HashMap::<[u32; 2], u32>::new();

        for (key, value) in &map {
            for pair in key.windows(2) {
                let value_pair = pair.try_into().unwrap();
                if byte_pairs
                    .entry(value_pair)
                    .or_default()
                    .insert(key.clone())
                {
                    *frequency_table.entry(value_pair).or_default() +=
                        count_pairs(pair, key) * value
                }
            }
        }
        return (byte_pairs, frequency_table);
    }

    // ok what am i seeding? a byte pair index and a frequency dict
    // #[pyfunction]
    // fn seed(
    //     py: Python,
    //     map: HashMap<Vec<u8>, usize>,
    // ) -> PyResult<(Bound<'_, PyDict>, Bound<'_, PyDict>)> {
    //     let mut byte_pairs = HashMap::<Vec<u8>, Vec<Vec<u8>>>::new();
    //     let mut frequency_table = HashMap::<Vec<u8>, usize>::new();
    //     for (key, value) in &map {
    //         // for the byte pair index, I need to iterate through each key as if they are pairs
    //         for pair in key.windows(2) {
    //             if let Some(list) = byte_pairs.get(pair) {
    //                 if list.contains(&key) {
    //                     continue;
    //                 }
    //             }
    //             byte_pairs
    //                 .entry(pair.to_vec())
    //                 .or_default()
    //                 .push(key.clone());
    //             *frequency_table.entry(pair.to_vec()).or_default() +=
    //                 count_pairs(pair, key) * value;
    //         }
    //     }
    //     let pairs_dict = PyDict::new(py);
    //     for (bytes, list_words) in &byte_pairs {
    //         let key = PyTuple::new(py, bytes)?;
    //         let tuples: Vec<_> = list_words
    //             .iter()
    //             .map(|word| PyTuple::new(py, word))
    //             .collect::<PyResult<Vec<_>>>()?;
    //         let value = PyList::new(py, tuples)?;
    //         pairs_dict.set_item(key, value)?;
    //     }
    //     let frequency_dict = PyDict::new(py);
    //     for (bytes, freq) in &frequency_table {
    //         let key = PyTuple::new(py, bytes)?;
    //         frequency_dict.set_item(key, *freq)?;
    //     }
    //     return Ok((pairs_dict, frequency_dict));
    // }

    fn count_pairs(input: &[u32], word: &Vec<u32>) -> u32 {
        let mut count = 0;
        for pair in word.windows(2) {
            if input == pair {
                count += 1;
            }
        }
        return count;
    }
}
