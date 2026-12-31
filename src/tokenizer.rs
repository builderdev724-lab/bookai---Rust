use std::collections::BTreeSet;

pub struct Tokenizer {
    pub chars: Vec<char>,
}

impl Tokenizer {
    pub fn new(text: &str) -> Self {
        let unique: BTreeSet<char> = text.chars().collect();
        Self {chars: unique.into_iter().collect()}
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().map(|c| self.chars.binary_search(&c).unwrap()).collect()
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.chars[i]).collect()
    }
}