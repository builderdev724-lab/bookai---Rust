// probs[a][b] = chance that b comes after a
pub fn train(data: &[usize], vocab: usize) -> Vec<Vec<f64>> {
    let mut probs = vec![vec![1.0; vocab]; vocab]; // start at 1, never zero
    for pair in data.windows(2) {
        probs[pair[0]][pair[1]] += 1.0;
    }
    for row in &mut probs {
        let sum: f64 = row.iter().sum();
        row.iter_mut().for_each(|p| *p /= sum);
    }
    probs
}

// lower is better
pub fn loss(probs: &[Vec<f64>], data: &[usize]) -> f64 {
    let total: f64 = data.windows(2).map(|p| -probs[p[0]][p[1]].ln()).sum();
    total / (data.len() - 1) as f64
}

pub fn generate(probs: &[Vec<f64>], start: usize, len: usize) -> Vec<usize> {
    let mut seed: u64 = 42; // tiny random number generator
    let mut out = vec![start];
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let mut r = (seed % 1_000_000) as f64 / 1_000_000.0;
        let row = &probs[*out.last().unwrap()];
        let next = row.iter().position(|&p| { r -= p; r <= 0.0 });
        out.push(next.unwrap_or(0));
    }
    out
}