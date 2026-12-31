use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;

const BLOCK: usize = 16; // characters the model can see
const EMBED: usize = 24;
const HIDDEN: usize = 256;
const BATCH: usize = 256;

#[derive(Module, Debug)]
struct Model {
    embed: Embedding,
    hidden: Linear,
    out: Linear,
}

impl Model {
    fn new(vocab: usize, device: &Device) -> Self {
        Self {
            embed: EmbeddingConfig::new(vocab, EMBED).init(device),
            hidden: LinearConfig::new(BLOCK * EMBED, HIDDEN).init(device),
            out: LinearConfig::new(HIDDEN, vocab).init(device),
        }
    }

    // input: [batch, BLOCK] character ids, output: [batch, vocab] scores
    fn forward(&self, x: Tensor<2, Int>) -> Tensor<2> {
        let x = self.embed.forward(x); // [batch, BLOCK, EMBED]
        let x: Tensor<2> = x.flatten(1, 2); // [batch, BLOCK * EMBED]
        let x = self.hidden.forward(x).tanh();
        self.out.forward(x)
    }
}

// pick random windows: 16 characters in, the 17th is the answer
fn batch(data: &[usize], seed: &mut u64, device: &Device) -> (Tensor<2, Int>, Tensor<1, Int>) {
    let mut xs: Vec<i32> = Vec::with_capacity(BATCH * BLOCK);
    let mut ys: Vec<i32> = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let i = (*seed % (data.len() - BLOCK) as u64) as usize;
        xs.extend(data[i..i + BLOCK].iter().map(|&c| c as i32));
        ys.push(data[i + BLOCK] as i32);
    }
    let x = Tensor::<1, Int>::from_ints(xs.as_slice(), device).reshape([BATCH, BLOCK]);
    let y = Tensor::<1, Int>::from_ints(ys.as_slice(), device);
    (x, y)
}

pub fn train(train: &[usize], test: &[usize], vocab: usize) -> Vec<usize> {
    let device = Device::wgpu(Default::default()).autodiff();
    let mut model = Model::new(vocab, &device);
    let mut optim = AdamConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let mut seed: u64 = 1234;

    for step in 0..=5000 {
        let (x, y) = batch(train, &mut seed, &device);
        let loss = loss_fn.forward(model.forward(x), y);

        if step % 500 == 0 {
            let (tx, ty) = batch(test, &mut seed, &device);
            let test_loss = loss_fn.forward(model.forward(tx), ty);
            println!(
                "step {step} | train {:.3} | test {:.3}",
                loss.clone().into_scalar::<f32>(),
                test_loss.into_scalar::<f32>()
            );
        }

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(0.002, model, grads);
    }

    let mut ids = test[..BLOCK].to_vec();
    for _ in 0..300 {
        let last: Vec<i32> = ids[ids.len() - BLOCK..].iter().map(|&c| c as i32).collect();
        let x = Tensor::<1, Int>::from_ints(last.as_slice(), &device).reshape([1, BLOCK]);
        let probs = burn::tensor::activation::softmax(model.forward(x), 1);
        let probs = probs.into_data().try_to_vec::<f32>().unwrap();
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let mut r = (seed % 1_000_000) as f32 / 1_000_000.0;
        let next = probs.iter().position(|&p| { r -= p; r <= 0.0 });
        ids.push(next.unwrap_or(0));
    }
    ids
}