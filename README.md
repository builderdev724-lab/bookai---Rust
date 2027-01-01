# bookai

A learning project: small language models trained on books, written in Rust.

## What it does now

- Loads `.txt` books from category folders
- Turns text into numbers with a character-level tokenizer
- Splits the data into 90% training and 10% test
- Trains a bigram model (predicts from 1 character)
- Trains a small neural network with Burn (predicts from 16 characters)
- Generates text

It **cannot answer questions** yet.

## Layout

```
bookai/
├── Cargo.toml
├── data/
│   └── Science/          one folder per category, .txt books inside
└── src/
    ├── main.rs           runs everything
    ├── data.rs           loads books
    ├── tokenizer.rs      text <-> numbers
    ├── bigram.rs         baseline model
    └── model.rs          neural network (Burn)
```

## Requirements

- Rust (recent stable)
- Burn 0.22 with the `wgpu` feature
- On Linux, a Vulkan driver for GPU use (`mesa-vulkan-drivers` for AMD)

## Run

Run this from the project folder, because `data/` is a relative path:

```bash
cargo run --release
```

## Results so far

Test loss, lower is better:

| Model | Test loss |
|---|---|
| Random guessing | about 4.8 |
| Bigram | 2.70 |
| Neural network, 5000 steps | about 2.2 to 2.3 |

Data: *On the Origin of Species* and *The Descent of Man* by Charles Darwin.

## Limitations

- The model is not saved, so it trains again on every run.
- Generated text is mostly nonsense.
- Remove the Project Gutenberg header and licence from the books before training.

## Next steps

- [ ] Save and load the model
- [ ] Add attention (small transformer)
- [ ] Split books into chunks and search them
- [ ] Answer questions with a ready-made small model