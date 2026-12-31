mod data;
mod tokenizer;
mod bigram;
mod model;

fn main() -> std::io::Result<()> {
    {
        use burn::prelude::*;
        let device = Device::wgpu(Default::default());
        let x = Tensor::<2>::ones([2, 3], &device);
        println!("{}", x.mul_scalar(2.0));
    }

    let books = data::load_books("data")?;
    let all: String = books.iter().map(|b| b.text.as_str()).collect();
    let tok = tokenizer::Tokenizer::new(&all);
    let ids = tok.encode(&all);

    println!("Vocabulary: {}", tok.chars.len());
    println!("Tokens: {}", ids.len());
    assert_eq!(tok.decode(&ids), all);
    println!("Round trip OK");
    let split = ids.len() * 9 / 10;
    let (train, test) = ids.split_at(split);
    println!("Train: {} | Test: {}", train.len(), test.len());

    // what the model will learn from
    let block = 16;
    let x = &train[0..block];
    let y = &train[1..block + 1];
    println!("Input:  {:?}", tok.decode(x));
    println!("Target: {:?}", tok.decode(y));

    let model = bigram::train(train, tok.chars.len());
    println!("Test loss: {:.3}", bigram::loss(&model, test));
    let out = bigram::generate(&model, tok.encode("T")[0], 300);
    println!("{}", tok.decode(&out));

    let out = model::train(train, test, tok.chars.len());
    println!("{}", tok.decode(&out));

    Ok(())
}
