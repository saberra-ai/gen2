fn main() -> gen2::Result<()> {
    let reference = std::env::args().nth(1).expect("model");
    let model = gen2::load(&reference)?;
    let text = model
        .generate("Reply with the word hello. /no_think")
        .reasoning(gen2::model::ThinkingMode::Off)
        .greedy()
        .max_tokens(32)
        .text()?;
    assert!(!text.trim().is_empty());
    println!("{text}");
    Ok(())
}
