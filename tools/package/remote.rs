fn main() -> gen2::Result<()> {
    let runtime = gen2::Runtime::new()?;
    let model = runtime
        .openai()
        .base_url(std::env::args().nth(1).expect("loopback URL"))
        .model("fixture")
        .connect()?;
    let answer = model.generate("hello").text()?;
    assert_eq!(answer, "hello");
    println!("{answer}");
    Ok(())
}
