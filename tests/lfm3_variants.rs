#![cfg(feature = "backend-llamacpp")]

use gen2::input::{Image, Video};
use gen2::model::ThinkingMode;
use gen2::output::{FinishReason, OutputMode};
use gen2::{Event, Input, Runtime};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Work {
    Text,
    Cpu,
    Vision,
    Audio,
    Omni,
    Speech,
}

fn pcm(root: &Path) -> Vec<f32> {
    let bytes = std::fs::read(root.join("pineapple.f32le")).expect("16 kHz mono f32le");
    let (frames, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty() && !frames.is_empty());
    frames.iter().copied().map(f32::from_le_bytes).collect()
}

// Start one process per probe. Time to first output includes initialization
// for the first turn. The second turn shares weights but no chat history.
fn probe(work: Work) -> gen2::Result<()> {
    let root = PathBuf::from(std::env::var_os("GEN2_LFM3_FIXTURES").expect("fixture directory"));
    let input = match work {
        Work::Cpu | Work::Text => Input::new().text(
            "Write 150 words about the history of the bicycle. Begin with the first bicycle.",
        ),
        Work::Vision => Input::new()
            .image(root.join("red.png"))
            .text("Describe this image."),
        Work::Audio => Input::new().audio_pcm(pcm(&root)),
        Work::Omni => Input::new()
            .video(Video::new(
                vec![Image::from_path(root.join("red.png")); 4],
                pcm(&root),
            ))
            .text("Describe what you see and hear."),
        Work::Speech => Input::new().text("The quick brown fox jumps over the lazy dog."),
    };
    let start = Instant::now();
    let mut settings = gen2::advanced::generation::Settings::default();
    settings.system.ctx_size = Some(4096);
    settings.system.gpu_layers = Some(if work == Work::Cpu { 0 } else { 25 });
    let meta = matches!(work, Work::Cpu | Work::Text)
        && std::env::var("PIO_DISABLE_META_PROMPT").as_deref() != Ok("1");
    settings.prompt.include_meta = Some(meta);
    let rt = Runtime::builder().settings(settings).build()?;
    let model = match work {
        Work::Cpu | Work::Text => rt.load(root.join("LFM3-1.7B-Q4_K_M.gguf"))?,
        Work::Vision => rt.load_with_projector(
            root.join("LFM3-VL-2B-Q4_K_M.gguf"),
            root.join("mmproj-LFM3-VL-2B-Q8_0.gguf"),
        )?,
        Work::Audio => {
            // load_with_projector requires vision. Resolve the audio-only
            // projector from a fixture cache and refuse an uncached download.
            let hf = gen2::hf::HfModel::new("LiquidAI/LFM3-Audio-2B-GGUF")
                .cache_dir(root.join("hub"))
                .file("LFM3-Audio-2B-Q4_K_M.gguf")
                .mmproj("mmproj-LFM3-Audio-2B-Q4_K_M.gguf");
            assert!(hf.cached().is_some());
            rt.load_hf(hf)?
        }
        Work::Omni | Work::Speech => rt.load_with_projector(
            root.join("LFM3-Omni-2B-Q4_K_M.gguf"),
            root.join("mmproj-LFM3-Omni-2B-Q4_K_M.gguf"),
        )?,
    };
    let load_us = start.elapsed().as_micros();
    let mut turns = Vec::new();
    for cold in [true, false] {
        let clock = if cold { start } else { Instant::now() };
        let request = model
            .generate(input.clone())
            .greedy()
            .reasoning(ThinkingMode::Off);
        let mut stream = match work {
            Work::Audio => request.system("Perform ASR in English.").max_tokens(64),
            Work::Omni => request
                .system("Answer questions about the video using what you see and hear.")
                .max_tokens(64),
            Work::Speech => request
                .system("Perform TTS in American English using a female voice.")
                .output_mode(OutputMode::Speech)
                .max_tokens(100),
            _ => request.max_tokens(64),
        }
        .stream()?;
        let mut first = None;
        let mut samples = 0;
        let mut bytes = 0;
        let mut reasoning_bytes = 0;
        for event in &mut stream {
            match event? {
                Event::ReasoningDelta(text) => reasoning_bytes += text.len(),
                Event::TextDelta(text) if work != Work::Speech => {
                    if !text.trim().is_empty() {
                        first.get_or_insert_with(|| clock.elapsed().as_micros());
                    }
                    bytes += text.len();
                }
                Event::SpeechDelta(chunk) if work == Work::Speech && !chunk.samples.is_empty() => {
                    first.get_or_insert_with(|| clock.elapsed().as_micros());
                    assert_eq!(chunk.sample_rate, 24_000);
                    assert!(chunk.samples.iter().all(|x| x.is_finite()));
                    samples += chunk.samples.len();
                }
                _ => {}
            }
        }
        let reply = stream.finish()?;
        let finish = clock.elapsed().as_micros();
        let usage = reply.usage();
        turns.push(serde_json::json!({
            "first_us": first, "finish_us": finish, "finish": reply.finish_reason().to_string(),
            "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
            "text_bytes": bytes, "reasoning_bytes":reasoning_bytes, "final_text_bytes":reply.text().len(), "speech_samples": samples,
        }));
        assert!(matches!(
            reply.finish_reason(),
            FinishReason::Stop | FinishReason::Length
        ));
    }
    // A third, independent turn measures cancellation during active decode.
    let mut cancel_us = None;
    if matches!(work, Work::Text | Work::Cpu) && meta {
        let mut stream = model
            .generate(input)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(64)
            .stream()?;
        let cancel = stream.canceller();
        for event in &mut stream {
            if matches!(event?, Event::TextDelta(s) if !s.trim().is_empty()) {
                let requested = Instant::now();
                cancel.cancel();
                let response = stream.finish()?;
                cancel_us = Some(requested.elapsed().as_micros());
                assert_eq!(response.finish_reason(), &FinishReason::Cancelled);
                break;
            }
        }
        assert!(cancel_us.is_some(), "no output to cancel");
    }
    let info = model.info();
    let data = serde_json::json!({
        "meta":meta, "pid": std::process::id(), "model": info.name, "load_us": load_us, "context": info.context_window,
        "cancel_us":cancel_us, "offload": info.offload, "turns": turns,
    });
    eprintln!("LFM3_TIMING {data}");
    assert!(
        turns.iter().all(|turn| turn["first_us"].is_number()),
        "missing streamed output"
    );
    Ok(())
}

#[test]
#[ignore = "requires LFM3 text weights"]
fn lfm3_text() -> gen2::Result<()> {
    probe(Work::Text)
}

#[test]
#[ignore = "requires LFM3 text weights"]
fn lfm3_cpu() -> gen2::Result<()> {
    probe(Work::Cpu)
}

#[test]
#[ignore = "requires LFM3 VL, projector and image"]
fn lfm3_vision() -> gen2::Result<()> {
    probe(Work::Vision)
}

#[test]
#[ignore = "requires cached LFM3 Audio, projector and PCM"]
fn lfm3_audio() -> gen2::Result<()> {
    probe(Work::Audio)
}

#[test]
#[ignore = "requires LFM3 Omni, projector, image and PCM"]
fn lfm3_omni() -> gen2::Result<()> {
    probe(Work::Omni)
}

#[test]
#[ignore = "requires LFM3 Omni and projector"]
fn lfm3_speech() -> gen2::Result<()> {
    probe(Work::Speech)
}
