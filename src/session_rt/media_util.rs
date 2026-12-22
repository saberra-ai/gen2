use crate::engine::{Capabilities, ExecError};
use crate::types::message::{Message, MessageBody, MessageChunk, MessageContent, is_data_url};

/// Hard caps on attached-image inputs, shared by every vision backend so the
/// untrusted decode path can't panic or OOM on adversarial bytes (truncated
/// streams, dimension "decompression bombs", etc).
///
/// `MAX_IMAGE_PIXELS` mirrors Pillow's `MAX_IMAGE_PIXELS` default
/// (`89_478_485` ≈ a 9462² image, ~256 MiB as RGB888) — the same reference
/// library mlx-vlm decodes with, so any image the upstream processor accepts,
/// Pio accepts too. An 8000×8000 (64 MP) real photo stays under the cap; a
/// 100000×100000 declared-dimension bomb (10^10 px) is rejected before a single
/// pixel is allocated. See
/// <https://pillow.readthedocs.io/en/stable/reference/Image.html>.
pub const MAX_IMAGE_PIXELS: u64 = 89_478_485;
/// Per-side cap. `65_535` is the largest dimension a 16-bit PNG/JPEG field can
/// even encode; combined with the pixel-product cap this bounds the decoder's
/// up-front allocation when one side is enormous.
pub const MAX_IMAGE_SIDE: u32 = 65_535;
/// Allocation ceiling for the `image` crate decoder `Limits`. Sized to
/// `MAX_IMAGE_PIXELS` as RGBA (4 bytes) plus headroom — above any in-cap image,
/// but a hard wall a bomb's decoder hits as a graceful `Err`, not an OOM.
pub const MAX_DECODE_ALLOC_BYTES: u64 = MAX_IMAGE_PIXELS * 4 + (64 * 1024 * 1024);

/// Decoder limits (per-side dimensions + total allocation) for hardened decode.
pub fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

/// Reject zero-size and over-cap dimensions with a graceful error.
pub fn check_dimensions(path: &str, w: u32, h: u32) -> Result<(), ExecError> {
    if w == 0 || h == 0 {
        return Err(ExecError::Other(anyhow::anyhow!(
            "image {path} has zero width or height"
        )));
    }
    if w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE || (w as u64 * h as u64) > MAX_IMAGE_PIXELS {
        return Err(ExecError::Other(anyhow::anyhow!(
            "image {path} dimensions {w}x{h} exceed the {MAX_IMAGE_PIXELS}-pixel cap \
             (possible decompression bomb)"
        )));
    }
    Ok(())
}

/// Validate an attached-image path BEFORE handing it to a native decoder
/// (e.g. llama.cpp's `MtmdBitmap::from_file`, whose C++ stb_image path Pio
/// can't cap directly). Decodes a `file://` URL, rejects a missing/unreadable
/// path or a directory, and rejects an over-cap image by reading only the
/// header dimensions — so a decompression bomb is refused before the native
/// decoder allocates. Returns the resolved filesystem path on success.
///
/// Never panics: every failure maps to a graceful [`ExecError`].
pub fn validate_image_path(url_or_path: &str) -> Result<String, ExecError> {
    let (path, _) = image_path(url_or_path)?;
    let probe = image::ImageReader::open(&path)
        .map_err(|e| ExecError::Io(format!("open image {path}: {e}")))?;
    validate_header(&path, probe)?;
    Ok(path)
}

fn image_path(url_or_path: &str) -> Result<(String, u64), ExecError> {
    // Path-only callers must never pass a data URL to the filesystem or
    // include its contents in an error.
    if is_data_url(url_or_path) {
        return Err(ExecError::InvalidArg("expected a local image path"));
    }
    let resolved;
    let path = if url_or_path.starts_with("file://") {
        resolved = url::Url::parse(url_or_path)
            .ok()
            .and_then(|url| url.to_file_path().ok())
            .and_then(|path| path.into_os_string().into_string().ok())
            .ok_or_else(|| ExecError::Io("invalid local image file URL".into()))?;
        resolved.as_str()
    } else {
        url_or_path
    };

    let meta =
        std::fs::metadata(path).map_err(|e| ExecError::Io(format!("open image {path}: {e}")))?;
    if !meta.is_file() {
        return Err(ExecError::Io(format!(
            "open image {path}: not a regular file"
        )));
    }

    Ok((path.to_owned(), meta.len()))
}

#[cfg(any(feature = "backend-llamacpp", test))]
const SNAPSHOT_LIMIT: u64 = 8 << 20;

/// Decode only the two supported image types. Reject the encoded length
/// before allocating and never interpolate input bytes into diagnostics.
#[cfg(any(feature = "backend-llamacpp", test))]
fn inline_image(source: &str) -> Result<Vec<u8>, ExecError> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::ImageFormat;

    const INVALID: ExecError = ExecError::InvalidArg("invalid inline PNG or JPEG");
    const TOO_LARGE: ExecError = ExecError::InvalidArg("inline image exceeds 8 MiB");
    let (format, encoded) = if let Some(data) = source.strip_prefix("data:image/png;base64,") {
        (ImageFormat::Png, data)
    } else if let Some(data) = source.strip_prefix("data:image/jpeg;base64,") {
        (ImageFormat::Jpeg, data)
    } else {
        return Err(ExecError::InvalidArg(
            "expected a base64 PNG or JPEG data URL",
        ));
    };
    if encoded.len() as u64 > SNAPSHOT_LIMIT.div_ceil(3) * 4 {
        return Err(TOO_LARGE);
    }
    let bytes = STANDARD.decode(encoded).map_err(|_| INVALID)?;
    if bytes.len() as u64 > SNAPSHOT_LIMIT {
        return Err(TOO_LARGE);
    }
    if image::guess_format(&bytes).ok() != Some(format) {
        return Err(INVALID);
    }
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(&bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(64 << 20);
    reader.limits(limits);
    let (width, height) = reader.into_dimensions().map_err(|_| INVALID)?;
    if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
        return Err(ExecError::InvalidArg(
            "inline image must fit within 4096 by 4096 pixels",
        ));
    }
    Ok(bytes)
}

/// Use one immutable snapshot for the dimension check and native decoder.
/// Keep the streaming header probe for images above the scratch limit.
#[cfg(any(feature = "backend-llamacpp", test))]
pub(crate) fn image_input(source: &str) -> Result<(String, Option<Vec<u8>>), ExecError> {
    use std::io::{Cursor, Read};
    if is_data_url(source) {
        return Ok(("[image]".into(), Some(inline_image(source)?)));
    }
    let (path, size) = image_path(source)?;
    if size > SNAPSHOT_LIMIT {
        return validate_image_path(&path).map(|p| (p, None));
    }
    let mut bytes = Vec::with_capacity(size as usize);
    std::fs::File::open(&path)
        .and_then(|f| f.take(SNAPSHOT_LIMIT + 1).read_to_end(&mut bytes))
        .map_err(|e| ExecError::Io(format!("read image {path}: {e}")))?;
    if bytes.len() as u64 > SNAPSHOT_LIMIT {
        return Err(ExecError::Io("image size changed while reading".into()));
    }
    validate_header(&path, image::ImageReader::new(Cursor::new(&bytes)))?;
    Ok((path, Some(bytes)))
}

fn validate_header<R: std::io::BufRead + std::io::Seek>(
    path: &str,
    reader: image::ImageReader<R>,
) -> Result<(), ExecError> {
    let mut probe = reader
        .with_guessed_format()
        .map_err(|e| ExecError::Io(format!("guess image format {path}: {e}")))?;
    probe.limits(decode_limits());
    let (w, h) = probe
        .into_dimensions()
        .map_err(|e| ExecError::Other(anyhow::anyhow!("read image dimensions {path}: {e}")))?;
    check_dimensions(path, w, h)
}

/// Replace media with the backend marker in its original message and chunk position.
#[cfg(any(feature = "backend-llamacpp", test))]
pub(crate) fn with_media_markers(messages: &[Message], marker: &str) -> Vec<Message> {
    messages
        .iter()
        .map(|message| {
            let MessageBody::Content {
                content: MessageContent::MultipleChunks(chunks),
            } = &message.body
            else {
                return message.clone();
            };
            let chunks = chunks
                .iter()
                .map(|chunk| match chunk {
                    MessageChunk::Text { .. } => chunk.clone(),
                    _ => MessageChunk::Text {
                        text: marker.to_owned(),
                    },
                })
                .collect();
            Message {
                body: MessageBody::Content {
                    content: MessageContent::MultipleChunks(chunks),
                },
                role: message.role.clone(),
                name: message.name.clone(),
                tool_call_id: message.tool_call_id.clone(),
            }
        })
        .collect()
}

pub(crate) fn media_parts<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
) -> impl Iterator<Item = &'a MessageChunk> {
    messages
        .into_iter()
        .flat_map(|message| match &message.body {
            MessageBody::Content {
                content: MessageContent::MultipleChunks(chunks),
            } => chunks.as_slice(),
            _ => &[],
        })
        .filter(|part| !matches!(part, MessageChunk::Text { .. }))
}

pub(crate) fn unsupported_media<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    available: impl FnOnce() -> Capabilities,
) -> Option<&'static str> {
    let mut media = media_parts(messages).peekable();
    media.peek()?;
    let available = available();
    media.find_map(|part| {
        let (capability, name) = match part {
            MessageChunk::ImageUrl { .. } => (Capabilities::IMAGES, "images"),
            MessageChunk::AudioPcm { .. } => (Capabilities::AUDIO, "audio input"),
            MessageChunk::Microphone => (Capabilities::MICROPHONE, "microphone input"),
            MessageChunk::Video { .. } => (Capabilities::VIDEO, "video input"),
            MessageChunk::Text { .. } => return None,
        };
        (!available.contains(capability)).then_some(name)
    })
}

/// Whether any message carries an image chunk.
pub fn messages_have_images(messages: &[Message]) -> bool {
    media_parts(messages).any(|part| matches!(part, MessageChunk::ImageUrl { .. }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::message::{MessageBody, Url};

    #[test]
    fn image_markers_stay_in_their_original_turns_without_exposing_paths() {
        let messages = vec![
            Message::user_with_images("first", ["file:///private/a.png".into()]),
            Message::assistant_structured("answer", None),
            Message::user_with_images("second", ["file:///private/b.png".into()]),
        ];
        let rendered = with_media_markers(&messages, "<image>");
        assert_eq!(rendered[0].text(), "first<image>");
        assert_eq!(rendered[1].text(), "answer");
        assert_eq!(rendered[2].text(), "second<image>");
        assert_eq!(rendered[0].role, "user");
        assert_eq!(rendered[2].role, "user");
        assert!(messages_have_images(&messages));
        assert!(!messages_have_images(&rendered));
    }

    #[test]
    fn detect_images() {
        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::MultipleChunks(vec![
                    MessageChunk::Text { text: "hi".into() },
                    MessageChunk::ImageUrl {
                        image_url: Url {
                            url: "file:///tmp/x.png".into(),
                        },
                    },
                ]),
            },
        }];
        assert!(messages_have_images(&msgs));
    }

    use std::io::Write;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        crc ^ 0xFFFF_FFFF
    }

    /// Minimal valid-header PNG declaring `w`×`h` with no real pixel data — a
    /// decompression bomb (tiny on disk, billions of pixels declared).
    fn bomb_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = b"IHDR".to_vec();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&crc32(&ihdr).to_be_bytes());
        out
    }

    fn valid_png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([1, 2, 3]));
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "pio_mu_{}_{}_{name}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
        p
    }

    #[test]
    fn inline_images_are_validated_and_returned_verbatim_in_memory() {
        use base64::{Engine, engine::general_purpose::STANDARD};

        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(16, 8)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        for (format, bytes) in [("png", valid_png(8, 8)), ("jpeg", jpeg.into_inner())] {
            let url = format!("data:image/{format};base64,{}", STANDARD.encode(&bytes));
            let (label, snapshot) = image_input(&url).unwrap();
            assert_eq!(label, "[image]");
            assert_eq!(snapshot.unwrap(), bytes);
            assert!(validate_image_path(&url).is_err());
        }
    }

    #[test]
    fn inline_images_reject_malformed_and_oversized_input_without_echoing_it() {
        use base64::{Engine, engine::general_purpose::STANDARD};

        for url in [
            "data:image/png;base64,private-bytes!".to_owned(),
            "data:image/png,private-bytes".to_owned(),
            "DATA:image/png;base64,private-bytes".to_owned(),
            "data:image/svg+xml;base64,private-bytes".to_owned(),
            "data:image/png;base64,".to_owned(),
            format!(
                "data:image/jpeg;base64,{}",
                STANDARD.encode(valid_png(4, 4))
            ),
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(valid_png(4097, 1))
            ),
            format!(
                "data:image/png;base64,{}",
                STANDARD.encode(bomb_png(65535, 65535))
            ),
        ] {
            for error in [
                image_input(&url).unwrap_err(),
                validate_image_path(&url).unwrap_err(),
            ] {
                let diagnostic = format!("{error} {error:?}");
                assert!(!diagnostic.contains("private-bytes"));
                assert!(!diagnostic.contains("data:"));
                assert!(!diagnostic.contains("iVBOR"));
            }
        }

        // The largest allowed encoded length can still represent one
        // excess byte when padding is absent. Enforce both limits.
        let mut url = String::from("data:image/png;base64,");
        url.extend(std::iter::repeat_n(
            'A',
            SNAPSHOT_LIMIT.div_ceil(3) as usize * 4,
        ));
        assert!(image_input(&url).unwrap_err().to_string().contains("8 MiB"));
        url.push('!');
        assert!(image_input(&url).unwrap_err().to_string().contains("8 MiB"));
    }

    #[test]
    fn validate_rejects_missing_path() {
        let r = validate_image_path("/no/such/file/xyz-12345.png");
        assert!(matches!(r, Err(ExecError::Io(_))));
    }

    #[test]
    fn validate_rejects_directory() {
        let r = validate_image_path(std::env::temp_dir().to_str().unwrap());
        assert!(r.is_err());
    }

    #[test]
    fn validate_rejects_dimension_bomb() {
        let p = temp_file("bomb.png", &bomb_png(100_000, 100_000));
        let r = validate_image_path(p.to_str().unwrap());
        std::fs::remove_file(&p).ok();
        let e = r.expect_err("bomb must be rejected before native decode");
        assert!(
            e.to_string().contains("decompression bomb") || e.to_string().contains("exceed"),
            "got: {e}"
        );
    }

    #[test]
    fn validate_accepts_image_url_from_public_path_converter() {
        // Spaces, a literal percent sign, # and Unicode must round-trip; on
        // Windows file:///C:/... must not become the invalid /C:/... path.
        let p = temp_file("image % # café.png", &valid_png(8, 8));
        let url = crate::types::message::to_file_url(p.to_str().unwrap());
        let (_, snapshot) = image_input(&url).unwrap();
        assert_eq!(snapshot.unwrap(), std::fs::read(&p).unwrap());
        let r = validate_image_path(&url);
        let resolved = r.expect("in-cap image must validate");
        assert_eq!(std::path::Path::new(&resolved), p);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn check_dimensions_caps() {
        assert!(check_dimensions("x", 8000, 8000).is_ok());
        assert!(check_dimensions("x", 10_000, 10_000).is_err());
        assert!(check_dimensions("x", 0, 5).is_err());
        assert!(check_dimensions("x", 70_000, 1).is_err());
    }
}
