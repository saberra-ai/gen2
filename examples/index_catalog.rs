//! Install a metadata index for a trusted C, Node or Python catalog.
use gen2::planning::CatalogIndex;
use serde::Deserialize;
use std::{fs::File, io::Read, path::PathBuf};

#[derive(Deserialize)]
struct Catalog {
    models: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    path: PathBuf,
    sha256: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [input, directory]: [PathBuf; 2] = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: index_catalog CATALOG.json INDEX_DIRECTORY")?;
    let mut bytes = Vec::new();
    File::open(input)?.take(1_048_577).read_to_end(&mut bytes)?;
    if bytes.len() > 1_048_576 {
        return Err("catalog exceeds 1 MiB".into());
    }
    let catalog: Catalog = serde_json::from_slice(&bytes)?;
    let models = catalog
        .models
        .into_iter()
        .map(|entry| {
            let mut digest = [0; 32];
            hex::decode_to_slice(entry.sha256, &mut digest)?;
            Ok::<_, hex::FromHexError>((entry.path, digest))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let digest = CatalogIndex::install(&directory, models)?;
    let mut config: serde_json::Value = serde_json::from_slice(&bytes)?;
    config["index"] = serde_json::json!({
        "directory": directory.canonicalize()?,
        "sha256": hex::encode(digest)
    });
    println!("{}", serde_json::to_string_pretty(&config)?);
    Ok(())
}
