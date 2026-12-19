use sha2::{Digest, Sha256};
use std::io::Read;

pub fn candidate(path: impl AsRef<std::path::Path>) -> gen2::planning::Candidate {
    let mut file = std::fs::File::open(&path).unwrap();
    let mut buf = vec![0; 256 * 1024];
    let mut digest = Sha256::new();
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    gen2::planning::Candidate::verified_local("fixture", path, digest.finalize().into()).unwrap()
}
