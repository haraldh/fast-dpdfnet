//! Resolve or download the upstream Apache-2.0 DPDFNet baseline checkpoint from Hugging Face.

use std::path::{Path, PathBuf};

use crate::Error;

pub const HF_BASE_URL: &str = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main";
/// Path of the 16 kHz baseline checkpoint inside the Hugging Face repository.
pub const BASELINE_FILE: &str = "onnx/baseline.onnx";

/// `$FAST_DPDFNET_CACHE`, else `~/.cache/fast-dpdfnet`.
pub fn default_cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("FAST_DPDFNET_CACHE") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("fast-dpdfnet")
}

/// Return `model` if it is an existing file; for `"baseline"`, return the cached checkpoint,
/// downloading it first (with the `download` feature) if needed.
pub fn resolve_model(model: &str, cache_dir: Option<&Path>) -> Result<PathBuf, Error> {
    let p = Path::new(model);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if !matches!(
        model.trim().to_ascii_lowercase().as_str(),
        "baseline" | "dpdfnet_baseline"
    ) {
        return Err(Error::Input(format!(
            "{model:?} is neither an existing .onnx file nor \"baseline\""
        )));
    }
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_cache_dir);
    let dest = dir.join("hf_baseline.onnx");
    if dest.metadata().map(|m| m.len() > 100_000).unwrap_or(false) {
        return Ok(dest);
    }
    download(&format!("{HF_BASE_URL}/{BASELINE_FILE}"), &dest)?;
    Ok(dest)
}

#[cfg(feature = "download")]
fn download(url: &str, dest: &Path) -> Result<(), Error> {
    use std::io::Read;

    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", dest.display()));
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let mut resp = ureq::get(url)
        .header(
            "User-Agent",
            concat!("fast-dpdfnet-rs/", env!("CARGO_PKG_VERSION")),
        )
        .call()
        .map_err(|e| Error::Download(format!("{url}: {e}")))?;
    let mut bytes = Vec::new();
    resp.body_mut()
        .with_config()
        .limit(256 * 1024 * 1024)
        .reader()
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Download(format!("{url}: {e}")))?;
    let tmp = dest.with_extension("onnx.part");
    std::fs::write(&tmp, &bytes).map_err(io)?;
    std::fs::rename(&tmp, dest).map_err(io)?;
    Ok(())
}

#[cfg(not(feature = "download"))]
fn download(url: &str, _dest: &Path) -> Result<(), Error> {
    Err(Error::Download(format!(
        "built without the `download` feature; fetch {url} manually and pass its path"
    )))
}
