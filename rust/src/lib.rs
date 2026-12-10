//! Native Rust streaming runtime for [Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet)
//! speech enhancement.
//!
//! Loads the upstream `baseline.onnx` checkpoint directly (no ONNX Runtime, no Python, no export
//! step) and runs the network natively with dynamic batch size `B` (concurrent streams) and chunk
//! length `T` (10 ms frames).
//!
//! ```no_run
//! use fast_dpdfnet::FastDpdfNet;
//!
//! let engine = FastDpdfNet::from_onnx_file("baseline.onnx")?;
//!
//! // Offline: whole recording, delay-compensated.
//! let clean = engine.enhance(&vec![0.0; 16000], 16000, 16000)?;
//!
//! // Streaming: 100 ms chunks of one stream.
//! let mut st = engine.create_stream();
//! let out = engine.process_chunk(&[0.0; 1600], &mut st, 16000, 16000)?;
//!
//! // Batched streams sharing one network pass.
//! let (mut a, mut b) = (engine.create_stream(), engine.create_stream());
//! let outs = engine.process_batch(&[&[0.0; 320], &[0.0; 320]], &mut [&mut a, &mut b], 8000, 16000)?;
//! # Ok::<(), fast_dpdfnet::Error>(())
//! ```

pub mod dsp;
pub mod hub;
mod kernels;
mod model;
pub mod onnx;
mod streamer;

pub use streamer::{FastDpdfNet, StreamState};

/// Errors returned by this crate.
#[derive(Debug)]
pub enum Error {
    Io(String),
    Model(String),
    Input(String),
    Download(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Model(m) => write!(f, "model error: {m}"),
            Error::Input(m) => write!(f, "invalid input: {m}"),
            Error::Download(m) => write!(f, "download error: {m}"),
        }
    }
}

impl std::error::Error for Error {}
