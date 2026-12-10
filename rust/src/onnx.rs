//! Minimal, dependency-free ONNX protobuf reader.
//!
//! Reads only what the runtime needs from a `ModelProto`: metadata properties, graph nodes
//! (name, op type, inputs, outputs) and float32 initializers. Everything else is skipped.

use std::collections::HashMap;
use std::path::Path;

use crate::Error;

/// A float32 initializer tensor.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

/// A graph node (only the fields needed for weight lookup).
#[derive(Debug, Clone, Default)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// The parts of an ONNX model used by the runtime.
#[derive(Debug, Default)]
pub struct OnnxModel {
    pub metadata: HashMap<String, String>,
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
}

impl OnnxModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Io(format!("reading {}: {e}", path.display())))?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut model = OnnxModel::default();
        let mut r = Reader::new(bytes);
        while let Some((field, wt)) = r.tag()? {
            match (field, wt) {
                (7, 2) => parse_graph(r.bytes()?, &mut model)?,
                (14, 2) => {
                    let (k, v) = parse_string_entry(r.bytes()?)?;
                    model.metadata.insert(k, v);
                }
                _ => r.skip(wt)?,
            }
        }
        Ok(model)
    }

    /// Fetch an initializer by name, checking its shape.
    pub fn tensor(&self, name: &str, dims: &[usize]) -> Result<&Tensor, Error> {
        let t = self
            .initializers
            .get(name)
            .ok_or_else(|| Error::Model(format!("missing initializer {name:?}")))?;
        if t.dims != dims {
            return Err(Error::Model(format!(
                "initializer {name:?} has shape {:?}, expected {dims:?}",
                t.dims
            )));
        }
        Ok(t)
    }

    /// Find a node by its exact name.
    pub fn node(&self, name: &str) -> Result<&Node, Error> {
        self.nodes
            .iter()
            .find(|n| n.name == name)
            .ok_or_else(|| Error::Model(format!("missing graph node {name:?}")))
    }

    /// Weight (input 1) and optional bias (input 2) of the named Conv node.
    pub fn conv_params(
        &self,
        node_name: &str,
        w_dims: &[usize],
    ) -> Result<(&Tensor, Option<&Tensor>), Error> {
        let n = self.node(node_name)?;
        if n.op_type != "Conv" {
            return Err(Error::Model(format!(
                "node {node_name:?} is {}, expected Conv",
                n.op_type
            )));
        }
        let w = self.tensor(
            n.inputs
                .get(1)
                .ok_or_else(|| Error::Model(format!("{node_name}: no weight")))?,
            w_dims,
        )?;
        let b = match n.inputs.get(2).filter(|s| !s.is_empty()) {
            Some(bn) => Some(self.tensor(bn, &[w_dims[0]])?),
            None => None,
        };
        Ok((w, b))
    }
}

fn parse_graph(bytes: &[u8], model: &mut OnnxModel) -> Result<(), Error> {
    let mut r = Reader::new(bytes);
    while let Some((field, wt)) = r.tag()? {
        match (field, wt) {
            (1, 2) => model.nodes.push(parse_node(r.bytes()?)?),
            (5, 2) => {
                if let Some((name, t)) = parse_tensor(r.bytes()?)? {
                    model.initializers.insert(name, t);
                }
            }
            _ => r.skip(wt)?,
        }
    }
    Ok(())
}

fn parse_node(bytes: &[u8]) -> Result<Node, Error> {
    let mut n = Node::default();
    let mut r = Reader::new(bytes);
    while let Some((field, wt)) = r.tag()? {
        match (field, wt) {
            (1, 2) => n.inputs.push(r.string()?),
            (2, 2) => n.outputs.push(r.string()?),
            (3, 2) => n.name = r.string()?,
            (4, 2) => n.op_type = r.string()?,
            _ => r.skip(wt)?,
        }
    }
    Ok(n)
}

/// Returns `None` for non-float32 tensors (shape constants etc.), which the runtime never needs.
fn parse_tensor(bytes: &[u8]) -> Result<Option<(String, Tensor)>, Error> {
    const FLOAT: u64 = 1;
    let mut dims = Vec::new();
    let mut data_type = 0u64;
    let mut name = String::new();
    let mut raw: Option<&[u8]> = None;
    let mut float_data = Vec::new();
    let mut external = false;
    let mut r = Reader::new(bytes);
    while let Some((field, wt)) = r.tag()? {
        match (field, wt) {
            (1, 0) => dims.push(r.varint()? as usize),
            (1, 2) => {
                let mut p = Reader::new(r.bytes()?);
                while !p.done() {
                    dims.push(p.varint()? as usize);
                }
            }
            (2, 0) => data_type = r.varint()?,
            (4, 5) => float_data.push(f32::from_bits(r.fixed32()?)),
            (4, 2) => {
                let b = r.bytes()?;
                float_data.extend(
                    b.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
            (8, 2) => name = r.string()?,
            (9, 2) => raw = Some(r.bytes()?),
            (14, 0) => external = r.varint()? == 1,
            _ => r.skip(wt)?,
        }
    }
    if data_type != FLOAT {
        return Ok(None);
    }
    if external {
        return Err(Error::Model(format!(
            "initializer {name:?} uses external data, which is not supported"
        )));
    }
    let data = match raw {
        Some(b) => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        None => float_data,
    };
    let expected: usize = dims.iter().product();
    if data.len() != expected {
        return Err(Error::Model(format!(
            "initializer {name:?}: {} values for shape {dims:?}",
            data.len()
        )));
    }
    Ok(Some((name, Tensor { dims, data })))
}

fn parse_string_entry(bytes: &[u8]) -> Result<(String, String), Error> {
    let (mut k, mut v) = (String::new(), String::new());
    let mut r = Reader::new(bytes);
    while let Some((field, wt)) = r.tag()? {
        match (field, wt) {
            (1, 2) => k = r.string()?,
            (2, 2) => v = r.string()?,
            _ => r.skip(wt)?,
        }
    }
    Ok((k, v))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn done(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn eof() -> Error {
        Error::Model("truncated ONNX protobuf".into())
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or_else(Self::eof)?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(Error::Model("varint too long in ONNX protobuf".into()))
    }

    fn tag(&mut self) -> Result<Option<(u64, u8)>, Error> {
        if self.done() {
            return Ok(None);
        }
        let t = self.varint()?;
        Ok(Some((t >> 3, (t & 7) as u8)))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(Self::eof)?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn bytes(&mut self) -> Result<&'a [u8], Error> {
        let n = self.varint()? as usize;
        self.take(n)
    }

    fn string(&mut self) -> Result<String, Error> {
        Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
    }

    fn fixed32(&mut self) -> Result<u32, Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip(&mut self, wt: u8) -> Result<(), Error> {
        match wt {
            0 => {
                self.varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.bytes()?;
            }
            5 => {
                self.take(4)?;
            }
            _ => return Err(Error::Model(format!("unsupported protobuf wire type {wt}"))),
        }
        Ok(())
    }
}
