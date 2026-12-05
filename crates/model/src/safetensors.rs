//! Minimal read-only safetensors reader over a memory map.
//!
//! The map is leaked on purpose: weights live for the whole process, and `&'static [u8]` views keep the
//! rest of the code free of lifetimes.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::quant::{bf16_to_f32, e4m3_to_f32, f16_to_f32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    U8,
    I8,
    I32,
    I64,
    Bool,
}

impl Dtype {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F8_E4M3" => Self::F8E4M3,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "BOOL" => Self::Bool,
            _ => bail!("unsupported safetensors dtype {s}"),
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F8E4M3 | Self::U8 | Self::I8 | Self::Bool => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: &'static [u8],
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Converts any floating-point tensor to f32 (exact for every supported dtype).
    pub fn to_f32(&self) -> Vec<f32> {
        let d = self.data;
        match self.dtype {
            Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            Dtype::BF16 => d.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            Dtype::F16 => d.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            Dtype::F8E4M3 => d.iter().map(|&b| e4m3_to_f32(b)).collect(),
            other => panic!("to_f32 on a {other:?} tensor"),
        }
    }

    pub fn to_i64(&self) -> Vec<i64> {
        let d = self.data;
        match self.dtype {
            Dtype::I32 => d.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            Dtype::I64 => d.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            Dtype::U8 => d.iter().map(|&b| b as i64).collect(),
            other => panic!("to_i64 on a {other:?} tensor"),
        }
    }
}

pub struct SafeTensors {
    tensors: HashMap<String, Tensor>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the file is opened read-only and not expected to change while the process runs.
        let map = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let bytes: &'static [u8] = Box::leak(Box::new(map));
        ensure!(bytes.len() >= 8, "{} is too small", path.display());
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        ensure!(8 + n <= bytes.len(), "bad header length in {}", path.display());
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n])?;
        let data = &bytes[8 + n..];
        let mut tensors = HashMap::new();
        for (name, info) in header.as_object().context("header is not an object")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = Dtype::parse(info["dtype"].as_str().context("dtype")?)?;
            let shape: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
            let off: [usize; 2] = serde_json::from_value(info["data_offsets"].clone())?;
            ensure!(off[0] <= off[1] && off[1] <= data.len(), "{name}: offsets out of range");
            let t = Tensor { dtype, shape, data: &data[off[0]..off[1]] };
            ensure!(t.numel() * dtype.size() == t.data.len(), "{name}: size does not match shape");
            tensors.insert(name.clone(), t);
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not found"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Loads a float tensor as f32 and checks its shape.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        ensure!(t.shape == shape, "{name}: shape {:?}, expected {:?}", t.shape, shape);
        Ok(t.to_f32())
    }
}
