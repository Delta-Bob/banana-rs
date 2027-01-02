//! Read-only GGUF reader over memory maps (one or more split files).
//!
//! As with the safetensors reader, the maps are leaked: tensors are `&'static [u8]` views that live for the
//! whole process.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use crate::ggml::GgmlType;

#[derive(Clone, Debug)]
pub enum Value {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::Float(f) => Some(*f as f32),
            Value::Int(i) => Some(*i as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// One tensor: `dims[0]` is the row length (ggml `ne[0]`), so the data is `rows()` rows of `dims[0]`.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    pub data: &'static [u8],
}

impl Tensor {
    pub fn cols(&self) -> usize {
        self.dims[0]
    }
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product()
    }
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    /// each part's file and its whole mapping
    parts: Vec<(std::path::PathBuf, &'static [u8])>,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        ensure!(self.p + n <= self.b.len(), "GGUF header truncated");
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        let b = |s: &mut Self, n| -> Result<[u8; 8]> {
            let mut a = [0u8; 8];
            a[..n].copy_from_slice(s.take(n)?);
            Ok(a)
        };
        Ok(match ty {
            0 => Value::Int(self.take(1)?[0] as i128),
            1 => Value::Int(self.take(1)?[0] as i8 as i128),
            2 => Value::Int(u16::from_le_bytes(self.take(2)?.try_into()?) as i128),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into()?) as i128),
            4 => Value::Int(self.u32()? as i128),
            5 => Value::Int(self.u32()? as i32 as i128),
            6 => Value::Float(f32::from_le_bytes(b(self, 4)?[..4].try_into()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                Value::Arr((0..n).map(|_| self.value(et)).collect::<Result<_>>()?)
            }
            10 => Value::Int(self.u64()? as i128),
            11 => Value::Int(self.u64()? as i64 as i128),
            12 => Value::Float(f64::from_le_bytes(b(self, 8)?)),
            _ => bail!("unknown GGUF value type {ty}"),
        })
    }
}

impl Gguf {
    /// Tells the kernel that `data` (a view into a mapped file) is read at random: no readahead, so a page fault
    /// reads 4 KiB, not a window around it (which would evict other cached pages of a big lookup table).
    pub fn advise_random(data: &[u8]) {
        let page = 4096;
        let start = data.as_ptr() as usize / page * page;
        let len = data.as_ptr() as usize + data.len() - start;
        // SAFETY: an advice on pages of a live read-only mapping; it changes no contents
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_RANDOM) };
    }

    /// The file holding `data` (a view into one of the parts) and its offset there.
    pub fn locate(&self, data: &[u8]) -> Option<(&Path, u64)> {
        let a = data.as_ptr() as usize;
        self.parts.iter().find_map(|(p, m)| {
            let b = m.as_ptr() as usize;
            (b <= a && a + data.len() <= b + m.len()).then(|| (p.as_path(), (a - b) as u64))
        })
    }

    /// Evicts the pages of every tensor but `keep` from RAM: once a tensor is uploaded its mapped pages are dead
    /// weight that would push the PLE table and other files out of the page cache. Read-only file pages, so a
    /// later read just faults them back in.
    pub fn release_except(&self, keep: &[&[u8]]) {
        for t in self.tensors.values() {
            if keep.iter().any(|k| std::ptr::eq(k.as_ptr(), t.data.as_ptr())) {
                continue;
            }
            Self::release(t.data);
        }
    }

    /// Has Linux read `data` (a view into a mapped file), and that alone: around a page fault it reads megabytes, which in a
    /// random order is most of the work and pushes out what is still to be used. Returns at once.
    pub fn will_need(data: &[u8]) {
        let start = data.as_ptr() as usize / 4096 * 4096;
        let len = data.as_ptr() as usize + data.len() - start;
        // SAFETY: an advice on pages of a live read-only mapping
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_WILLNEED) };
    }

    /// Reads `data` (a view into a mapped file) into RAM and maps it; whether that worked.
    pub fn populate(data: &[u8]) -> bool {
        Self::will_need(data);
        let start = data.as_ptr() as usize / 4096 * 4096;
        let len = data.as_ptr() as usize + data.len() - start;
        // SAFETY: only faults pages of a live read-only mapping in
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_POPULATE_READ) == 0 }
    }

    /// Evicts the pages of `data` (a view into a mapped file) from RAM.
    pub fn release(data: &[u8]) {
        let start = data.as_ptr() as usize / 4096 * 4096;
        let len = data.as_ptr() as usize + data.len() - start;
        // SAFETY: an advice on pages of a live read-only mapping; it changes no contents
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_PAGEOUT) };
    }

    /// Opens a GGUF file; for a split model (`-00001-of-0000N.gguf`) every part is opened and merged.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut g = Self { meta: HashMap::new(), tensors: HashMap::new(), parts: Vec::new() };
        for p in split_parts(path)? {
            g.read_part(&p).with_context(|| format!("reading {}", p.display()))?;
        }
        Ok(g)
    }

    fn read_part(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path)?;
        // SAFETY: read-only map of a file we never write; leaked so views are 'static.
        let map: &'static [u8] = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f)? }));
        self.parts.push((path.to_path_buf(), map));
        let mut r = Rd { b: map, p: 0 };
        ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
        ensure!(r.u32()? == 3, "only GGUF v3 is supported");
        let (nt, nk) = (r.u64()?, r.u64()?);
        for _ in 0..nk {
            let k = r.str()?;
            let ty = r.u32()?;
            let v = r.value(ty)?;
            self.meta.entry(k).or_insert(v);
        }
        let align = self.meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
        let mut infos = Vec::with_capacity(nt as usize);
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            let dims = (0..nd).map(|_| r.u64().map(|d| d as usize)).collect::<Result<Vec<_>>>()?;
            let ty = GgmlType::from_id(r.u32()?)?;
            infos.push((name, dims, ty, r.u64()? as usize));
        }
        let base = r.p.next_multiple_of(align);
        for (name, dims, ty, off) in infos {
            let n: usize = dims.iter().product();
            ensure!(n % ty.block_len() == 0, "{name}: {n} elements is not a whole number of blocks");
            let len = n / ty.block_len() * ty.block_bytes();
            let s = base + off;
            ensure!(s + len <= map.len(), "{name}: data out of bounds");
            self.tensors.insert(name, Tensor { ty, dims, data: &map[s..s + len] });
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not found"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, key: &str) -> Result<&Value> {
        self.meta.get(key).with_context(|| format!("GGUF key {key} not found"))
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.meta(key)?.as_u64().with_context(|| format!("{key} is not an unsigned integer"))
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        Ok(self.u64(key)? as usize)
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        self.meta(key)?.as_f32().with_context(|| format!("{key} is not a number"))
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.meta(key)?.as_str().with_context(|| format!("{key} is not a string"))
    }

    pub fn arr(&self, key: &str) -> Result<&[Value]> {
        self.meta(key)?.as_arr().with_context(|| format!("{key} is not an array"))
    }

    pub fn u64s(&self, key: &str) -> Result<Vec<u64>> {
        self.arr(key)?.iter().map(|v| v.as_u64().with_context(|| format!("{key}: not an integer"))).collect()
    }

    pub fn strs(&self, key: &str) -> Result<Vec<&str>> {
        self.arr(key)?.iter().map(|v| v.as_str().with_context(|| format!("{key}: not a string"))).collect()
    }
}

/// `x-00001-of-00003.gguf` -> all three parts; anything else -> itself.
pub fn split_parts(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).context("bad model path")?;
    let Some(stem) = name.strip_suffix(".gguf") else { return Ok(vec![path.into()]) };
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    if let [total, "of", idx, prefix] = parts[..]
        && let (Ok(n), Ok(_)) = (total.parse::<usize>(), idx.parse::<usize>())
    {
        let w = total.len();
        return Ok((1..=n).map(|i| path.with_file_name(format!("{prefix}-{i:0w$}-of-{total}.gguf"))).collect());
    }
    Ok(vec![path.into()])
}
