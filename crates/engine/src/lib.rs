//! The GPU engine: Qwen4 (`qwen4`) and Muse Glimmer (`muse`), with the VRAM expert cache (`cache`) and the
//! recording helpers Qwen4 uses.

mod cache;
pub mod muse;
pub mod qwen4;

use vk::{Cmd, Pipeline, Push, Timestamps};

static ABLATION: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);

/// Directions of the residual stream for engines loaded from now on to remove (None: none), the same as editing the
/// weights (abliteration) but without touching the quantized weights. Qwen4: 1 to 4 orthonormal rows of 2048 f32,
/// projected out of the streams after every write to them. Muse: one row of 6656 f32, projected out of what every
/// attention and FFN adds to the stream.
pub fn set_ablation(rows: Option<Vec<u8>>) {
    *ABLATION.lock().unwrap() = rows;
}

/// Bump allocator over one byte buffer, 256-byte aligned.
#[derive(Default)]
struct Pack(Vec<u8>);

impl Pack {
    fn put(&mut self, bytes: &[u8]) -> u64 {
        let off = self.0.len().next_multiple_of(256);
        self.0.resize(off, 0);
        self.0.extend_from_slice(bytes);
        off as u64
    }
    fn f32(&mut self, v: &[f32]) -> u64 {
        self.put(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }
}

/// Bump allocator of device addresses in a scratch buffer.
struct Arena {
    base: u64,
    off: u64,
}

impl Arena {
    fn f32s(&mut self, n: usize) -> u64 {
        let a = self.base + self.off;
        self.off = (self.off + 4 * n as u64).next_multiple_of(256);
        a
    }
}

/// Records dispatches for `tn` tokens, each followed by a full barrier unless it runs alongside the next one.
struct Rec<'a, P> {
    cmds: &'a [Cmd],
    cur: std::cell::Cell<usize>,
    p: &'a P,
    prof: Option<&'a Timestamps>,
    labels: std::cell::RefCell<Vec<String>>,
    tn: usize,
}

impl<P> Rec<'_, P> {
    fn cmd(&self) -> &Cmd {
        &self.cmds[self.cur.get()]
    }
    fn go(&self, label: &str, pl: &Pipeline, groups: [u32; 3], push: Push, barrier: bool) {
        self.cmd().dispatch(pl, groups, &push.0);
        if barrier {
            self.cmd().barrier();
        }
        if let Some(ts) = self.prof {
            let mut l = self.labels.borrow_mut();
            l.push(label.to_string());
            self.cmd().timestamp(ts, l.len() as u32);
        }
    }
}
