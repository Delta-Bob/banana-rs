//! The GPU engine: Qwen4 (`qwen4`), Muse Glimmer (`muse`) and NemoChonk (`nemochonk`), with the VRAM expert cache (`cache`) and the
//! recording helpers Qwen4 uses.

mod blocks;
mod cache;
mod convo;
mod lin;
pub mod muse;
pub mod nemochonk;
mod pack;
pub mod qwen4;
mod vit;

use vk::{Cmd, Pipeline, Push, Timestamps};

static ABLATION: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);

/// Directions of the residual stream for engines loaded from now on to remove (None: none), the same as editing the
/// weights (abliteration) but without touching the quantized weights. Qwen4: 1 to 4 orthonormal rows of 2048 f32,
/// projected out of the streams after every write to them. Muse: one row of 6656 f32, projected out of what every
/// attention and FFN adds to the stream.
pub fn set_ablation(rows: Option<Vec<u8>>) {
    *ABLATION.lock().unwrap() = rows;
}

/// Whether Qwen4 engines loaded from now on read their whole n-gram table (10.7 GiB) into RAM, with the experts
/// that then no longer fit there kept in VRAM: for an SSD whose random reads stall.
pub static NGRAM_RAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The `q4.glsl` type id of a ggml type.
fn ty_id(t: model::ggml::GgmlType) -> anyhow::Result<u32> {
    use model::ggml::GgmlType;
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q4K => 4,
        GgmlType::Q5K => 5,
        GgmlType::Q6K => 6,
        GgmlType::IQ4XS => 7,
        GgmlType::IQ2XXS => 8,
        GgmlType::IQ2XS => 9,
        GgmlType::IQ2S => 10,
        GgmlType::IQ3XXS => 11,
        GgmlType::IQ3S => 12,
        GgmlType::IQ1M => 13,
        GgmlType::Q4_1 => 14,
        GgmlType::MXFP4 => 15,
        GgmlType::IQ4NL => anyhow::bail!("IQ4_NL matrices are not supported on the GPU"),
    })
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
    /// Steps of something that nothing here needs: each runs next to a barrier's last dispatch, in turn. With what is set once it is done.
    side: std::cell::RefCell<std::collections::VecDeque<SideOp<'a>>>,
}

type SideOp<'a> = (Box<dyn Fn(&Cmd) + 'a>, Option<&'a vk::HostEvent>);

impl<P> Rec<'_, P> {
    fn cmd(&self) -> &Cmd {
        &self.cmds[self.cur.get()]
    }
    fn op(&self, label: &str, op: lin::Op, barrier: bool) {
        self.go(label, &op.pl, op.groups, op.push, barrier);
    }
    fn go(&self, label: &str, pl: &Pipeline, groups: [u32; 3], push: Push, barrier: bool) {
        let side = if barrier { self.side.borrow_mut().pop_front() } else { None };
        if let Some((f, _)) = &side {
            f(self.cmd());
        }
        self.cmd().dispatch(pl, groups, &push.0);
        if barrier {
            self.cmd().barrier();
            if let Some((_, Some(e))) = side {
                self.cmd().set_host(e);
            }
        }
        if let Some(ts) = self.prof {
            let mut l = self.labels.borrow_mut();
            l.push(label.to_string());
            self.cmd().timestamp(ts, l.len() as u32);
        }
    }
}
