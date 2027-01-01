//! What the models' vision encoders share: the kernels around their matrix multiplies (vit.comp, vit_attn.comp), compiled
//! for an encoder's shape, and the staging of its weights. All have 16 heads.

use std::sync::Arc;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::Tensor;
use vk::{Buffer, Cmd, Context, Pipeline, PipelineOptions, Push};

use super::lin::Op;

pub const HEADS: usize = 16;

/// What the kernels are compiled for (vit.comp).
pub struct Shape {
    /// Width.
    pub e: usize,
    /// Exact GELU, not the tanh one.
    pub erf: bool,
    /// RoPE turns the pairs (2 i, 2 i + 1) of a head, not (i, i + half).
    pub adjacent: bool,
}

/// Rows a step works on: `rows` from `r0` on, the first `n` of them valid.
#[derive(Clone, Copy)]
pub struct Tile {
    pub r0: usize,
    pub n: usize,
    pub rows: usize,
}

impl Tile {
    pub fn all(n: usize) -> Self {
        Self { r0: 0, n, rows: n }
    }
}

pub struct Vit {
    e: usize,
    /// Head dimension, padded to a multiple of 16.
    pub hp: usize,
    steps: Arc<Pipeline>,
    attn: Arc<Pipeline>,
}

impl Vit {
    pub fn new(ctx: &Arc<Context>, s: Shape) -> Result<Self> {
        let (hd, hp) = (s.e / HEADS, (s.e / HEADS).next_multiple_of(16));
        let pipe = |name: &str, spv: &[u8], spec: Vec<u32>| Ok::<_, anyhow::Error>(Arc::new(Pipeline::new(ctx, name, spv, &PipelineOptions { spec, subgroup_size: Some(32) })?));
        Ok(Self {
            e: s.e,
            hp,
            steps: pipe("vit", shaders::VIT, vec![s.e as u32, hd as u32, hp as u32, s.erf as u32, s.adjacent as u32])?,
            attn: pipe("vit_attn", shaders::VIT_ATTN, vec![hd as u32, hp as u32])?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn op(&self, mode: u32, groups: [usize; 2], [x, y, b, w, o, aux]: [u64; 6], t: Tile, cols: usize, kp: usize, f: f32) -> Op {
        let push = Push::new().u64(x).u64(y).u64(b).u64(w).u64(o).u64(aux)
            .u32(t.n as u32).u32(cols as u32).u32(kp as u32).u32(mode).u32(t.r0 as u32).u32(t.rows as u32).f32(f);
        Op { pl: self.steps.clone(), groups: [groups[0] as u32, groups[1] as u32, 1], push }
    }

    /// o f16 = the layer norm of x f32 (without a bias: the RMS norm; `full`: o is f32), with 0 in invalid rows.
    pub fn norm(&self, x: u64, (w, b): (u64, u64), eps: f32, o: u64, t: Tile, full: bool) -> Op {
        self.op(0, [1, t.rows], [x, 0, b, w, o, 0], t, self.e, full as usize, eps)
    }
    /// x (the tile's rows) += y + bias b (or 0) + aux (rows as x's, or 0).
    pub fn add(&self, x: u64, y: u64, b: u64, aux: u64, t: Tile) -> Op {
        self.op(1, [self.e.div_ceil(256), t.n], [x, y, b, 0, 0, aux], t, self.e, 0, 0.0)
    }
    /// x (the tile's rows) = y + bias b (or 0) + aux, with 0 in invalid rows.
    pub fn set(&self, x: u64, y: u64, b: u64, aux: u64, t: Tile) -> Op {
        self.op(1, [self.e.div_ceil(256), t.rows], [x, y, b, 0, 0, aux], t, self.e, 1, 0.0)
    }
    /// o f16 (the tile's rows of `kp`) = gelu(y + bias b (or 0)), with 0 past `cols` and in invalid rows.
    pub fn gelu(&self, y: u64, b: u64, o: u64, t: Tile, cols: usize, kp: usize) -> Op {
        self.op(2, [kp.div_ceil(512), t.rows], [0, y, b, 0, o, 0], t, cols, kp, 0.0)
    }
    /// o f16 = silu(gate) * up, rows as `gelu`'s.
    pub fn swiglu(&self, gate: u64, up: u64, o: u64, t: Tile, cols: usize) -> Op {
        self.op(2, [cols.div_ceil(512), t.rows], [0, gate, 0, 0, o, up], t, cols, cols, 0.0)
    }
    /// y [][3 e] + b (or 0) -> `attend`'s q, k, v for `total` patches, turned by the angles `rope` (cos, sin); q times `scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv(&self, y: u64, b: u64, rope: u64, o: u64, t: Tile, total: usize, scale: f32) -> Op {
        self.op(3, [(3 * HEADS * self.hp / 2).div_ceil(256), t.n], [0, y, b, 0, o, rope], Tile { rows: total, ..t }, 0, 0, scale)
    }
    /// o f32 = y + b (or 0).
    pub fn bias(&self, y: u64, b: u64, o: u64, n: usize, cols: usize) -> Op {
        self.op(4, [cols.div_ceil(256), n], [0, y, b, 0, o, 0], Tile::all(n), cols, 0, 0.0)
    }
    /// o f32 (the tile's rows) = y / rms(y).
    pub fn rms(&self, y: u64, o: u64, t: Tile, cols: usize, eps: f32) -> Op {
        assert!(cols.is_multiple_of(256) && cols <= 8192);
        self.op(5, [1, t.n], [0, y, 0, 0, o, 0], t, cols, 0, eps)
    }
    /// o f16 [t.rows][4 e] = the 2 x 2 cells of x f16, patches in raster order, `gw` a row.
    pub fn shuffle(&self, x: u64, o: u64, t: Tile, gw: usize) -> Op {
        self.op(6, [(4 * self.e).div_ceil(256), t.rows], [x, 0, 0, 0, o, 0], Tile { r0: gw / 2, ..t }, 0, gw, 0.0)
    }
    /// Attention within the windows (x0, y0, w, h) of a grid of patches, `total` with padding, q, k, v as `qkv` leaves them
    /// -> o f16; scores times `scale`.
    pub fn attend(&self, cmd: &Cmd, qkv: u64, o: u64, total: usize, (gw, gh): (usize, usize), windows: &[(usize, usize, usize, usize)], scale: f32) {
        let part = (HEADS * total * self.hp * 2) as u64;
        for &(x0, y0, w, h) in windows {
            let push = Push::new().u64(qkv).u64(qkv + part).u64(qkv + 2 * part).u64(o)
                .u32(total as u32).u32(gw as u32).u32(gh as u32).u32(x0 as u32).u32(y0 as u32).u32(w as u32).u32(h as u32).f32(scale);
            cmd.dispatch(&self.attn, [(w * h).div_ceil(64) as u32, HEADS as u32, 1], &push.0);
        }
        cmd.barrier();
    }
}

/// f32 -> f16 bits, round to nearest even (normal range; smaller magnitudes flush to zero)
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, a) = (((b >> 16) & 0x8000) as u16, b & 0x7fff_ffff);
    if a < 0x3880_0000 {
        return sign;
    }
    let r = a + 0x0fff + ((a >> 13) & 1);
    sign | ((r >> 13) - (112 << 10)) as u16
}

pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers, viewed as their bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Lays tensors out in a host staging slot of `size` bytes at `base`, 256-byte aligned; each returns its offset in the slot.
pub struct Put<'a> {
    pub b: &'a Buffer,
    pub base: usize,
    pub size: usize,
    pub off: usize,
}

impl Put<'_> {
    pub fn bytes(&mut self, d: &[u8]) -> u64 {
        let at = self.off;
        self.off = (at + d.len()).next_multiple_of(256);
        assert!(self.off <= self.size, "vision stage over {} bytes", self.size);
        self.b.write(self.base + at, d);
        at as u64
    }
    /// an F32 vector
    pub fn vec(&mut self, t: &Tensor) -> Result<u64> {
        ensure!(t.ty == GgmlType::F32, "expected an F32 tensor");
        Ok(self.bytes(t.data))
    }
    /// a matrix as stored; rows padded with zeros to a multiple of 32 columns (the GEMM's K step); (offset, K)
    pub fn mat(&mut self, t: &Tensor) -> (u64, usize) {
        let (k, rb) = (t.cols(), t.ty.row_bytes(t.cols()));
        if k.is_multiple_of(32) {
            return (self.bytes(t.data), k);
        }
        let (kp, el) = (k.next_multiple_of(32), rb / k);
        let mut v = vec![0u8; t.rows() * kp * el];
        v.chunks_exact_mut(kp * el).zip(t.data.chunks_exact(rb)).for_each(|(o, r)| o[..rb].copy_from_slice(r));
        (self.bytes(&v), kp)
    }
}
