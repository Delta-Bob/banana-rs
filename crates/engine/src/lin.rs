//! The linear layer of every model: matrices in any weight format the kernels read, and the one place that picks and
//! tunes the kernel of a product. A model says what to multiply; `Kernels` turns that into dispatches (`Op`):
//!  - `gemm`: many rows (prefill), or up to `FEW` rows of int8 input (a decode step of `Fmt::Int4` or `Int8` weights);
//!  - `mv`: a decode step on GGUF weights and f32 input, with the pro- and epilogues of q4_mv.comp.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::Tensor;
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push};

use super::{Pack, ty_id};

const WAVE: u32 = 32;
/// Rows the decode GEMM (vgemm8) takes at once.
pub const FEW: usize = 64;

/// log2 of the most lanes that share a row in nc_mv.comp: more rows in flight hide the decoding (32 lanes: 4% more per step).
const LANES: u32 = 3;

/// `gemm` flags: y is f16 instead of f32; add to y (f32). Only for weights that take int8 input.
/// The other GGUF weights take HALF too, and RELU2: y = f16 relu(16 tanh(y / 16))^2.
pub const HALF: u32 = 1;
pub const ADD: u32 = 2;
pub const RELU2: u32 = 4;
/// In tiles of 512 rows if it can (q4_gemm_dense.comp): the same sums, faster for some shapes.
pub const TALL: u32 = 8;

/// `mv` modes (see q4_mv.comp)
pub const PLAIN: u32 = 0;
pub const HC_DOWN: u32 = 1;
pub const HC_UP: u32 = 2;
pub const COMBINE: u32 = 3;
/// plain, then the last workgroup runs the router top-k
pub const ROUTER: u32 = 4;
/// plain, then each token's argmax
pub const OUTPUT: u32 = 5;
/// Flag: q4_mv's shared activation layout for several rows, where k allows it.
pub const BATCHED: u32 = 16;

#[derive(Clone, Copy, PartialEq)]
pub enum Fmt {
    /// 4-bit codes, and a scale and offset per 256 values at `h` (gemm8.glsl)
    Int4,
    /// int8, and a scale per 256 values at `h`
    Int8,
    /// GGUF blocks (`gpu_rows`), by q4.glsl type id
    Gguf(u32),
}

/// Rows `r0 .. r0 + n` of a matrix, in one format.
#[derive(Clone)]
pub struct Part {
    pub fmt: Fmt,
    pub w: u64,
    pub h: u64,
    pub n: usize,
    pub r0: usize,
}

/// An [n][k] matrix; its rows may come in parts of different formats.
#[derive(Clone)]
pub struct Lin {
    pub k: usize,
    pub parts: Vec<Part>,
}

impl Lin {
    pub fn one(fmt: Fmt, w: u64, h: u64, n: usize, k: usize) -> Self {
        Self { k, parts: vec![Part { fmt, w, h, n, r0: 0 }] }
    }
    pub fn gguf(ty: GgmlType, w: u64, n: usize, k: usize) -> Self {
        Self::one(Fmt::Gguf(ty_id(ty).expect("a type of the GPU")), w, 0, n, k)
    }
    /// Concatenates the rows of `ts` (same column count); consecutive tensors of one type share a part.
    pub fn new(pk: &mut Pack, ts: &[&Tensor]) -> Result<Self> {
        Self::pack(pk, ts, false)
    }
    /// `new`, with f32 weights as bf16 if that holds all of them exactly.
    pub fn narrow(pk: &mut Pack, ts: &[&Tensor]) -> Result<Self> {
        Self::pack(pk, ts, true)
    }
    fn pack(pk: &mut Pack, ts: &[&Tensor], narrow: bool) -> Result<Self> {
        let k = ts[0].cols();
        let mut lin = Self { k, parts: Vec::new() };
        for ts in ts.chunk_by(|a, b| a.ty == b.ty) {
            let mut b = Vec::new();
            for t in ts {
                ensure!(t.cols() == k, "column mismatch");
                gpu_rows(t, 0, t.rows(), &mut b);
            }
            let n = ts.iter().map(|t| t.rows()).sum();
            let mut ty = ts[0].ty;
            if narrow && ty == GgmlType::F32 && b.chunks_exact(4).all(|v| v[0] | v[1] == 0) {
                (ty, b) = (GgmlType::BF16, b.chunks_exact(4).flat_map(|v| [v[2], v[3]]).collect());
            }
            lin.parts.push(Part { fmt: Fmt::Gguf(ty_id(ty)?), w: pk.put(&b), h: 0, n, r0: lin.n() });
        }
        Ok(lin)
    }
    pub fn f32(pk: &mut Pack, v: &[f32], k: usize) -> Self {
        Self::gguf(GgmlType::F32, pk.f32(v), v.len() / k, k)
    }
    pub fn n(&self) -> usize {
        self.parts.iter().map(|p| p.n).sum()
    }
    pub fn rebase(&mut self, base: u64) {
        for p in &mut self.parts {
            p.w += base;
            p.h += base;
        }
    }
    /// Rows `r0 .. r0 + n` of an `Int4` matrix.
    pub fn rows(&self, r0: usize, n: usize) -> Self {
        let [Part { fmt: Fmt::Int4, w, h, .. }] = self.parts[..] else { panic!("rows of an Int4 matrix only") };
        Self::one(Fmt::Int4, w + (r0 * self.k / 2) as u64, h + (r0 * self.k / 64) as u64, n, self.k)
    }
    /// All Q8_0: `gemm` takes int8 input alone, and can write f16.
    pub fn is_q8(&self) -> bool {
        self.k % 256 == 0 && self.parts.iter().all(|p| p.fmt == Q8)
    }
    /// `gemm` can use int8 input.
    pub fn any_q8(&self) -> bool {
        self.k % 256 == 0 && self.parts.iter().any(|p| p.fmt == Q8)
    }
}

const Q8: Fmt = Fmt::Gguf(3);

/// The rows [m][k] that `gemm` multiplies, in the forms there are (0: not there): f16, and int8 with a scale per row
/// and 256 columns ([k / 256][m rounded up to 16s or 256s] f32). `Int4` and `Int8` weights need the int8 form, Q8_0
/// ones prefer it, all others need f16.
#[derive(Clone, Copy)]
pub struct Input {
    pub f16: u64,
    pub a8: u64,
    pub scales: u64,
}

impl Input {
    pub fn f16(at: u64) -> Self {
        Self { f16: at, a8: 0, scales: 0 }
    }
}

/// Bytes that the scales of `m` int8 rows of k columns take, with the sums `gemm` puts after them (a8_sums.comp).
pub const fn scale_bytes(k: usize, m: usize) -> usize {
    m * (k / 64 + (k / 128).next_multiple_of(16) * 4)
}

/// A dispatch to record.
pub struct Op {
    pub pl: Arc<Pipeline>,
    pub groups: [u32; 3],
    pub push: Push,
}

impl Op {
    /// Records it, and a barrier.
    pub fn record(&self, cmd: &Cmd) {
        self.push(cmd);
        cmd.barrier();
    }
    /// Records it alone.
    pub fn push(&self, cmd: &Cmd) {
        cmd.dispatch(&self.pl, self.groups, &self.push.0);
    }
}

type Key = (&'static str, [u32; 5]);

pub struct Kernels {
    ctx: Arc<Context>,
    /// by name and specialization, made when first needed
    pipes: Mutex<HashMap<Key, Arc<Pipeline>>>,
    /// the IQ codebooks (q4.glsl's q4_grid)
    pub grid: Buffer,
}

impl Kernels {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        let grid = Buffer::new(ctx, model::ggml::IQ_GRIDS.len() as u64, Mem::Rebar)?;
        grid.write(0, &model::ggml::IQ_GRIDS[..]);
        Ok(Self { ctx: ctx.clone(), pipes: Default::default(), grid })
    }

    pub(crate) fn pipe(&self, name: &'static str, spv: &[u8], s: [u32; 5]) -> Arc<Pipeline> {
        self.pipes.lock().unwrap().entry((name, s)).or_insert_with(|| {
            let opts = PipelineOptions { spec: vec![s[0], s[1], s[2], s[3], s[4], 0, 0, WAVE], subgroup_size: Some(WAVE) };
            Arc::new(Pipeline::new(&self.ctx, name, spv, &opts).unwrap_or_else(|e| panic!("{name}: {e:#}")))
        }).clone()
    }

    /// The f16 GEMM for GGUF weights of a type, with all its modes (q4_gemm.comp).
    pub fn f16_gemm(&self, ty: u32) -> Arc<Pipeline> {
        self.pipe("q4_gemm", shaders::Q4_GEMM, [ty, 0, 0, 0, 0])
    }

    /// The int8 form of `m` f16 rows of k columns.
    pub fn to_i8(&self, x: Input, k: usize, m: usize) -> Op {
        let push = Push::new().u64(x.f16).u64(x.a8).u64(x.scales).u32(k as u32).u32(m.next_multiple_of(256) as u32);
        Op { pl: self.pipe("to_i8", shaders::TO_I8, [0; 5]), groups: [(k / 256) as u32, m as u32, 1], push }
    }

    /// `to_i8`, but the scales of a row come together, as `gemm_i8` takes them.
    pub fn to_i8_rows(&self, x: Input, k: usize, m: usize) -> Op {
        let push = Push::new().u64(x.f16).u64(x.a8).u64(x.scales).u32(k as u32).u32(0);
        Op { pl: self.pipe("to_i8", shaders::TO_I8, [1, 0, 0, 0, 0]), groups: [(k / 256) as u32, m as u32, 1], push }
    }

    /// The weights [n][k] of a part as int8 at `w`, and their scales behind them (nc_unpack.comp): for `gemm_i8`.
    pub fn unpack(&self, part: &Part, k: usize, w: u64) -> Op {
        let Fmt::Gguf(ty) = part.fmt else { panic!("unpack takes GGUF weights") };
        let push = Push::new().u64(part.w).u64(w).u64(w + (part.n * k) as u64).u64(self.grid.addr).u32(k as u32);
        Op { pl: self.pipe("nc_unpack", shaders::NC_UNPACK, [ty, 0, 0, 0, 0]), groups: [(k / 256) as u32, part.n.div_ceil(4) as u32, 1], push }
    }

    /// `gemm` of int8 rows of `to_i8_rows` by `unpack`ed weights [n][k]; `flags`: 0 or RELU2. Writes up to the next 16 rows.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8(&self, w: u64, (n, k): (usize, usize), x: Input, m: usize, y: u64, ldy: usize, flags: u32) -> Op {
        let push = Push::new().u64(x.a8).u64(x.scales).u64(w).u64(w + (n * k) as u64).u64(y).u32(m as u32).u32(n as u32).u32(k as u32).u32(ldy as u32).u64(0).u64(0).u64(0);
        Op { pl: self.pipe("nc_gemm_i8", shaders::NC_GEMM_I8, [if flags & RELU2 != 0 { 3 } else { 0 }, 0, 256, 0, 0]), groups: [m.div_ceil(256) as u32, n.div_ceil(128) as u32, 1], push }
    }

    /// Half of NemoChonk's experts for `tiles` of a list of assignments (nc_gemm_i8.comp), by weights [n][k] that `unpack` left every
    /// `each` bytes from `w` on: `up`, latent -> relu(..)^2, int8 rows in the list's order with their scales at `ys`; else those (`x`) -> f16
    /// latent [assignment][n].
    #[allow(clippy::too_many_arguments)]
    pub fn experts_i8(&self, up: bool, (w, each): (u64, usize), (n, k): (usize, usize), x: Input, y: u64, ys: u64, list: u64, (tiles, count): (u64, usize)) -> Op {
        let push = Push::new().u64(x.a8).u64(x.scales).u64(w).u64(each as u64).u64(y).u32(0).u32(n as u32).u32(k as u32).u32(n as u32).u64(ys).u64(list).u64(tiles);
        Op { pl: self.pipe("nc_gemm_i8", shaders::NC_GEMM_I8, if up { [1, 1, 256, 0, 0] } else { [2, 1, 128, 0, 0] }), groups: [count as u32, n.div_ceil(128) as u32, 1], push }
    }

    /// y [m][ldy] = x * lin^T, a dispatch per part. They write disjoint columns. Int8 input is worked on (and y written)
    /// up to the next 16 or 256 rows. In turn: the second may need the first.
    pub fn gemm(&self, lin: &Lin, x: Input, m: usize, y: u64, ldy: usize, flags: u32) -> impl Iterator<Item = Op> {
        let sums = (m > FEW && lin.parts.iter().any(|p| p.fmt == Fmt::Int4)).then(|| {
            let m = m.next_multiple_of(256) as u32;
            Op { pl: self.pipe("a8_sums", shaders::A8_SUMS, [0; 5]), groups: [m, 1, 1], push: Push::new().u64(x.a8).u64(x.scales).u32(lin.k as u32).u32(m) }
        });
        sums.into_iter().chain(self.gemm_cols(lin, (0, lin.k), x, m, y, ldy, flags))
    }

    /// `gemm` with only the columns `k0 .. k0 + kl` of x and the matrix (whole blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_cols(&self, lin: &Lin, (k0, kl): (usize, usize), x: Input, m: usize, y: u64, ldy: usize, flags: u32) -> impl Iterator<Item = Op> {
        lin.parts.iter().map(move |p| {
            let (n, k, whole) = (p.n, lin.k, kl == lin.k);
            let y = y + ((if flags & (HALF | RELU2) != 0 { 2 } else { 4 }) * p.r0) as u64;
            let int8 = |w: u64, m: usize| {
                Push::new().u64(x.a8 + k0 as u64).u64(x.scales + (4 * (k0 / 256) * m) as u64).u64(w).u64(p.h).u64(y)
                    .u32(n as u32).u32(kl as u32).u32(ldy as u32).u32(m as u32).u32(flags).u32(k as u32)
            };
            let ty = match p.fmt {
                Fmt::Int4 | Fmt::Int8 if m <= FEW => {
                    assert!(x.a8 != 0 && whole);
                    // narrow and deep shapes need more workgroups to keep the memory busy: measured ones get a k split
                    let (bits, split) = match (p.fmt, k) {
                        (Fmt::Int8, _) => (8, 1),
                        (_, 4096) if m <= 32 => (4, 4),
                        (_, 4096) => (4, 2), // all that fits shared memory
                        (_, 19968) => (4, 2),
                        _ => (4, 1),
                    };
                    let m = m.next_multiple_of(16);
                    let pl = self.pipe("vgemm8", shaders::VGEMM8, [bits, split, (m / 16) as u32, 0, 0]);
                    return Op { pl, groups: [n.div_ceil(256) as u32 * split, 1, 1], push: int8(p.w, m) };
                }
                Fmt::Int8 => panic!("Int8 weights take up to {FEW} rows"),
                Fmt::Gguf(ty) if p.fmt != Q8 || x.a8 == 0 || kl % 256 != 0 => ty,
                _ => {
                    assert!(x.a8 != 0 && (whole || p.fmt == Q8));
                    let m = m.next_multiple_of(256);
                    let pl = self.pipe("gemm8", shaders::GEMM8, [(p.fmt == Q8) as u32, 0, 0, 0, 0]);
                    let w = if whole { p.w } else { p.w + gpu_row_bytes(GgmlType::Q8_0, k0) as u64 };
                    return Op { pl, groups: [(m / 256) as u32, n.div_ceil(128) as u32, 1], push: int8(w, m) };
                }
            };
            assert!(x.f16 != 0 && flags & ADD == 0, "these weights take f16 rows");
            let mode = gemm_mode(flags);
            let push = Push::new().u64(x.f16 + 2 * k0 as u64).u64(p.w + gpu_row_bytes(ty_of(ty), k0) as u64).u64(y).u64(0).u64(0).u64(0)
                .u32(m as u32).u32(n as u32).u32(k as u32).u32(mode).u32(ldy as u32).u32(0).u32(if whole { 0 } else { kl as u32 }).u64(self.grid.addr);
            // Full rows and aligned 16-column fragments can load and store directly. The general kernel retains all tail,
            // split-K and expert-list handling.
            let dense = whole && mode == 0 && m % 256 == 0 && n % 16 == 0 && ldy % 4 == 0 && y % 16 == 0;
            let tall = dense && flags & TALL != 0 && m % 512 == 0;
            let pl = if dense { self.pipe("q4_gemm_dense", shaders::Q4_GEMM_DENSE, [ty, tall as u32, 0, 0, 0]) } else { self.f16_gemm(ty) };
            Op { pl, groups: [n.div_ceil(64) as u32, m.div_ceil(256 << tall as usize) as u32, 1], push }
        })
    }

    /// `gemm` for a few rows of f16 input on GGUF weights, faster than it up to about 4 (nc_mv.comp).
    pub fn few(&self, lin: &Lin, a: u64, m: usize, y: u64, ldy: usize, flags: u32) -> impl Iterator<Item = Op> {
        let mode = gemm_mode(flags);
        lin.parts.iter().map(move |p| {
            let Fmt::Gguf(ty) = p.fmt else { panic!("few takes GGUF weights") };
            let y = y + (if mode == 0 { 4 } else { 2 } * p.r0) as u64;
            self.few_op(ty, (p.n, lin.k), (1, m), Push::new().u64(a).u64(p.w).u64(y).u64(0).u64(0), [mode, ldy as u32, 0, 1])
        })
    }

    /// nc_mv.comp, or nc_mvi.comp, on matrices [n][k], for `rows` = (columns of workgroups, rows each); `push`: its addresses, `rest`: what follows n and k.
    pub fn few_op(&self, ty: u32, (n, k): (usize, usize), rows: (usize, usize), push: Push, rest: [u32; 4]) -> Op {
        // log2 of a row's lanes, measured. Not by the rows at once: the lanes set the order of the sums, and a drafted token must come
        // out as it would alone.
        let most = match ty {
            8 | 9 if n <= 768 => 5,
            12 if n <= 768 => 3,
            _ => LANES,
        };
        let lanes = (k / 64).trailing_zeros().min(most);
        let push = rest.iter().fold(push.u64(self.grid.addr).u32(n as u32).u32(k as u32), |p, &v| p.u32(v));
        if k == 768 && (8..=11).contains(&ty) { // (experts)
            return Op { pl: self.pipe("nc_mvu", shaders::NC_MVU, [ty, rows.1 as u32, 4, k as u32, 0]), groups: [n.div_ceil(64) as u32, rows.0 as u32, 1], push };
        }
        // the codebook formats in integers: decoding them to floats is slower than the memory
        let pl = match ty {
            8..=13 if k % 256 == 0 && k <= 4096 => self.pipe("nc_mvi", shaders::NC_MVI, [ty, rows.1 as u32, 1 << most, k as u32, 0]),
            _ => self.pipe("nc_mv", shaders::NC_MV, [ty, rows.1 as u32, 1 << most, 0, 0]),
        };
        Op { pl, groups: [n.div_ceil(256 >> lanes) as u32, rows.0 as u32, 1], push }
    }

    /// Decode: y = x * lin^T for `nt` tokens of f32 input on GGUF weights, a dispatch per part (they write disjoint rows,
    /// at y[t] + first row). `mode`, `a` and `st` as in q4_mv.comp: `st` = the per-token strides of a2 and a3 in combine
    /// mode, in plain mode st[0] = y's (0: the matrix's rows).
    #[allow(clippy::too_many_arguments)]
    pub fn mv(&self, lin: &Lin, nt: usize, mode: u32, x: u64, y: u64, a: [u64; 4], st: [u32; 2], eps: f32) -> impl Iterator<Item = Op> {
        let sg = WAVE as usize;
        // HC down products of several rows reuse their normalized tile. Two-row Q8_0 projections use a whole wave (32
        // lanes a row); the other formats, and the large output head, keep eight (their decode is dearer per
        // byte, and more rows in flight hide it: GSQ's mixed K/IQ quants verify 0.6 ms a step faster).
        let bat = nt > 1 && (mode & BATCHED != 0 && lin.k % 2048 == 0 || mode == HC_DOWN);
        let mode = mode & !BATCHED;
        assert!(mode == PLAIN || lin.parts.len() == 1, "only plain products take mixed formats");
        // the residual width of the hyper-connection modes, and the columns a row's lanes share
        let (d, ks) = match mode {
            HC_DOWN => (lin.k / 4, lin.k / 4),
            HC_UP => (lin.n() / 4, 256),
            _ => (lin.n(), lin.k),
        };
        let lds = match mode {
            _ if bat => (if nt > 3 { 1088 } else { 2176 }) * nt as u32,
            HC_DOWN | HC_UP => 2176,
            _ => 64,
        };
        let ys = if st[0] > 0 { st[0] } else { lin.n() as u32 }; // plain
        lin.parts.iter().map(move |p| {
            let Fmt::Gguf(ty) = p.fmt else { panic!("mv takes GGUF weights; Int4 and Int8 ones go through gemm") };
            let wide = bat && nt == 2 && mode != OUTPUT && p.fmt == Q8;
            let tpr = match mode {
                _ if wide => 32,
                _ if bat => 8,
                HC_UP => sg / 4,
                _ => sg,
            }.min(ks / 64);
            let per = (256 / sg) * (sg / tpr); // rows per workgroup
            let push = Push::new().u64(p.w).u64(x).u64(y + 4 * p.r0 as u64).u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3])
                .u32(p.n as u32).u32(lin.k as u32).u32(d as u32).u32(256).f32(eps).u32(st[0]).u32(st[1]).u32(ys);
            let pl = self.pipe("q4_mv", shaders::Q4_MV, [ty, mode, nt as u32, lds, if wide { 2 } else { bat as u32 }]);
            Op { pl, groups: [p.n.div_ceil(per) as u32, if mode == HC_DOWN { 4 } else { 1 }, 1], push }
        })
    }
}

/// The mode of q4_gemm.comp and nc_mv.comp.
fn gemm_mode(flags: u32) -> u32 {
    if flags & RELU2 != 0 { 3 } else if flags & HALF != 0 { 2 } else { 0 }
}

/// The ggml type of a `q4.glsl` type id.
fn ty_of(id: u32) -> GgmlType {
    use GgmlType::*;
    [F32, F16, BF16, Q8_0, Q4K, Q5K, Q6K, IQ4XS, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1M, Q4_1, MXFP4][id as usize]
}

/// Rows r0 .. r0 + n of a matrix in the GPU layout: Q6_K blocks get 6 pad bytes at the end, IQ3_S blocks move their
/// f16 scale from the front to the back and get 2 pad bytes (112: every field aligned), the rest are as stored.
pub fn gpu_rows(t: &Tensor, r0: usize, n: usize, out: &mut Vec<u8>) {
    let rb = t.ty.row_bytes(t.cols());
    let src = &t.data[r0 * rb..(r0 + n) * rb];
    match t.ty {
        GgmlType::Q6K => src.chunks_exact(210).for_each(|b| out.extend_from_slice(&[b, &[0; 6]].concat())),
        GgmlType::IQ3S => src.chunks_exact(110).for_each(|b| {
            out.extend_from_slice(&b[2..]);
            out.extend_from_slice(&[b[0], b[1], 0, 0]);
        }),
        GgmlType::MXFP4 => src.chunks_exact(136).for_each(|b| out.extend_from_slice(&mxfp4(b))),
        _ => out.extend_from_slice(src),
    }
}

/// 256 MXFP4 values: the 8 exponents, then the codes.
pub fn mxfp4(b: &[u8]) -> [u8; 136] {
    let mut o = [0; 136];
    for (i, b) in b.chunks_exact(17).enumerate() {
        o[i] = b[0];
        o[8 + 16 * i..][..16].copy_from_slice(&b[1..]);
    }
    o
}

pub fn gpu_row_bytes(t: GgmlType, k: usize) -> usize {
    let pad = match t {
        GgmlType::Q6K => 6,
        GgmlType::IQ3S => 2,
        _ => 0,
    };
    t.row_bytes(k) / t.block_bytes() * (t.block_bytes() + pad)
}


#[cfg(test)]
mod tests {
    use super::*;
    use model::quant::{f16_to_f32, f32_to_f16};

    /// The decode GEMM at every row count and split, and the prefill one, against the CPU (no model needed).
    #[test]
    fn int8_gemms() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let p = Kernels::new(&ctx)?;
        let (n, bytes) = (512, |fmt, k| if fmt == Fmt::Int4 { k / 2 } else { k });
        for (fmt, k) in [(Fmt::Int4, 6656), (Fmt::Int4, 4096), (Fmt::Int4, 19968), (Fmt::Int8, 6656)] {
            for m in [16, 32, 48, 64, 256] {
                if m > FEW && fmt == Fmt::Int8 {
                    continue;
                }
                let byte = |i: usize| (i.wrapping_mul(2654435761) >> 11) as u8;
                let a: Vec<u8> = (0..m * k).map(|i| byte(i + 3)).collect();
                let w: Vec<u8> = (0..n * bytes(fmt, k)).map(byte).collect();
                let (b, kb) = (|i: usize| byte(i) as f32 / 256.0 + 0.5, k / 256);
                let sa: Vec<f32> = (0..kb * m).map(b).collect();
                let h: Vec<u16> = (0..2 * n * kb).map(|i| f32_to_f16(b(i) * [1.0, 4.0][i % 2])).collect();
                let (w_at, sa_at) = (a.len(), a.len() + w.len());
                let h_at = sa_at + scale_bytes(k, m);
                let y_at = (h_at + 2 * h.len()).next_multiple_of(256);
                let buf = Buffer::new(&ctx, (y_at + 4 * m * n) as u64, Mem::Readback)?;
                buf.write(0, &a);
                buf.write(w_at, &w);
                buf.write(sa_at, &sa);
                buf.write(h_at, &h);
                let at = |o: usize| buf.addr + o as u64;
                let cmd = Cmd::new(&ctx)?;
                cmd.begin(false)?;
                let x = Input { f16: 0, a8: at(0), scales: at(sa_at) };
                p.gemm(&Lin::one(fmt, at(w_at), at(h_at), n, k), x, m, at(y_at), n, 0).for_each(|op| op.record(&cmd));
                cmd.host_barrier().end()?;
                cmd.submit_wait()?;
                let y = buf.read::<f32>(y_at, m * n);
                let (mut err, mut all) = (0f64, 0f64);
                for i in 0..m * n {
                    let (r, c) = (i / n, i % n);
                    let want: f64 = (0..kb).map(|b| {
                        let (mut dot, mut sum) = (0i64, 0i64);
                        for j in 0..256 {
                            let code = if fmt == Fmt::Int8 { w[c / 16 * 16 * k + (4 * b + j / 64) * 1024 + c % 16 * 64 + j % 64] as i8 as i64 } else { (w[c / 16 * 8 * k + (4 * b + j / 64) * 512 + c % 16 * 32 + j % 32] >> (j / 32 % 2 * 4) & 15) as i64 };
                            let v = a[r * k + 256 * b + j] as i8 as i64;
                            dot += v * code;
                            sum += v;
                        }
                        let h = |i: usize| f16_to_f32(h[2 * (c * kb + b) + i]) as f64;
                        sa[b * m + r] as f64 * (h(0) * dot as f64 - h(1) * sum as f64)
                    }).sum();
                    err += (y[i] as f64 - want).powi(2);
                    all += want * want;
                }
                assert!(err < 1e-10 * all, "{m} rows, k {k}: relative error {:.1e}", (err / all).sqrt());
            }
        }
        Ok(())
    }

    /// The int8 GEMM for codebook formats (nc_gemm_i8.comp) against the f16 one: how far apart, and how long each takes (no model needed).
    #[test]
    fn codebook_gemms() -> Result<()> {
        use GgmlType::*;
        let ctx = Arc::new(Context::new(false)?);
        let p = Kernels::new(&ctx)?;
        let ts = vk::Timestamps::new(&ctx, 64)?;
        let rnd = |i: usize| {
            let x = (i as u64 ^ i as u64 >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
            let x = (x ^ x >> 27).wrapping_mul(0x94D049BB133111EB);
            (x ^ x >> 31) as u32
        };
        let (m, k) = (2048, 3072);
        let gauss = |i: usize| (0..6).map(|j| rnd(6 * i + j) as f32 / 4294967296.0 - 0.5).sum::<f32>() * 1.4;
        let x: Vec<u16> = (0..m * k).map(|i| f32_to_f16(gauss(i))).collect();
        for (ty, n) in [(IQ3S, 9216), (IQ3XXS, 4608), (IQ2S, 4608), (IQ2XS, 3072), (IQ2XXS, 1536), (IQ1M, 1536), (IQ4XS, 4608)] {
            let rb = gpu_row_bytes(ty, k);
            let mut w: Vec<u8> = (0..n * rb).map(|i| rnd(i + 7) as u8).collect();
            let blk = rb / (k / 256);
            for (i, b) in w.chunks_exact_mut(blk).enumerate() {
                let d = f32_to_f16(0.01 * (1.0 + (i % 7) as f32)).to_le_bytes();
                match ty {
                    IQ3S => b[108..110].copy_from_slice(&d),
                    IQ1M => (0..4).for_each(|j| b[49 + 2 * j] = b[49 + 2 * j] & 15 | (u16::from_le_bytes(d) >> (4 * j) << 4) as u8),
                    _ => b[..2].copy_from_slice(&d),
                }
            }
            let wb = Buffer::new(&ctx, w.len() as u64 + 16, Mem::Rebar)?; // (some formats are read 2 bytes past their end)
            wb.write(0, &w);
            let (x_at, a8, sc, y) = (0, 2 * m * k, 3 * m * k, 3 * m * k + 4 * m * k / 256);
            let w8 = y + 8 * m * n;
            let b = Buffer::new(&ctx, (w8 + n * k + n * k / 64) as u64, Mem::Device)?;
            let out = Buffer::new(&ctx, b.size, Mem::Readback)?;
            out.write(x_at, &x);
            let at = |o: usize| b.addr + o as u64;
            let lin = Lin::gguf(ty, wb.addr, n, k);
            let input = Input { f16: at(0), a8: at(a8), scales: at(sc) };
            let cmd = Cmd::new(&ctx)?;
            cmd.begin(false)?.copy(&out, 0, &b, 0, b.size).transfer_barrier();
            cmd.reset_timestamps(&ts);
            for _ in 0..12 { // (the clock has to go up first)
                p.gemm(&lin, Input::f16(at(0)), m, at(y), n, TALL).for_each(|op| op.record(&cmd));
            }
            cmd.timestamp(&ts, 0);
            p.gemm(&lin, Input::f16(at(0)), m, at(y), n, TALL).for_each(|op| op.record(&cmd));
            cmd.timestamp(&ts, 1);
            p.to_i8_rows(input, k, m).record(&cmd);
            cmd.timestamp(&ts, 2);
            p.unpack(&lin.parts[0], k, at(w8)).record(&cmd);
            cmd.timestamp(&ts, 3);
            p.gemm_i8(at(w8), (n, k), input, m, at(y + 4 * m * n), n, 0).record(&cmd);
            cmd.timestamp(&ts, 4);
            cmd.transfer_barrier().copy(&b, 0, &out, 0, b.size).host_barrier().end()?;
            cmd.submit_wait()?;
            let t = ts.read_ns(5)?;
            let (a, b) = (out.read::<f32>(y, m * n), out.read::<f32>(y + 4 * m * n, m * n));
            let (err, all) = a.iter().zip(&b).fold((0f64, 0f64), |(e, s), (a, b)| (e + (a - b).powi(2) as f64, s + a.powi(2) as f64));
            let rate = |ns: f64| (2 * m * n * k) as f64 / ns / 1e3;
            eprintln!("  {ty:?} [{n}]: f16 {:.3} ms ({:.0} TFLOPS), to int8 {:.3}, unpack {:.3}, int8 {:.3} ({:.0}); apart {:.2e}", (t[1] - t[0]) / 1e6, rate(t[1] - t[0]), (t[2] - t[1]) / 1e6, (t[3] - t[2]) / 1e6, (t[4] - t[3]) / 1e6, rate(t[4] - t[3]), (err / all).sqrt());
            assert!(err < 9e-4 * all, "{ty:?}");
        }
        Ok(())
    }
}
