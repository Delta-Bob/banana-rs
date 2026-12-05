//! Qwen4 (llama.cpp GGUF) on the GPU: decode (one token per submission of a command buffer recorded once) and
//! chunked prefill (re-recorded per chunk).
//!
//! Weights stay in their GGUF formats (blocks padded to u32 alignment, see `q4.glsl`) and are decoded inside the
//! kernels: by the matrix-vector kernels in decode, while staging tiles of the f16 cooperative-matrix GEMMs in
//! prefill. Dense weights live in VRAM; experts too while they fit, the rest in host memory behind the shared
//! VRAM expert cache (`cache.rs`). The CPU gathers the token embeddings and the 16 PLE table rows per token (the
//! 11 GB table stays mmapped); everything else runs on the GPU. The math is `cpu_ref::qwen4`'s; see PLAN-qwen4.md.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::Tensor;
use model::qwen4::{Config, Hc, Mixer, Weights, row};
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push, Timestamps};

use super::{Arena, Pack, Rec, cache};

/// Decode attention workgroups per head (split-K).
const SPLITS: usize = 8;
/// Prefill chunk (tokens per recording; QWEN4_CHUNK overrides it). Its scratch is borrowed from the expert cache
/// while a prompt runs.
const CHUNK: usize = 4096;
/// Layers per prefill command buffer (each stays well under the GPU job timeout).
const LAYERS_PER_CMD: usize = 4;
/// K splits of the prefill hc_down GEMM (k = 8192 but only 260 columns: too few workgroups unsplit).
const HC_KS: usize = 4;
/// Bytes of indexer scores per prefill score/select pass (bounds its token group at long contexts).
const SCORE_BYTES: usize = 64 << 20;
const D: usize = 2048;
/// Prefill positions whose routes QWEN4_DEBUG keeps.
const PROUTES: usize = 512;
const HC: usize = 4;

/// The `q4.glsl` type id of a ggml type.
fn ty_id(t: GgmlType) -> Result<u32> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q4K => 4,
        GgmlType::Q5K => 5,
        GgmlType::Q6K => 6,
        GgmlType::IQ4XS => 7,
        GgmlType::IQ4NL => anyhow::bail!("IQ4_NL matrices are not supported on the GPU"),
    })
}

/// Rows r0 .. r0 + n of a matrix in the GPU layout: Q8_0 blocks get 2 pad bytes after the scale, Q6_K 2 at the end.
fn gpu_rows(t: &Tensor, r0: usize, n: usize, out: &mut Vec<u8>) {
    let rb = t.ty.row_bytes(t.cols());
    let src = &t.data[r0 * rb..(r0 + n) * rb];
    match t.ty {
        GgmlType::Q8_0 => src.chunks_exact(34).for_each(|b| out.extend_from_slice(&[&b[..2], &[0, 0], &b[2..]].concat())),
        GgmlType::Q6K => src.chunks_exact(210).for_each(|b| out.extend_from_slice(&[b, &[0, 0]].concat())),
        _ => out.extend_from_slice(src),
    }
}

fn gpu_row_bytes(t: GgmlType, k: usize) -> usize {
    t.row_bytes(k) / t.block_bytes() * (t.block_bytes() + matches!(t, GgmlType::Q8_0 | GgmlType::Q6K) as usize * 2)
}

/// A matrix whose rows may come in parts of different formats: (type id, address, rows, first row).
struct Lin {
    k: usize,
    parts: Vec<(u32, u64, usize, usize)>,
}

impl Lin {
    /// Concatenates the rows of `ts` (same column count); consecutive tensors of one type share a part.
    fn new(pk: &mut Pack, ts: &[&Tensor]) -> Result<Self> {
        let k = ts[0].cols();
        let mut parts = Vec::new();
        let mut i = 0;
        let mut r0 = 0;
        while i < ts.len() {
            let ty = ts[i].ty;
            let mut b = Vec::new();
            let mut n = 0;
            while i < ts.len() && ts[i].ty == ty {
                ensure!(ts[i].cols() == k, "column mismatch");
                gpu_rows(ts[i], 0, ts[i].rows(), &mut b);
                n += ts[i].rows();
                i += 1;
            }
            parts.push((ty_id(ty)?, pk.put(&b), n, r0));
            r0 += n;
        }
        Ok(Self { k, parts })
    }
    fn f32(pk: &mut Pack, v: &[f32], k: usize) -> Self {
        Self { k, parts: vec![(0, pk.f32(v), v.len() / k, 0)] }
    }
    fn rebase(&mut self, base: u64) {
        self.parts.iter_mut().for_each(|p| p.1 += base);
    }
}

struct HcA {
    norm: u64,
    down: Lin,
    up: Lin,
}

enum MixA {
    Delta { proj: Lin, conv: u64, dt: u64, a: u64, norm: u64, out: Lin, ring: u64, state: u64 },
    Attn { proj: Lin, qn: u64, kn: u64, iqn: u64, ikn: u64, o: Lin, kc: u64, vc: u64, ikc: u64, pooled: u64 },
}

struct PleA {
    kv: Lin,
    gk: u64,
    gq: u64,
    gc: u64,
    conv: u64,
}

struct LayerA {
    ahc: HcA,
    fhc: HcA,
    mix: MixA,
    ple: Option<PleA>,
    router: Lin,
    table: u64,
    gu_ty: u32,
    d_ty: u32,
    up_off: u32,
    down_off: u32,
    sh_table: u64,
    sh_blob: u64,
    sh_ty: u32,
    sh_up_off: u32,
    sh_down: Lin,
    /// experts in VRAM (else host memory, partly cached)
    vram: bool,
}

pub struct Pipes {
    mv: HashMap<(u32, u32), Pipeline>,
    moe: HashMap<(u32, u32), Pipeline>,
    gemm: HashMap<u32, Pipeline>,
    bat: Vec<Pipeline>,
    delta_prep: Pipeline,
    delta_scan: Pipeline,
    group: Pipeline,
    copy: Pipeline,
    topk: Pipeline,
    delta: Pipeline,
    attn_prep: Pipeline,
    score: Pipeline,
    select: Pipeline,
    attn: Pipeline,
    attn_merge: Pipeline,
    ple: Pipeline,
}

/// Decode scratch (one token).
struct Scratch {
    res: u64,
    lo: u64,
    rinv: u64,
    x: u64,
    proj: u64,
    mixo: u64,
    qr: u64,
    iqr: u64,
    part: u64,
    scores: u64,
    sel: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    act: u64,
    moe: u64,
}

/// Prefill scratch for `tn` tokens. `big` is shared by phases that never overlap: the hyper-connection gates
/// [tn][8192]; the mixer's proj [tn][12352] (+ delta net: dq [tn][8256] and o [tn][4096]; attention: qr
/// [tn][4096] and the attention partials [tn][16][258]); the experts' outputs [tn x 8][2048]; PLE kv [tn][10240]
/// and its conv inputs [tn][8192].
struct PScratch {
    res: u64,
    xn16: u64,
    rinv: u64,
    lo: u64,
    l16: u64,
    x16: u64,
    m16: u64,
    y: u64,
    e16: u64,
    iqr: u64,
    scores: u64,
    sel: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    list: u64,
    tiles: u64,
    act16: u64,
    sact16: u64,
    gates: u64,
    big: u64,
}

impl PScratch {
    /// Layout from `base`; also returns the size in bytes, and the token group of a score pass.
    fn new(base: u64, tn: usize, max_ctx: usize, top: usize) -> (Self, u64, usize) {
        let mut a = Arena { base, off: 0 };
        let group = (SCORE_BYTES / max_ctx).clamp(1, tn);
        let s = Self {
            res: a.f32s(tn * HC * D),
            xn16: a.f32s(tn * HC * D / 2),
            rinv: a.f32s(tn * 4),
            lo: a.f32s(HC_KS * tn * 260),
            l16: a.f32s(tn * 128),
            x16: a.f32s(tn * D / 2),
            m16: a.f32s(tn * 2048),
            y: a.f32s(tn * D),
            e16: a.f32s(tn * D / 2),
            iqr: a.f32s(tn * 512),
            scores: a.f32s(group * max_ctx / 4),
            sel: a.f32s(tn * top),
            rl: a.f32s(tn * 257),
            ids: a.f32s(tn * 8),
            wts: a.f32s(tn * 9),
            list: a.f32s(tn * 8),
            tiles: a.f32s(4 + 4 * (8 * tn / 256 + 256)),
            act16: a.f32s(tn * 8 * 256),
            sact16: a.f32s(tn * 256),
            gates: a.f32s(tn * 4),
            big: a.f32s(tn * (12352 + 8256 + 4096)),
        };
        (s, a.off, group)
    }
}

pub struct Engine {
    ctx: Arc<Context>,
    _keep: Vec<Buffer>,
    cache: cache::ExpertCache,
    state: Buffer,
    io: Buffer,
    /// prefill host input: [pos0 u32 | at 256: embeddings f32 [T][D] | then PLE rows f32 [T][16 x 128]]
    pio: Buffer,
    logits: Buffer,
    routes: Buffer,
    debug: Option<Buffer>,
    proutes: Option<Buffer>,
    cmd: Cmd,
    /// prefill command buffers (a chunk is split over them, LAYERS_PER_CMD layers each)
    pcmd: Vec<Cmd>,
    prof: Option<Timestamps>,
    /// profile labels: decode, last prefill chunk
    labels: [Vec<String>; 2],
    g: Graph,
    p: Pipes,
    w: Weights,
    tokens: Vec<u32>,
    pub n_layers: usize,
    pub chunk: usize,
    pub vocab: usize,
    pub max_ctx: usize,
    pub pos: usize,
}

impl Engine {
    /// Loads the GGUF at `path` for contexts up to `max_ctx`. QWEN4_LAYERS=n keeps only the first n layers (and
    /// no output head: for checking layer outputs against the CPU reference on small machines); QWEN4_DEBUG=1
    /// (or QWEN4_LAYERS) keeps every layer's residual of the last token (`layer_res`).
    pub fn load(path: impl AsRef<Path>, max_ctx: usize) -> Result<Self> {
        let w = Weights::load(path)?;
        let cfg = &w.cfg;
        ensure!(cfg.n_embd == D && cfg.hc == HC && cfg.kpool == 4 && cfg.idx_heads == 4 && cfg.idx_dim == 128, "unexpected model shape");
        ensure!(cfg.n_head == 16 && cfg.n_head_kv == 2 && cfg.head_dim == 256 && cfg.n_rot == 64, "unexpected attention shape");
        ensure!(cfg.ssm_heads == 32 && cfg.ssm_groups == 16 && cfg.ssm_state == 128 && cfg.conv_kernel == 4, "unexpected SSM shape");
        ensure!(cfg.n_expert == 256 && cfg.n_expert_used == 8 && cfg.hc_rank == 256, "unexpected MoE shape");
        ensure!(max_ctx % 4 == 0, "context must be a multiple of 4");
        let partial = std::env::var("QWEN4_LAYERS").ok().map(|v| v.parse::<usize>()).transpose()?;
        let n_layers = partial.unwrap_or(cfg.n_layer).min(cfg.n_layer);
        let debug = partial.is_some() || std::env::var_os("QWEN4_DEBUG").is_some();
        let ctx = Arc::new(Context::new(false)?);
        let sg = if ctx.is_cpu() { 8 } else { 32 };
        let pipes = pipelines(&ctx, sg)?;

        // experts: per layer 256 blobs [gate | up | down], placed once the VRAM left is known (below)
        let ff = cfg.n_ff_exp;
        let mut blobs = Vec::new();
        let mut ex = Vec::new(); // (gate/up type, down type, up offset, down offset)
        for (li, l) in w.layers[..n_layers].iter().enumerate() {
            ensure!(l.gate_exps.ty == l.up_exps.ty, "layer {li}: gate and up experts differ in type");
            let gu = gpu_row_bytes(l.gate_exps.ty, D);
            let dn = gpu_row_bytes(l.down_exps.ty, ff);
            blobs.push((2 * ff * gu + D * dn).next_multiple_of(256));
            ex.push((ty_id(l.gate_exps.ty)?, ty_id(l.down_exps.ty)?, (ff * gu) as u32, (2 * ff * gu) as u32));
        }

        // dense weights, norms, tables: one VRAM buffer the CPU can write (the expert tables are edited in place)
        let mut pk = Pack::default();
        let hc = |pk: &mut Pack, h: &Hc| -> Result<HcA> {
            Ok(HcA { norm: pk.f32(&h.norm), down: Lin::new(pk, &[&h.down])?, up: Lin::new(pk, &[&h.up])? })
        };
        let zero = pk.put(&[0u8; 4 * D]); // also the u32 expert id 0
        let one = pk.f32(&[1.0]);
        let mut layers = Vec::new();
        for (li, l) in w.layers[..n_layers].iter().enumerate() {
            let mix = match &l.mixer {
                Mixer::Linear { qkvz, beta_alpha, conv, dt_bias, a, norm, out } => MixA::Delta {
                    proj: Lin::new(&mut pk, &[qkvz, beta_alpha])?,
                    conv: pk.f32(conv),
                    dt: pk.f32(dt_bias),
                    a: pk.f32(a),
                    norm: pk.f32(norm),
                    out: Lin::new(&mut pk, &[out])?,
                    ring: 0,
                    state: 0,
                },
                Mixer::Attn { q, k, v, o, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm } => MixA::Attn {
                    proj: Lin::new(&mut pk, &[q, k, v, idx_q, idx_k])?,
                    qn: pk.f32(q_norm),
                    kn: pk.f32(k_norm),
                    iqn: pk.f32(idx_q_norm),
                    ikn: pk.f32(idx_k_norm),
                    o: Lin::new(&mut pk, &[o])?,
                    kc: 0,
                    vc: 0,
                    ikc: 0,
                    pooled: 0,
                },
            };
            let ple = match &l.ple {
                Some(p) => Some(PleA {
                    kv: Lin::new(&mut pk, &[&p.key, &p.value])?,
                    gk: pk.f32(&p.norm_key),
                    gq: pk.f32(&p.norm_query),
                    gc: pk.f32(&p.norm_conv),
                    conv: pk.f32(&p.conv),
                }),
                None => None,
            };
            let mut router = l.router.clone();
            router.extend_from_slice(&l.sh_gate_inp);
            let (gu_ty, d_ty, up_off, down_off) = ex[li];
            let table = vec![0u8; 8 * cfg.n_expert]; // filled when the experts are placed
            ensure!(l.sh_gate.ty == l.sh_up.ty, "layer {li}: shared gate and up differ in type");
            let mut sh = Vec::new();
            gpu_rows(&l.sh_gate, 0, l.sh_gate.rows(), &mut sh);
            let sh_up_off = sh.len() as u32;
            gpu_rows(&l.sh_up, 0, l.sh_up.rows(), &mut sh);
            let sh_blob = pk.put(&sh);
            layers.push(LayerA {
                sh_blob,
                ahc: hc(&mut pk, &l.attn_hc)?,
                fhc: hc(&mut pk, &l.ffn_hc)?,
                mix,
                ple,
                router: Lin::f32(&mut pk, &router, D),
                table: pk.put(&table),
                gu_ty,
                d_ty,
                up_off,
                down_off,
                sh_table: pk.put(&sh_blob.to_le_bytes()), // rebased below
                sh_ty: ty_id(l.sh_gate.ty)?,
                sh_up_off,
                sh_down: Lin::new(&mut pk, &[&l.sh_down])?,
                vram: false,
            });
        }
        let head = (partial.is_none()).then(|| -> Result<_> { Ok((hc(&mut pk, &w.head_hc)?, Lin::new(&mut pk, &[&w.output])?)) }).transpose()?;
        let dense = Buffer::with_priority(&ctx, pk.0.len() as u64, Mem::Rebar, 1.0)?;
        dense.write(0, &pk.0);
        let base = dense.addr;
        drop(pk);
        // the shared-expert tables hold pack offsets: make them addresses
        for l in &layers {
            let p = unsafe { dense.ptr().add(l.sh_table as usize) as *mut u64 };
            unsafe { p.write_unaligned(p.read_unaligned() + base) };
        }
        let rebase_hc = |h: &mut HcA| {
            h.norm += base;
            h.down.rebase(base);
            h.up.rebase(base);
        };
        let mut layers = layers;
        for l in layers.iter_mut() {
            rebase_hc(&mut l.ahc);
            rebase_hc(&mut l.fhc);
            l.router.rebase(base);
            l.sh_down.rebase(base);
            l.table += base;
            l.sh_table += base;
            match &mut l.mix {
                MixA::Delta { proj, conv, dt, a, norm, out, .. } => {
                    proj.rebase(base);
                    out.rebase(base);
                    for x in [conv, dt, a, norm] {
                        *x += base;
                    }
                }
                MixA::Attn { proj, qn, kn, iqn, ikn, o, .. } => {
                    proj.rebase(base);
                    o.rebase(base);
                    for x in [qn, kn, iqn, ikn] {
                        *x += base;
                    }
                }
            }
            if let Some(p) = &mut l.ple {
                p.kv.rebase(base);
                for x in [&mut p.gk, &mut p.gq, &mut p.gc, &mut p.conv] {
                    *x += base;
                }
            }
        }
        for l in layers.iter_mut() {
            l.sh_blob += base;
        }
        let head = head.map(|(mut h, mut o)| {
            rebase_hc(&mut h);
            o.rebase(base);
            (h, o)
        });
        let (zero, one) = (base + zero, base + one);

        // recurrent state and caches: delta-net conv rings and S, KV, indexer keys, the PLE ring (zeroed by reset)
        let mut st = Arena { base: 0, off: 0 };
        for l in layers.iter_mut() {
            match &mut l.mix {
                MixA::Delta { ring, state, .. } => {
                    *ring = st.f32s(4 * 8192);
                    *state = st.f32s(32 * 128 * 128);
                }
                MixA::Attn { kc, vc, ikc, pooled, .. } => {
                    *kc = st.f32s(max_ctx * 256); // f16 [pos][2][256]
                    *vc = st.f32s(max_ctx * 256);
                    *ikc = st.f32s(max_ctx * 128);
                    *pooled = st.f32s(max_ctx / 4 * 128);
                }
            }
        }
        let ple_ring = st.f32s(12 * HC * D);
        let mut a = st;
        let mut s = Scratch {
                res: a.f32s(HC * D),
                lo: a.f32s(4 * 260),
                rinv: a.f32s(4),
                x: a.f32s(D),
                proj: a.f32s(12352),
                mixo: a.f32s(4096),
                qr: a.f32s(4096),
                iqr: a.f32s(512),
                part: a.f32s(16 * SPLITS * 258),
                scores: a.f32s(max_ctx / 4),
                sel: a.f32s(cfg.idx_top_k / 4),
                rl: a.f32s(257),
                ids: a.f32s(8),
                wts: a.f32s(9),
                act: a.f32s(9 * ff),
                moe: a.f32s(D),
        };
        let state = Buffer::new(&ctx, a.off, Mem::Device)?;
        let sb = state.addr;
        for x in [
            &mut s.res, &mut s.lo, &mut s.rinv, &mut s.x, &mut s.proj, &mut s.mixo, &mut s.qr, &mut s.iqr, &mut s.part,
            &mut s.scores, &mut s.sel, &mut s.rl, &mut s.ids, &mut s.wts, &mut s.act, &mut s.moe,
        ] {
            *x += sb;
        }
        for l in layers.iter_mut() {
            match &mut l.mix {
                MixA::Delta { ring, state, .. } => {
                    *ring += sb;
                    *state += sb;
                }
                MixA::Attn { kc, vc, ikc, pooled, .. } => {
                    for x in [kc, vc, ikc, pooled] {
                        *x += sb;
                    }
                }
            }
        }
        let ple_ring = sb + ple_ring;

        // host io: [pos u32 | at 256: embedding f32 x D | at 256 + 4D: PLE rows f32 x 16 x 128]
        let io = Buffer::new(&ctx, (256 + 8 * D) as u64, Mem::Upload)?;
        let chunk = std::env::var("QWEN4_CHUNK").ok().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(CHUNK);
        let pio = Buffer::new(&ctx, (256 + 8 * D * chunk) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, 4 * vocab as u64, Mem::Readback)?;
        let routes = Buffer::new(&ctx, (32 * n_layers) as u64, Mem::Readback)?;
        let debug = debug.then(|| Buffer::new(&ctx, (4 * HC * D * n_layers) as u64, Mem::Readback)).transpose()?;
        let proutes = debug.is_some().then(|| Buffer::new(&ctx, (32 * n_layers * PROUTES) as u64, Mem::Readback)).transpose()?;

        // experts: whole layers into VRAM while they fit, keeping QWEN4_CACHE_GB (default 5) for the expert
        // cache; the other layers in host memory, read over PCIe through the cache. Host memory the GPU reads is
        // GTT, which the driver caps (about half of RAM): layers go to VRAM, eating into the cache, when the rest
        // would not fit under that cap less 1 GiB. A bigger cache trades RAM for hit rate: the cache holds the
        // hottest experts of all host layers, whole VRAM layers also their cold ones.
        let gib = |v: f64| (v * (1u64 << 30) as f64) as u64;
        let env_gb = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
        let (budget, used, _) = ctx.memory_budget().into_iter().find(|h| h.2).unwrap_or((0, 0, true));
        let mut free = budget.saturating_sub(used).saturating_sub(gib(env_gb("BANANA_VRAM_HEADROOM_GB", 1.0)));
        let reserve = gib(env_gb("QWEN4_CACHE_GB", 5.0));
        let host_cap = ctx.memory_budget().into_iter().find(|h| !h.2).map_or(u64::MAX, |h| h.0.saturating_sub(h.1)).saturating_sub(gib(1.0));
        let mut rest: u64 = blobs.iter().map(|&b| (b * cfg.n_expert) as u64).sum();
        let fill = |dst: &mut [u8], li: usize| {
            use rayon::prelude::*;
            let (l, blob) = (&w.layers[li], blobs[li]);
            dst.par_chunks_mut(blob).enumerate().for_each(|(e, o)| {
                let mut b = Vec::with_capacity(blob);
                gpu_rows(&l.gate_exps, e * ff, ff, &mut b);
                gpu_rows(&l.up_exps, e * ff, ff, &mut b);
                gpu_rows(&l.down_exps, e * D, D, &mut b);
                o[..b.len()].copy_from_slice(&b);
            });
        };
        let mut keep = vec![dense];
        let mut outer = Vec::new();
        let mut pools: Vec<u64> = Vec::new();
        let (mut in_vram, mut in_ram) = (0u64, 0u64);
        for (li, l) in layers.iter_mut().enumerate() {
            let (blob, size) = (blobs[li] as u64, (blobs[li] * cfg.n_expert) as u64);
            let must = in_ram + rest > host_cap;
            rest -= size;
            let vram = free >= size + reserve || (must && free >= size);
            ensure!(vram || in_ram + size <= host_cap, "experts do not fit: VRAM full and host memory over the GPU's limit");
            l.vram = vram;
            let b = if vram {
                free -= size;
                in_vram += size;
                Buffer::with_priority(&ctx, size, Mem::Rebar, 1.0)?
            } else {
                in_ram += size;
                Buffer::new(&ctx, size, Mem::Upload)?
            };
            fill(b.bytes_mut(), li);
            let table: Vec<u64> = (0..cfg.n_expert as u64).map(|e| b.addr + e * blob).collect();
            keep[0].write((l.table - base) as usize, &table);
            if vram {
                keep.push(b);
            } else {
                let fmt = pools.iter().position(|&x| x == blob).unwrap_or_else(|| {
                    pools.push(blob);
                    pools.len() - 1
                });
                let table = unsafe { keep[0].ptr().add((l.table - base) as usize) } as *mut u64;
                outer.push(cache::OuterLayer { run: li, fmt, ram: b, blob, table });
            }
        }
        eprintln!("[experts: {:.2} GiB in VRAM, {:.2} GiB in host memory]", in_vram as f64 / gib(1.0) as f64, in_ram as f64 / gib(1.0) as f64);
        let cache = cache::ExpertCache::new(&ctx, outer, n_layers, free, cfg.n_expert, "expert-usage-qwen4.bin")?;
        eprintln!("[expert cache: {:.2} GiB of experts in VRAM]", cache.cached_bytes() as f64 / (1u64 << 30) as f64);

        let prof = std::env::var_os("BANANA_PROFILE").map(|_| Timestamps::new(&ctx, 8192)).transpose()?;
        let cmd = Cmd::new(&ctx)?;
        let pcmd = (0..n_layers.div_ceil(LAYERS_PER_CMD) + 1).map(|_| Cmd::new(&ctx)).collect::<Result<Vec<_>>>()?;
        let g = Graph {
            cfg: cfg.clone(),
            layers,
            head,
            s,
            io: io.addr,
            ple_ring,
            zero,
            zeros: zero,
            one,
            routes: routes.addr,
            logits: logits.addr,
            debug: debug.as_ref().map(|b| b.addr),
            proutes: proutes.as_ref().map(|b| b.addr),
            max_ctx,
            sg,
        };
        let labels = g.record(&cmd, &pipes, prof.as_ref())?;
        let mut e = Self {
            ctx,
            _keep: keep,
            cache,
            state,
            io,
            pio,
            logits,
            routes,
            debug,
            proutes,
            cmd,
            pcmd,
            prof,
            labels: [labels, Vec::new()],
            g,
            p: pipes,
            vocab,
            n_layers,
            chunk,
            max_ctx,
            pos: 0,
            tokens: Vec::new(),
            w,
        };
        e.reset()?;
        Ok(e)
    }

    pub fn reset(&mut self) -> Result<()> {
        let c = Cmd::new(&self.ctx)?;
        c.begin(false)?;
        c.fill(&self.state, 0, self.state.size, 0);
        c.end()?;
        c.submit_wait()?;
        self.pos = 0;
        self.tokens.clear();
        Ok(())
    }

    /// Writes pos, the token's embedding and its PLE table rows to `io` (rows in parallel: each is a random read
    /// of the mmapped table, usually a page fault to disk).
    fn upload(&mut self, token: u32) {
        use rayon::prelude::*;
        let cfg = &self.w.cfg;
        self.tokens.push(token);
        self.io.write(0, &[self.pos as u32]);
        let mut x = vec![0f32; D];
        row(&self.w.tok_embd, token as usize, &mut x);
        self.io.write(256, &x);
        if let (Some(p), Some(table)) = (&cfg.ple, &self.w.ple_table) {
            let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| self.pos.checked_sub(s).map(|q| self.tokens[q])).collect();
            let mut e = vec![0f32; p.n_heads() * p.dim];
            e.par_chunks_mut(p.dim).zip(p.rows(token, &prev)).for_each(|(e, r)| row(table, r as usize, e));
            self.io.write(256 + 4 * D, &e);
        }
    }

    /// Runs one token at the current position; returns the logits (empty with QWEN4_LAYERS).
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(self.pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.upload(token);
        self.cmd.submit_wait()?;
        self.pos += 1;
        self.cache.observe(&self.routes.read(0, 8 * self.n_layers))?;
        Ok(if self.n_layers == self.w.cfg.n_layer { self.logits.read(0, self.vocab) } else { Vec::new() })
    }

    /// Runs a prompt in chunks of up to CHUNK tokens; returns the logits after its last token (empty with
    /// QWEN4_LAYERS). The chunk scratch is borrowed from the expert cache (or allocated if the cache is too small)
    /// and the cache refilled after.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(self.pos + tokens.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        if tokens.len() == 1 {
            return self.step(tokens[0]);
        }
        let top = self.g.cfg.idx_top_k / self.g.cfg.kpool;
        let tn = tokens.len().min(self.chunk);
        let bytes = PScratch::new(0, tn, self.max_ctx, top).1;
        let own = match self.cache.borrow(bytes) {
            Some(_) => None,
            None => Some(Buffer::new(&self.ctx, bytes, Mem::Device)?),
        };
        let base = own.as_ref().map_or_else(|| self.cache.borrow_addr(), |b| b.addr);
        let (ps, _, group) = PScratch::new(base, tn, self.max_ctx, top);
        let mut logits = Vec::new();
        for chunk in tokens.chunks(self.chunk) {
            if chunk.len() == 1 {
                logits = self.step(chunk[0])?;
                continue;
            }
            self.upload_chunk(chunk);
            let (labels, parts) = self.g.record_chunk(&self.pcmd, &self.p, self.prof.as_ref(), &ps, chunk.len(), self.pos, self.pio.addr, group)?;
            self.labels[1] = labels;
            for c in &self.pcmd[..parts] {
                c.submit(&[], &[])?;
            }
            for c in &self.pcmd[..parts] {
                c.wait()?;
            }
            self.pos += chunk.len();
            logits = if self.n_layers == self.w.cfg.n_layer { self.logits.read(0, self.vocab) } else { Vec::new() };
        }
        if own.is_none() {
            self.cache.give_back()?;
        }
        Ok(logits)
    }

    /// Writes pos0, the chunk's embeddings and PLE table rows to `pio` (rows in parallel: mostly page faults of
    /// the mmapped file on a cold start).
    fn upload_chunk(&mut self, tokens: &[u32]) {
        use rayon::prelude::*;
        let (w, pos0) = (&self.w, self.pos);
        self.tokens.extend_from_slice(tokens);
        self.pio.write(0, &[pos0 as u32]);
        let n = tokens.len();
        let emb = unsafe { std::slice::from_raw_parts_mut(self.pio.ptr().add(256) as *mut f32, n * D) };
        emb.par_chunks_mut(D).zip(tokens).for_each(|(x, &t)| row(&w.tok_embd, t as usize, x));
        if let (Some(p), Some(table)) = (&w.cfg.ple, &w.ple_table) {
            let all = &self.tokens;
            let e = unsafe { std::slice::from_raw_parts_mut(self.pio.ptr().add(256 + 4 * D * n) as *mut f32, n * D) };
            e.par_chunks_mut(D).enumerate().for_each(|(i, e)| {
                let pos = pos0 + i;
                let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| pos.checked_sub(s).map(|q| all[q])).collect();
                for (h, &r) in p.rows(all[pos], &prev).iter().enumerate() {
                    row(table, r as usize, &mut e[h * p.dim..(h + 1) * p.dim]);
                }
            });
        }
    }

    /// The 4 residual streams after layer `l`, for the last token (QWEN4_DEBUG or QWEN4_LAYERS).
    pub fn layer_res(&self, l: usize) -> Option<Vec<f32>> {
        self.debug.as_ref().map(|b| b.read(l * HC * D * 4, HC * D))
    }

    /// GPU time per kernel for the last decode step (or prefill chunk), in ms, largest first (BANANA_PROFILE=1).
    pub fn profile(&self, prefill: bool) -> Result<Vec<(String, f64, usize)>> {
        let Some(ts) = &self.prof else { return Ok(Vec::new()) };
        let labels = &self.labels[prefill as usize];
        let t = ts.read_ns(labels.len() as u32 + 1)?;
        let mut acc: std::collections::BTreeMap<&str, (f64, usize)> = Default::default();
        for (i, l) in labels.iter().enumerate() {
            let e = acc.entry(l).or_default();
            e.0 += (t[i + 1] - t[i]) / 1e6;
            e.1 += 1;
        }
        let mut v: Vec<_> = acc.into_iter().map(|(k, (ms, n))| (k.to_string(), ms, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(v)
    }

    /// The 8 experts each prefilled token at positions 0 .. n chose, [layer][n][8] (QWEN4_DEBUG, n <= PROUTES).
    pub fn prefill_routes(&self, n: usize) -> Vec<u32> {
        let Some(b) = &self.proutes else { return Vec::new() };
        let all: Vec<u32> = b.read(0, 8 * PROUTES * self.n_layers);
        all.chunks_exact(8 * PROUTES).flat_map(|l| l[..8 * n.min(PROUTES)].to_vec()).collect()
    }

    /// The 8 experts each layer chose for the last decode step.
    pub fn routes(&self) -> Vec<u32> {
        self.routes.read(0, 8 * self.n_layers)
    }

    pub fn cache_hit_rate(&self) -> f64 {
        self.cache.hits as f64 / self.cache.uses.max(1) as f64
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.cache.save_profile();
    }
}

fn pipelines(ctx: &Arc<Context>, sg: u32) -> Result<Pipes> {
    let opts = |ty: u32, mode: u32| PipelineOptions {
        spec: vec![ty, mode, 0, 0, 0, 0, 0, sg],
        subgroup_size: (sg == 32).then_some(32),
    };
    let p = |name: &str, spv: &[u8]| Pipeline::new(ctx, name, spv, &opts(0, 0));
    let mut mv = HashMap::new();
    let mut moe = HashMap::new();
    for ty in [0, 2, 3, 4, 5, 6, 7] {
        for mode in 0..4 {
            mv.insert((ty, mode), Pipeline::new(ctx, "q4_mv", shaders::Q4_MV, &opts(ty, mode))?);
        }
        for mode in 0..2 {
            moe.insert((ty, mode), Pipeline::new(ctx, "q4_moe", shaders::Q4_MOE, &opts(ty, mode))?);
        }
    }
    let gemm = [0, 2, 3, 4, 5, 6, 7].into_iter().map(|ty| Ok((ty, Pipeline::new(ctx, "q4_gemm", shaders::Q4_GEMM, &opts(ty, 0))?))).collect::<Result<_>>()?;
    let bat = (0..7).map(|m| Pipeline::new(ctx, "q4_bat", shaders::Q4_BAT, &opts(0, m))).collect::<Result<_>>()?;
    Ok(Pipes {
        mv,
        moe,
        gemm,
        bat,
        delta_prep: p("q4_delta_prep", shaders::Q4_DELTA_PREP)?,
        delta_scan: p("q4_delta_scan", shaders::Q4_DELTA_SCAN)?,
        group: p("group", shaders::GROUP)?,
        copy: p("copy", shaders::COPY)?,
        topk: p("q4_topk", shaders::Q4_TOPK)?,
        delta: p("q4_delta", shaders::Q4_DELTA)?,
        attn_prep: p("q4_attn_prep", shaders::Q4_ATTN_PREP)?,
        score: p("q4_score", shaders::Q4_SCORE)?,
        select: p("q4_select", shaders::Q4_SELECT)?,
        attn: p("q4_attn", shaders::Q4_ATTN)?,
        attn_merge: p("q4_attn_merge", shaders::Q4_ATTN_MERGE)?,
        ple: p("q4_ple", shaders::Q4_PLE)?,
    })
}

/// Everything the recordings need.
struct Graph {
    cfg: Config,
    layers: Vec<LayerA>,
    head: Option<(HcA, Lin)>,
    s: Scratch,
    io: u64,
    ple_ring: u64,
    zero: u64,
    /// D zero floats, and a 1.0 (for unused combine inputs)
    zeros: u64,
    one: u64,
    routes: u64,
    logits: u64,
    debug: Option<u64>,
    /// QWEN4_DEBUG: the routes of prefill tokens at positions below PROUTES, [layer][PROUTES][8]
    proutes: Option<u64>,
    max_ctx: usize,
    sg: u32,
}

// q4_bat modes
const EMBED: usize = 0;
const HC_NORM: usize = 1;
const HC_LO: usize = 2;
const HC_MIXB: usize = 3;
const GNORM: usize = 4;
const COMBINE_B: usize = 5;
const TO_F16: usize = 6;

/// Y[tn][ldy] (from column `col`) = A W^T for A f16 [tn][k], one q4_gemm per part of `lin`.
fn gemm(r: &Rec<'_, Pipes>, label: &str, lin: &Lin, a: u64, y: u64, ldy: usize, col: usize) {
    for &(ty, w, n, r0) in &lin.parts {
        let push = Push::new().u64(a).u64(w).u64(y + 4 * (col + r0) as u64).u64(0).u64(0).u64(0);
        let push = push.u32(r.tn as u32).u32(n as u32).u32(lin.k as u32).u32(0).u32(ldy as u32).u32(0).u32(0);
        r.go(label, &r.p.gemm[&ty], [n.div_ceil(64) as u32, r.tn.div_ceil(256) as u32, 1], push, true);
    }
}

/// n floats from src to dst (any device addresses).
fn copy(r: &Rec<'_, Pipes>, src: u64, dst: u64, n: usize, barrier: bool) {
    r.go("copy", &r.p.copy, [n.div_ceil(256) as u32, 1, 1], Push::new().u64(src).u64(dst).u32(n as u32), barrier);
}

const PLAIN: u32 = 0;
const HC_DOWN: u32 = 1;
const HC_UP: u32 = 2;
const COMBINE: u32 = 3;

impl Graph {
    /// Records the decode of one token (position and inputs from `io`).
    fn record(&self, cmd: &Cmd, p: &Pipes, prof: Option<&Timestamps>) -> Result<Vec<String>> {
        let cmds = std::slice::from_ref(cmd);
        let r = Rec { cmds, cur: Default::default(), p, prof, labels: Default::default(), tn: 1 };
        cmd.begin(true)?;
        if let Some(ts) = prof {
            cmd.reset_timestamps(ts).timestamp(ts, 0);
        }
        let (s, io, eps) = (&self.s, self.io, self.cfg.eps);
        let top = (self.cfg.idx_top_k / self.cfg.kpool) as u32; // pooled blocks a token attends to
        let params = io;
        let ff = self.cfg.n_ff_exp;
        // the 4 streams start as the embedding
        r.go("embed", &p.bat[EMBED], [1, 1, 1], Push::new().u64(io + 256).u64(s.res).u64(0).u64(0).u64(0).f32(0.0), true);
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(pl) = &l.ple {
                self.mv(&r, "ple_kv", PLAIN, &pl.kv, io + 256 + 4 * D as u64, s.proj, [0; 4]);
                let push = Push::new().u64(s.proj).u64(s.res).u64(pl.gk).u64(pl.gq).u64(pl.gc).u64(pl.conv).u64(self.ple_ring).u64(params);
                r.go("ple", &p.ple, [HC as u32, 1, 1], push.u64(0).u64(0).f32(eps).u32(0), true);
            }
            self.hc_mix(&r, &l.ahc);
            let inject = s.lo + 256 * 4;
            match &l.mix {
                MixA::Delta { proj, conv, dt, a, norm, out, ring, state } => {
                    self.mv(&r, "delta_proj", PLAIN, proj, s.x, s.proj, [0; 4]);
                    let push = Push::new().u64(s.proj).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(*norm).u64(*state).u64(s.mixo).u64(params).f32(eps);
                    r.go("delta", &p.delta, [32, 1, 1], push, true);
                    self.mv(&r, "delta_out", COMBINE, out, s.mixo, 0, [s.res, inject, self.zeros, self.one]);
                }
                MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                    self.mv(&r, "attn_proj", PLAIN, proj, s.x, s.proj, [0; 4]);
                    let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                    let push = Push::new().u64(s.proj).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(s.qr).u64(*kc).u64(*vc).u64(s.iqr);
                    let push = push.u64(*ikc).u64(*pooled).u64(params).f32(eps).f32(ts).u32(0);
                    r.go("attn_prep", &p.attn_prep, [23, 1, 1], push, true);
                    let push = Push::new().u64(s.iqr).u64(*pooled).u64(s.scores).u64(params).u32(top).u32(0).u32(0);
                    r.go("qsa_score", &p.score, [(self.max_ctx / 4).div_ceil(256) as u32, 1, 1], push, true);
                    let push = Push::new().u64(s.scores).u64(s.sel).u64(params).u32(top).u32(0).u32(0);
                    r.go("qsa_select", &p.select, [1, 1, 1], push, true);
                    let push = Push::new().u64(s.qr).u64(*kc).u64(*vc).u64(s.sel).u64(s.part).u64(params).u32(top).u32(SPLITS as u32);
                    r.go("attn", &p.attn, [16, SPLITS as u32, 1], push, true);
                    let push = Push::new().u64(s.part).u64(s.proj).u64(s.mixo).u32(SPLITS as u32).u32(0);
                    r.go("attn_merge", &p.attn_merge, [16, 1, 1], push, true);
                    self.mv(&r, "attn_out", COMBINE, o, s.mixo, 0, [s.res, inject, self.zeros, self.one]);
                }
            }
            self.hc_mix(&r, &l.fhc);
            // MoE: router (+ the shared expert's gate row), top 8, gate/up for the 8 and the shared expert, down
            self.mv(&r, "router", PLAIN, &l.router, s.x, s.rl, [0; 4]);
            let push = Push::new().u64(s.rl).u64(s.ids).u64(s.wts).u64(self.routes + 32 * li as u64);
            r.go("topk", &p.topk, [1, 1, 1], push, true);
            let rows_wg = |k: usize| (256 / self.sg) as usize * (self.sg as usize / (k / 64).min(self.sg as usize));
            let gu = |ty: u32, x: u64, ids: u64, table: u64, y: u64, up: u32, ne: u32, barrier: bool| {
                let push = Push::new().u64(x).u64(ids).u64(0).u64(table).u64(y).u32(up).u32(0).u32(D as u32).u32(ff as u32).u32(ne).u32(1);
                r.go("moe_gate_up", &p.moe[&(ty, 0)], [ff.div_ceil(rows_wg(D)) as u32, ne, 1], push, barrier);
            };
            gu(l.gu_ty, s.x, s.ids, l.table, s.act, l.up_off, 8, false);
            gu(l.sh_ty, s.x, self.zero, l.sh_table, s.act + (8 * ff * 4) as u64, l.sh_up_off, 1, true);
            let push = Push::new().u64(s.act).u64(s.ids).u64(s.wts).u64(l.table).u64(s.moe).u32(0).u32(l.down_off).u32(ff as u32).u32(D as u32).u32(8).u32(1);
            r.go("moe_down", &p.moe[&(l.d_ty, 1)], [(D / (256 / self.sg as usize)) as u32, 1, 1], push, true);
            self.mv(&r, "shared_down", COMBINE, &l.sh_down, s.act + (8 * ff * 4) as u64, 0, [s.res, s.lo + 256 * 4, s.moe, s.wts + 32]);
            if let Some(dbg) = self.debug {
                copy(&r, s.res, dbg + (li * HC * D * 4) as u64, HC * D, true);
            }
        }
        if let Some((h, out)) = &self.head {
            self.hc_mix(&r, h);
            self.mv(&r, "output", PLAIN, out, s.x, self.logits, [0; 4]);
        }
        cmd.host_barrier().end()?;
        Ok(r.labels.into_inner())
    }

    /// Records a prefill chunk of `tn` tokens at positions pos0 .. (inputs in host memory at `pio`, see
    /// `Engine::pio`) over cmds[0 ..], LAYERS_PER_CMD layers per command buffer; returns the labels and the
    /// number of command buffers used. Leaves every recurrent state, ring and cache as decode expects it, and the
    /// last token's logits in `logits`.
    #[allow(clippy::too_many_arguments)]
    fn record_chunk(
        &self,
        cmds: &[Cmd],
        p: &Pipes,
        prof: Option<&Timestamps>,
        ps: &PScratch,
        tn: usize,
        pos0: usize,
        pio: u64,
        group: usize,
    ) -> Result<(Vec<String>, usize)> {
        let r = Rec { cmds, cur: Default::default(), p, prof, labels: Default::default(), tn };
        r.cmd().begin(false)?;
        if let Some(ts) = prof {
            r.cmd().reset_timestamps(ts).timestamp(ts, 0);
        }
        let (eps, t32) = (self.cfg.eps, tn as u32);
        let top = self.cfg.idx_top_k / self.cfg.kpool;
        let params = pio;
        let bat = |label: &str, mode: usize, groups: [u32; 3], a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &p.bat[mode], groups, push, true);
        };
        let big = ps.big;
        let f = |n: usize| 4 * (n * tn) as u64; // byte offset of n floats per token
        bat("to_f16", TO_F16, [t32, 1, 1], [pio + 256 + (4 * D * tn) as u64, ps.e16, 0, 0, 0]);
        bat("embed", EMBED, [t32, 1, 1], [pio + 256, ps.res, 0, 0, 0]);
        for (li, l) in self.layers.iter().enumerate() {
            if li > 0 && li % LAYERS_PER_CMD == 0 {
                r.cmd().end()?;
                r.cur.set(r.cur.get() + 1);
                r.cmd().begin(false)?;
                r.cmd().barrier();
            }
            if let Some(pl) = &l.ple {
                let (kv, nb) = (big, big + f(10240));
                gemm(&r, "gemm ple_kv", &pl.kv, ps.e16, kv, 10240, 0);
                let push = Push::new().u64(kv).u64(ps.res).u64(pl.gk).u64(pl.gq).u64(pl.gc).u64(pl.conv).u64(self.ple_ring).u64(params);
                let push = push.u64(nb).u64(ps.gates).f32(eps);
                r.go("ple", &p.ple, [HC as u32, t32, 1], push.clone().u32(1), true);
                r.go("ple", &p.ple, [HC as u32, t32, 1], push.u32(2), true);
                for t in tn.saturating_sub(12)..tn {
                    let slot = (pos0 + t) % 12;
                    copy(&r, nb + (t * HC * D * 4) as u64, self.ple_ring + (slot * HC * D * 4) as u64, HC * D, t + 1 == tn);
                }
            }
            self.hc_mix_chunk(&r, &l.ahc, ps, tn);
            match &l.mix {
                MixA::Delta { proj, conv, dt, a, norm, out, ring, state } => {
                    let (dq, o) = (big + f(12352), big + f(12352 + 8256));
                    gemm(&r, "gemm delta_proj", proj, ps.x16, big, 12352, 0);
                    let push = Push::new().u64(big).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(dq).u64(params).f32(eps);
                    r.go("delta_prep", &p.delta_prep, [64, t32, 1], push, true);
                    // the conv ring of decode: the chunk's last 4 rows of q, k, v
                    for t in tn.saturating_sub(4)..tn {
                        copy(&r, big + (t * 12352 * 4) as u64, ring + (((pos0 + t) % 4) * 8192 * 4) as u64, 8192, false);
                    }
                    r.go("delta_scan", &p.delta_scan, [32, 1, 1], Push::new().u64(dq).u64(*state).u64(o).u32(t32), true);
                    bat("gnorm", GNORM, [16, t32, 1], [o, ps.m16, 0, *norm, big]);
                    gemm(&r, "gemm delta_out", out, ps.m16, ps.y, D, 0);
                }
                MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                    let (qr, part) = (big + f(12352), big + f(12352 + 4096));
                    gemm(&r, "gemm attn_proj", proj, ps.x16, big, 12352, 0);
                    let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                    let push = Push::new().u64(big).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(qr).u64(*kc).u64(*vc).u64(ps.iqr);
                    let push = push.u64(*ikc).u64(*pooled).u64(params).f32(eps).f32(ts);
                    r.go("attn_prep", &p.attn_prep, [23, t32, 1], push.clone().u32(1), true);
                    r.go("attn_prep", &p.attn_prep, [1, t32, 1], push.u32(2), true);
                    // QSA: only tokens that see more than `top` complete blocks select
                    let first = (4 * top + 3).saturating_sub(pos0).min(tn);
                    let stride = self.max_ctx / 4;
                    for t0 in (first..tn).step_by(group) {
                        let g = group.min(tn - t0) as u32;
                        let push = Push::new().u64(ps.iqr).u64(*pooled).u64(ps.scores).u64(params).u32(top as u32).u32(t0 as u32).u32(stride as u32);
                        r.go("qsa_score", &p.score, [stride.div_ceil(256) as u32, g, 1], push, true);
                        let push = Push::new().u64(ps.scores).u64(ps.sel).u64(params).u32(top as u32).u32(t0 as u32).u32(stride as u32);
                        r.go("qsa_select", &p.select, [g, 1, 1], push, true);
                    }
                    let push = Push::new().u64(qr).u64(*kc).u64(*vc).u64(ps.sel).u64(part).u64(params).u32(top as u32).u32(1);
                    r.go("attn", &p.attn, [16, 1, t32], push, true);
                    let push = Push::new().u64(part).u64(big).u64(ps.m16).u32(1).u32(1);
                    r.go("attn_merge", &p.attn_merge, [16, t32, 1], push, true);
                    gemm(&r, "gemm attn_out", o, ps.m16, ps.y, D, 0);
                }
            }
            bat("combine", COMBINE_B, [(D / 256) as u32, t32, 1], [ps.y, ps.res, ps.lo, 0, 0]);
            self.hc_mix_chunk(&r, &l.fhc, ps, tn);
            // MoE: router, top 8, grouping by expert, gate/up (routed by tile list, shared on all rows), down
            gemm(&r, "gemm router", &l.router, ps.x16, ps.rl, 257, 0);
            let push = Push::new().u64(ps.rl).u64(ps.ids).u64(ps.wts).u64(0);
            r.go("topk", &p.topk, [t32, 1, 1], push, true);
            let push = Push::new().u64(ps.ids).u64(ps.list).u64(ps.tiles).u32(8 * t32).u32(self.cfg.n_expert as u32);
            r.go("group", &p.group, [1, 1, 1], push, true);
            let ff = self.cfg.n_ff_exp as u32;
            let tiles = (8 * tn / 256 + self.cfg.n_expert) as u32;
            let ex = |a: u64, w: u64, y: u64, n: u32, k: u32, mode: u32, off: u32, listed: bool| {
                let (table, list, tl) = if listed { (l.table, ps.list, ps.tiles) } else { (0, 0, 0) };
                Push::new().u64(a).u64(w).u64(y).u64(table).u64(list).u64(tl).u32(t32).u32(n).u32(k).u32(mode).u32(D as u32).u32(off).u32(0)
            };
            let at = if l.vram { "vram" } else { "host" };
            let push = ex(ps.x16, 0, ps.act16, 2 * ff, D as u32, 1, 0, true);
            r.go(&format!("gemm moe_gate_up {at}"), &p.gemm[&l.gu_ty], [2 * ff / 64, tiles, 1], push, false);
            let push = ex(ps.x16, l.sh_blob, ps.sact16, 2 * ff, D as u32, 1, 0, false);
            r.go("gemm shared_gate_up", &p.gemm[&l.sh_ty], [2 * ff / 64, tn.div_ceil(256) as u32, 1], push, true);
            let push = ex(ps.act16, 0, big, D as u32, ff, 2, l.down_off, true);
            r.go(&format!("gemm moe_down {at}"), &p.gemm[&l.d_ty], [(D / 64) as u32, tiles, 1], push, false);
            gemm(&r, "gemm shared_down", &l.sh_down, ps.sact16, ps.y, D, 0);
            bat("combine", COMBINE_B, [(D / 256) as u32, t32, 1], [ps.y, ps.res, ps.lo, ps.wts, big]);
            if let Some(dbg) = self.debug {
                copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, dbg + (li * HC * D * 4) as u64, HC * D, true);
                copy(&r, ps.ids + ((tn - 1) * 8 * 4) as u64, self.routes + (li * 32) as u64, 8, true);
                if let Some(pr) = self.proutes
                    && pos0 < PROUTES
                {
                    copy(&r, ps.ids, pr + ((li * PROUTES + pos0) * 32) as u64, 8 * tn.min(PROUTES - pos0), true);
                }
            }
        }
        // logits of the last token, through the decode kernels
        if let Some((h, out)) = &self.head {
            copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, self.s.res, HC * D, true);
            self.hc_mix(&r, h);
            self.mv(&r, "output", PLAIN, out, self.s.x, self.logits, [0; 4]);
        }
        r.cmd().host_barrier().end()?;
        Ok((r.labels.take(), r.cur.get() + 1))
    }

    /// Prefill: x16 = the hyper-connection mix of every token's streams (inject logits at lo [t][256..260]).
    fn hc_mix_chunk(&self, r: &Rec<'_, Pipes>, h: &HcA, ps: &PScratch, tn: usize) {
        let (t32, eps) = (tn as u32, self.cfg.eps);
        let bat = |label: &str, mode: usize, a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &r.p.bat[mode], [t32, 1, 1], push, true);
        };
        bat("hc_norm", HC_NORM, [ps.res, ps.xn16, ps.rinv, h.norm, 0]);
        let (k, kl) = (HC * D, HC * D / HC_KS);
        for s in 0..HC_KS {
            let &[(ty, w, n, 0)] = &h.down.parts[..] else { unreachable!() };
            let w = w + (s * gpu_row_bytes(GgmlType::Q8_0, kl)) as u64;
            assert_eq!(ty, 3, "hc_down is Q8_0");
            let push = Push::new().u64(ps.xn16 + (2 * s * kl) as u64).u64(w).u64(ps.lo + (4 * s * tn * 260) as u64).u64(0).u64(0).u64(0);
            let push = push.u32(tn as u32).u32(n as u32).u32(k as u32).u32(0).u32(260).u32(0).u32(kl as u32);
            r.go("gemm hc_down", &r.p.gemm[&ty], [n.div_ceil(64) as u32, tn.div_ceil(256) as u32, 1], push, s + 1 == HC_KS);
        }
        bat("hc_lo", HC_LO, [ps.lo, ps.l16, HC_KS as u64, (tn * 260) as u64, 0]);
        gemm(r, "gemm hc_up", &h.up, ps.l16, ps.big, HC * D, 0);
        bat("hc_mix", HC_MIXB, [ps.res, ps.x16, ps.rinv, h.norm, ps.big]);
    }

    /// x = the hyper-connection mix of the residual streams (also leaves the inject logits at lo[256..260]).
    fn hc_mix(&self, r: &Rec<'_, Pipes>, h: &HcA) {
        let s = &self.s;
        self.mv(r, "hc_down", HC_DOWN, &h.down, s.res, s.lo, [h.norm, s.rinv, 0, 0]);
        self.mv(r, "hc_up", HC_UP, &h.up, s.lo, s.x, [s.res, h.norm, s.rinv, 0]);
    }

    /// One q4_mv dispatch per part of `lin` (part rows land at y + first row).
    #[allow(clippy::too_many_arguments)]
    fn mv(&self, r: &Rec<'_, Pipes>, label: &str, mode: u32, lin: &Lin, x: u64, y: u64, a: [u64; 4]) {
        let sg = self.sg as usize;
        assert!(mode == PLAIN || lin.parts.len() == 1, "{label}: only plain products take mixed formats");
        for &(ty, w, n, r0) in &lin.parts {
            let ntask = if mode == HC_DOWN { D / 64 } else { lin.k / 64 }; // hc down: split by stream
            let tpr = (if mode == HC_UP { sg / 4 } else { sg }).min(ntask);
            let per = (256 / sg) * (sg / tpr);
            let rows = (n / (per * 256)).clamp(1, 8);
            let push = Push::new().u64(w).u64(x).u64(y + 4 * r0 as u64).u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]);
            let push = push.u32(n as u32).u32(lin.k as u32).u32(rows as u32).u32(D as u32).u32(256).f32(self.cfg.eps);
            let gy = if mode == HC_DOWN { HC as u32 } else { 1 };
            r.go(label, &r.p.mv[&(ty, mode)], [n.div_ceil(per * rows) as u32, gy, 1], push, true);
        }
    }
}

/// Test hook: Y [m][n] = X W[r0 .. r0 + n]^T for a GGUF matrix and X f32 [m][k], on the prefill GEMM (X is
/// rounded to f16 on the way, as in prefill).
pub fn gemm_test(t: &Tensor, r0: usize, n: usize, x: &[f32]) -> Result<Vec<f32>> {
    let ctx = Arc::new(Context::new(false)?);
    let p = pipelines(&ctx, 32)?;
    let (k, m) = (t.cols(), x.len() / t.cols());
    let mut b = Vec::new();
    gpu_rows(t, r0, n, &mut b);
    let wb = Buffer::new(&ctx, b.len() as u64, Mem::Upload)?;
    wb.write(0, &b);
    let xb = Buffer::new(&ctx, 4 * x.len() as u64, Mem::Upload)?;
    xb.write(0, x);
    let x16 = Buffer::new(&ctx, 2 * x.len() as u64, Mem::Device)?;
    let yb = Buffer::new(&ctx, (4 * m * n) as u64, Mem::Readback)?;
    let cmd = Cmd::new(&ctx)?;
    cmd.begin(false)?;
    let r = Rec { cmds: std::slice::from_ref(&cmd), cur: Default::default(), p: &p, prof: None, labels: Default::default(), tn: m };
    let push = Push::new().u64(xb.addr).u64(x16.addr).u64(0).u64(0).u64(0).f32(0.0);
    assert!(m * k % D == 0);
    r.go("to_f16", &p.bat[TO_F16], [(m * k / D) as u32, 1, 1], push, true);
    gemm(&r, "gemm", &Lin { k, parts: vec![(ty_id(t.ty)?, wb.addr, n, 0)] }, x16.addr, yb.addr, n, 0);
    cmd.host_barrier().end()?;
    cmd.submit_wait()?;
    Ok(yb.read(0, m * n))
}

/// Test hook: y = W[r0 .. r0 + n] x for a GGUF matrix, on this device's q4_mv kernel (plain mode).
pub fn matvec(t: &Tensor, r0: usize, n: usize, x: &[f32]) -> Result<Vec<f32>> {
    let ctx = Arc::new(Context::new(false)?);
    let sg = if ctx.is_cpu() { 8 } else { 32 };
    let opts = PipelineOptions { spec: vec![ty_id(t.ty)?, PLAIN, 0, 0, 0, 0, 0, sg], subgroup_size: (sg == 32).then_some(32) };
    let pl = Pipeline::new(&ctx, "q4_mv", shaders::Q4_MV, &opts)?;
    let mut b = Vec::new();
    gpu_rows(t, r0, n, &mut b);
    let wb = Buffer::new(&ctx, b.len() as u64, Mem::Upload)?;
    wb.write(0, &b);
    let xb = Buffer::new(&ctx, 4 * x.len() as u64, Mem::Upload)?;
    xb.write(0, x);
    let yb = Buffer::new(&ctx, 4 * n as u64, Mem::Readback)?;
    let per = (256 / sg as usize) * (sg as usize / (t.cols() / 64).min(sg as usize));
    let push = Push::new().u64(wb.addr).u64(xb.addr).u64(yb.addr).u64(0).u64(0).u64(0).u64(0);
    let push = push.u32(n as u32).u32(t.cols() as u32).u32(1).u32(D as u32).u32(256).f32(1e-6);
    let cmd = Cmd::new(&ctx)?;
    cmd.begin(false)?;
    cmd.dispatch(&pl, [n.div_ceil(per) as u32, 1, 1], &push.0).host_barrier().end()?;
    cmd.submit_wait()?;
    Ok(yb.read(0, n))
}
