//! Qwen4 (llama.cpp GGUF) on the GPU: decode (one token per submission of a command buffer recorded once) and
//! chunked prefill (re-recorded per chunk).
//!
//! Weights stay in their GGUF formats (blocks padded to u32 alignment, see `q4.glsl`) and are decoded inside the
//! kernels: by the matrix-vector kernels in decode, while staging tiles of the f16 cooperative-matrix GEMMs in
//! prefill. Dense weights live in VRAM; experts too while they fit, the rest in host memory behind the shared
//! VRAM expert cache (`cache.rs`), and any the GPU's host-memory limit has no room for in the mapped file, staged
//! as passes route to them (`cold.rs`). The CPU gathers the token embeddings and the 16 PLE table rows per token (the
//! 11 GB table stays mmapped); everything else runs on the GPU. The math is `cpu_ref::qwen4`'s; see PLAN-qwen4.md.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};
use model::ggml::GgmlType;
use model::gguf::Tensor;
use model::qwen4::{Config, Hc, Layer, Mixer, Ple, Weights, row};
use vk::{Buffer, Cmd, Context, HostEvent, Mem, Pipeline, PipelineOptions, Push, Timestamps};

use super::{Arena, Pack, Rec, cache, ty_id};

mod cold;
mod park;
mod ple_cache;
pub mod vision;

use ple_cache::PleCache;

/// Decode attention workgroups per head (split-K).
const SPLITS: usize = 8;
/// Query heads sharing each KV read during decode. Must divide the eight queries per KV head.
const ATTN_GROUP: u32 = 4;
/// Pooled keys scored per serial decode workgroup (multiples of 256 / 8 lanes).
const SCORE_KEYS: u32 = 64;
const WAVE_SIZE: u32 = 32;
/// Most consecutive tokens per decode step.
pub const NT: usize = 4;
const PLE_RING: usize = 16;
/// Prefill chunk (tokens per recording; QWEN4_CHUNK overrides it). Its scratch is borrowed from the expert cache
/// while a prompt runs.
const CHUNK: usize = 4096;
/// The default with q4r KV: a larger tile amortizes expert padding and per-chunk uploads.
const SINGLE_CHUNK: usize = 15872; // whole GEMM tiles, under IK_RING
/// The expert usage profile (cache.rs), in ~/.cache/banana
const PROFILE: &str = "expert-usage-qwen4.bin";
/// Positions per KV page (q4_attn_prep, q4_attn, q4_score). A page holds, per attention layer, K and V
/// [KV_PAGE][2 heads] records of 512 bytes (f16), 272 (q8_0) or 144 (q4r), then the pooled keys (512
/// bytes per block of 4); with q2r blocks of 4 positions, KV_BLOCK bytes each (q4_kv.glsl).
const KV_PAGE: usize = 1024;
/// KV formats (QWEN4_KV): f16, q8_0 (the default: 8 f16 scales, one per 32 values, then 256 int8 per head), or
/// 4-bit Gaussian levels with an f16 scale per 32 values (q4r), or about 2 bits a value, the newest IK_RING
/// positions also as q4r (q2r: q4_kv.glsl); all but f16 Hadamard-rotated
const KV_F16: u32 = 0;
const KV_Q8: u32 = 1;
const KV_Q4R: u32 = 2;
const KV_Q2R: u32 = 3;
const KV_BLOCK: usize = 1128;
/// f32s of a position in the 4-bit ring
const KV_HOT: usize = 144;
/// Positions in the ring of raw indexer keys (q4_attn_prep: a block's pooling reads its 4; a chunk writes all of
/// its own first), and in q2r's 4-bit KV ring.
const IK_RING: usize = 16384;
/// Positions of the 4-bit ring a snapshot keeps: the block of the MTP block's earliest next row (NT - 1 back)
const KV_TAIL: usize = 3 + NT - 1;
/// Layers per prefill command buffer (each stays well under the GPU job timeout).
const LAYERS_PER_CMD: usize = 4;
/// K splits of the prefill hc_down GEMM (k = 8192 but only 260 columns: too few workgroups unsplit).
const HC_KS: usize = 4;
/// Bytes of indexer scores per prefill score/select pass (bounds its token group at long contexts).
const SCORE_BYTES: usize = 32 << 20;
const D: usize = 2048;
/// Prefill positions whose routes QWEN4_DEBUG keeps.
const PROUTES: usize = 512;
const HC: usize = 4;

/// Bytes of RAM programs can still take (the page cache included).
fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    Some(kb.trim().trim_end_matches(" kB").parse::<u64>().ok()? << 10)
}

/// The ggml type of a `q4.glsl` type id.
fn ty_of(id: u32) -> GgmlType {
    use GgmlType::*;
    [F32, F16, BF16, Q8_0, Q4K, Q5K, Q6K, IQ4XS, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1M][id as usize]
}

/// Rows r0 .. r0 + n of a matrix in the GPU layout: Q6_K blocks get 6 pad bytes at the end, IQ3_S blocks move their
/// f16 scale from the front to the back and get 2 pad bytes (112: every field aligned), the rest are as stored.
fn gpu_rows(t: &Tensor, r0: usize, n: usize, out: &mut Vec<u8>) {
    let rb = t.ty.row_bytes(t.cols());
    let src = &t.data[r0 * rb..(r0 + n) * rb];
    match t.ty {
        GgmlType::Q6K => src.chunks_exact(210).for_each(|b| out.extend_from_slice(&[b, &[0; 6]].concat())),
        GgmlType::IQ3S => src.chunks_exact(110).for_each(|b| {
            out.extend_from_slice(&b[2..]);
            out.extend_from_slice(&[b[0], b[1], 0, 0]);
        }),
        _ => out.extend_from_slice(src),
    }
}

fn gpu_row_bytes(t: GgmlType, k: usize) -> usize {
    let pad = match t {
        GgmlType::Q6K => 6,
        GgmlType::IQ3S => 2,
        _ => 0,
    };
    t.row_bytes(k) / t.block_bytes() * (t.block_bytes() + pad)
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
    Delta { proj: Lin, conv: u64, dt: u64, a: u64, norm: u64, out: Lin, ring: u64, state: u64, ck: u64 },
    Attn { proj: Lin, qn: u64, kn: u64, iqn: u64, ikn: u64, o: Lin, kc: u64, vc: u64, ikc: u64, pooled: u64 },
}

struct PleA {
    kv: Lin,
    gk: u64,
    gq: u64,
    gc: u64,
    conv: u64,
}

/// The MTP block beyond its layer (the last of `Graph::layers`).
struct MtpA {
    eh: Lin,
    /// [enorm 2048 | hnorm 4 x 2048]
    norms: u64,
    head: HcA,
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
    /// some experts are cold (`cold.rs`): the doorbells (gpu, cpu) around the layer's routed experts
    cold: Option<(Arc<HostEvent>, Arc<HostEvent>)>,
}

pub struct Pipes {
    ctx: Arc<Context>,
    /// q4_mv by (type, mode, tokens, LDS floats), made when first needed
    mv: std::cell::RefCell<HashMap<(u32, u32, u32, u32, u32), Arc<Pipeline>>>,
    moe: HashMap<(u32, u32), Pipeline>,
    gemm: HashMap<u32, Pipeline>,
    hc_gemm_q8: Option<Pipeline>,
    dense: HashMap<u32, Pipeline>,
    /// for Q8_0 weights, and its input
    gemm8: Pipeline,
    to_i8: Pipeline,
    combine: Pipeline,
    /// the IQ codebooks (q4.glsl's q4_grid)
    grid: Buffer,
    bat: Vec<Pipeline>,
    delta_prep: Pipeline,
    delta_scan: Pipeline,
    group: Pipeline,
    copy: Pipeline,
    topk: Pipeline,
    delta: Pipeline,
    attn_prep: Pipeline,
    cold_kv: Pipeline,
    decode_score: Vec<Pipeline>,
    iscore: Pipeline,
    pattn: Pipeline,
    pselect: Pipeline,
    /// `pselect` of f16 scores
    pselect16: Pipeline,
    vit: Pipeline,
    vit_attn: Pipeline,
    select: Pipeline,
    attn: Pipeline,
    attn_merge: Pipeline,
    ple: Pipeline,
}

/// The input row of slot s holding `tok`: its image embedding, or the token's.
fn embed(imgs: &[Image], tok_embd: &Tensor, s: usize, tok: u32, x: &mut [f32]) {
    match imgs.iter().find(|i| (i.start..i.start + i.nx * i.ny).contains(&s)) {
        Some(i) => x.copy_from_slice(&i.emb[(s - i.start) * D..][..D]),
        None => row(tok_embd, tok as usize, x),
    }
}

/// An image in the context: embeddings [nx * ny][D] for slots start ..
struct Image {
    /// Identifies its content.
    key: u64,
    start: usize,
    nx: usize,
    ny: usize,
    emb: Vec<f32>,
}

/// Decode scratch (up to NT tokens, each [t][..]).
struct Scratch {
    res: u64,
    /// the trunk's final residual streams of the last decode (or prefill's last token): the MTP block's h
    h: u64,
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
    /// q4_mv router and output modes' workgroup counters (left at 0)
    ctr: u64,
    /// the output's per-workgroup argmax partials
    apart: u64,
}

/// Prefill scratch for `tn` tokens. `big` is shared by phases that never overlap: the hyper-connection gates
/// [tn][8192]; the mixer's proj [tn][12352] (+ delta net: dq [tn][8256]; attention: qr [tn][4096] and the attention
/// partials [tn][16][258]); the experts' outputs [tn x 8][2048]; PLE kv [tn][10240] and its conv inputs [tn][8192].
/// What else is never live together shares memory too, since prefill caches as many experts as this leaves room for:
/// m16 lies over dq and qr; act16, y and the delta net's o over xn16.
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
    /// an int8 GEMM input of up to 8192 columns, and its scales [k / 256][rows]
    a8: u64,
    as8: u64,
    big: u64,
}

impl PScratch {
    /// Layout from `base`; also returns the size in bytes, and the token group of a score pass.
    fn new(base: u64, tn: usize, max_ctx: usize, top: usize) -> (Self, u64, usize) {
        let mut a = Arena { base, off: 0 };
        let tn = tn.next_multiple_of(256); // the int8 GEMMs write whole tiles
        let group = (SCORE_BYTES / max_ctx).clamp(1, tn);
        let res = a.f32s(tn * HC * D);
        let xn16 = a.f32s(tn * HC * D / 2);
        let big = a.f32s(tn * (12352 + 8256));
        let s = Self {
            res,
            xn16,
            rinv: a.f32s(tn * 4),
            lo: a.f32s(HC_KS * tn * 260),
            l16: a.f32s(tn * 128),
            x16: a.f32s(tn * D / 2),
            m16: big + (4 * tn * 12352) as u64,
            y: xn16 + (4 * tn * 2048) as u64,
            e16: a.f32s(tn * D / 2),
            iqr: a.f32s(tn * 512),
            scores: a.f32s(group * (max_ctx / 4).div_ceil(2)),
            sel: a.f32s(tn * top),
            rl: a.f32s(tn * 257),
            ids: a.f32s(tn * 8),
            wts: a.f32s(tn * 9),
            list: a.f32s(tn * 8),
            tiles: a.f32s(4 + 4 * (8 * tn / 256 + 256)),
            act16: xn16,
            sact16: a.f32s(tn * 256),
            gates: a.f32s(tn * 4),
            a8: a.f32s(tn * HC * D / 4),
            as8: a.f32s(tn * HC * D / 256),
            big,
        };
        (s, a.off, group)
    }
}

pub struct Engine {
    ctx: Arc<Context>,
    ple_ev: Arc<HostEvent>,
    _keep: Vec<Buffer>,
    cache: cache::ExpertCache,
    /// experts neither VRAM nor the GTT limit had room for (None: there are none)
    cold: Option<cold::ColdTier>,
    state: Buffer,
    /// Prompt snapshot: the committed recurrent state, live indexer tails, and the trunk's last streams.
    snap: Buffer,
    snap_fixed: Vec<(u64, u64, u64)>, // (live offset, snapshot offset, bytes)
    snap_keys: Vec<(u64, u64, usize, usize)>, // (live ring offset, snapshot offset, tail rows, f32s a row)
    /// first position the 4-bit KV ring still holds (a multiple of 4; the shaders' params[2])
    kv_hot: usize,
    snap_at: Option<usize>,
    /// other conversations, the most recent last
    parked: Vec<park::Parked>,
    /// bytes of one KV page (KV_PAGE positions of every attention layer; the buffer is the cache's)
    kv_page: u64,
    io: Buffer,
    /// prefill host input: [pos0 u32 | at 256: embeddings f32 [T][D] | then PLE rows f32 [T][16 x 128]]
    pio: Buffer,
    /// RoPE positions of every slot (see `rope_pos`)
    rpos: Buffer,
    /// the images in the context, in order
    imgs: Vec<Image>,
    logits: Buffer,
    /// each token's argmax (from the GPU)
    amax: Buffer,
    routes: Buffer,
    debug: Option<Buffer>,
    proutes: Option<Buffer>,
    /// decode of nt tokens: cmds[nt - 1]; the MTP block for nt rows: mcmds[nt - 1]
    cmds: Vec<Cmd>,
    mcmds: Vec<Cmd>,
    mrows: Vec<Cmd>,
    dlogits: Buffer,
    /// prefill command buffers (a chunk is split over them, LAYERS_PER_CMD layers each)
    pcmd: Vec<Cmd>,
    prof: Option<Timestamps>,
    /// profile labels: decode of nt tokens at nt - 1, then prefill
    labels: Vec<Vec<String>>,
    /// tokens in the last decode
    last_nt: usize,
    /// q4_delta's params[1] for the next step: a verify was cut short, the delta-net states are in checkpoint slot
    /// from - 1
    from: u32,
    g: Graph,
    p: Pipes,
    w: Weights,
    ple_cache: Option<PleCache>,
    dvocab: Option<DraftVocab>,
    tokens: Vec<u32>,
    /// the last decode's experts, not yet shown to the cache (`observe`)
    routes_seen: Vec<u32>,
    /// (pos, token): slot 0 of the decode inputs already holds this token's (`draft` prepares the next verify)
    pre: Option<(usize, u32)>,
    pub n_layers: usize,
    pub chunk: usize,
    keep_step_tail: bool,
    pub vocab: usize,
    pub max_ctx: usize,
    pub pos: usize,
}

/// A load that failed because the experts the GPU's host-memory limit (GTT) forces into VRAM do not fit beside the
/// KV cache; `fit`: the largest context (a multiple of 64k) that leaves them room.
#[derive(Debug)]
pub struct NoFit {
    pub need: u64,
    pub free: u64,
    pub fit: usize,
}

impl std::fmt::Display for NoFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        write!(f, "experts do not fit: {:.2} GiB must be in VRAM, {:.2} GiB free beside the KV cache", gib(self.need), gib(self.free))?;
        if self.fit > 0 {
            write!(f, "; -c {} fits", self.fit)?;
        }
        Ok(())
    }
}

impl std::error::Error for NoFit {}

impl Engine {
    /// Loads the GGUF at `path` for contexts up to `max_ctx`, KV cache format `kv` (f16, q8 or q4r), with or
    /// without the MTP block (`draft`; without it, plain decoding leaves its experts' and KV's VRAM to the expert
    /// cache, and prefill skips it). QWEN4_LAYERS=n keeps only the first n layers (and no output head: for checking
    /// layer outputs against the CPU reference on small machines); QWEN4_DEBUG=1 (or QWEN4_LAYERS) keeps every
    /// layer's residual of the last token (`layer_res`).
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, mtp: bool, kv: &str) -> Result<Self> {
        Self::load_inner(path, None, max_ctx, mtp, kv)
    }

    /// `load_with` with MTP, its block taken from the GGUF at `draft`: another quant of the same model, whose
    /// better-kept block drafts more tokens that verify (drafts change the speed of speculative decoding, never
    /// what it samples).
    pub fn load_drafting(path: impl AsRef<Path>, draft: &Path, max_ctx: usize, kv: &str) -> Result<Self> {
        Self::load_inner(path, Some(draft), max_ctx, true, kv)
    }

    fn load_inner(path: impl AsRef<Path>, draft: Option<&Path>, max_ctx: usize, mtp: bool, kv: &str) -> Result<Self> {
        let mut w = Weights::load(path)?;
        if let Some(d) = draft {
            w.mtp = Weights::load(d)?.mtp;
            ensure!(w.mtp.is_some(), "{}: no MTP block", d.display());
        }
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
        let kvf = match kv {
            "f16" => KV_F16,
            "q8" => KV_Q8,
            "q4r" => KV_Q4R,
            "q2r" => KV_Q2R,
            v => anyhow::bail!("KV format {v}: f16, q8, q4r or q2r"),
        };
        let pipes = pipelines(&ctx, kvf)?;

        // the trunk's layers, then the MTP block's (not with QWEN4_LAYERS)
        let wl: Vec<&Layer> = w.layers[..n_layers].iter().chain(w.mtp.as_ref().filter(|_| partial.is_none() && mtp).map(|m| &m.layer)).collect();
        // experts: per layer 256 blobs [gate | up | down], placed once the VRAM left is known (below)
        let ff = cfg.n_ff_exp;
        ensure!(ff == 512 && cfg.n_expert_used == 8, "q4_moe down assumes 8 experts of width 512 per token");
        let mut blobs = Vec::new();
        let mut ex = Vec::new(); // (gate/up type, down type, up offset, down offset)
        for (li, l) in wl.iter().enumerate() {
            ensure!(l.gate_exps.ty == l.up_exps.ty, "layer {li}: gate and up experts differ in type");
            let gu = gpu_row_bytes(l.gate_exps.ty, D);
            let dn = gpu_row_bytes(l.down_exps.ty, ff);
            // (+ slack: the codebook formats' aligned loads may read a few bytes past the last block)
            blobs.push((2 * ff * gu + D * dn + 64).next_multiple_of(256));
            ex.push((ty_id(l.gate_exps.ty)?, ty_id(l.down_exps.ty)?, (ff * gu) as u32, (2 * ff * gu) as u32));
        }

        // dense weights, norms, tables: one VRAM buffer the CPU can write (the expert tables are edited in place)
        let mut pk = Pack::default();
        let hc = |pk: &mut Pack, h: &Hc| -> Result<HcA> {
            Ok(HcA { norm: pk.f32(&h.norm), down: Lin::new(pk, &[&h.down])?, up: Lin::new(pk, &[&h.up])? })
        };
        let zero = pk.put(&[0u8; 4 * D]); // also the u32 expert id 0
        let one = pk.f32(&[1.0]);
        let ablate = match crate::ABLATION.lock().unwrap().as_deref() {
            Some(b) => {
                let k = b.len() / (4 * D);
                ensure!(b.len() % (4 * D) == 0 && (1..=4).contains(&k), "ablation: want 1 to 4 rows of {D} f32");
                Some((pk.put(b), k as u64))
            }
            None => None,
        };
        let mut layers = Vec::new();
        for (li, l) in wl.iter().enumerate() {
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
                    ck: 0,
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
                cold: None,
            });
        }
        let head = (partial.is_none()).then(|| -> Result<_> { Ok((hc(&mut pk, &w.head_hc)?, Lin::new(&mut pk, &[&w.output])?)) }).transpose()?;
        let mtp = match (&w.mtp, wl.len() > n_layers) {
            (Some(m), true) => {
                let mut norms = m.enorm.clone();
                norms.extend_from_slice(&m.hnorm);
                Some(MtpA { eh: Lin::new(&mut pk, &[&m.eh_proj])?, norms: pk.f32(&norms), head: hc(&mut pk, &m.head_hc)? })
            }
            _ => None,
        };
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
        let mtp = mtp.map(|mut m| {
            m.eh.rebase(base);
            m.norms += base;
            rebase_hc(&mut m.head);
            m
        });
        let (zero, one) = (base + zero, base + one);
        let ablate = ablate.map(|(q, k)| (base + q, k));

        // recurrent state and caches: delta-net conv rings and S, KV, indexer keys, the PLE ring (zeroed by reset)
        let mut st = Arena { base: 0, off: 0 };
        let mut saved = Arena { base: 0, off: 0 };
        let mut snap_fixed = Vec::new();
        let mut snap_keys = Vec::new();
        for (i, l) in layers.iter_mut().enumerate() {
            match &mut l.mix {
                MixA::Delta { ring, state, ck, .. } => {
                    *ring = st.f32s(8 * 8192);
                    *state = st.f32s(32 * 128 * 128);
                    let bytes = st.off - *ring;
                    snap_fixed.push((*ring, saved.f32s(bytes as usize / 4), bytes));
                    // save() settles a rollback first. A checkpoint is overwritten before its next use.
                    *ck = st.f32s((NT - 1) * 32 * 128 * 128);
                }
                MixA::Attn { ikc, vc, .. } => {
                    *ikc = st.f32s(IK_RING * 128);
                    // Pooling reads the three preceding keys. The next MTP update can start up to NT-1
                    // positions earlier than the trunk, when it catches up after a wide verify.
                    let tail = if i < n_layers { 3 } else { 3 + NT - 1 };
                    snap_keys.push((*ikc, saved.f32s(tail * 128), tail, 128));
                    if kvf == KV_Q2R {
                        *vc = st.f32s(IK_RING * KV_HOT);
                        snap_keys.push((*vc, saved.f32s(KV_TAIL * KV_HOT), KV_TAIL, KV_HOT));
                    }
                }
            }
        }
        let ple_ring = st.f32s(PLE_RING * HC * D);
        snap_fixed.push((ple_ring, saved.f32s(PLE_RING * HC * D), st.off - ple_ring));
        let mut a = st;
        let mut s = Scratch {
                res: a.f32s(NT * HC * D),
                h: a.f32s(NT * HC * D),
                lo: a.f32s(NT * 4 * 260),
                rinv: a.f32s(NT * 4),
                x: a.f32s(NT * D),
                proj: a.f32s(NT * 12352),
                mixo: a.f32s(NT * 4096),
                qr: a.f32s(NT * 4096),
                iqr: a.f32s(NT * 512),
                part: a.f32s(NT * 16 * SPLITS * 258),
                scores: a.f32s(NT * max_ctx / 4),
                sel: a.f32s(NT * cfg.idx_top_k / 4),
                rl: a.f32s(NT * 257),
                ids: a.f32s(NT * 8),
                wts: a.f32s(NT * 9),
                act: a.f32s(NT * 9 * ff),
                moe: a.f32s(NT * D),
                ctr: a.f32s(64),
                apart: a.f32s(NT * 2 * w.output.rows().div_ceil(8)),
        };
        let state = Buffer::new(&ctx, a.off, Mem::Device)?;
        // Multi-token verifies may leave several trunk rows for the next MTP update.
        snap_fixed.push((s.h, saved.f32s(NT * HC * D), (NT * HC * D * 4) as u64));
        let snap = Buffer::new(&ctx, saved.off, Mem::Device)?;
        let sb = state.addr;
        for x in [
            &mut s.res, &mut s.h, &mut s.lo, &mut s.rinv, &mut s.x, &mut s.proj, &mut s.mixo, &mut s.qr, &mut s.iqr, &mut s.part,
            &mut s.scores, &mut s.sel, &mut s.rl, &mut s.ids, &mut s.wts, &mut s.act, &mut s.moe, &mut s.ctr, &mut s.apart,
        ] {
            *x += sb;
        }
        for l in layers.iter_mut() {
            match &mut l.mix {
                MixA::Delta { ring, state, ck, .. } => {
                    *ring += sb;
                    *state += sb;
                    *ck += sb;
                }
                MixA::Attn { ikc, vc, .. } => {
                    *ikc += sb;
                    *vc += sb; // the 4-bit ring (q2r; set below otherwise)
                }
            }
        }
        let ple_ring = sb + ple_ring;

        // KV: pages of KV_PAGE positions, each holding every attention layer's K, V [KV_PAGE][2][256] (QWEN4_KV format) and
        // pooled indexer keys [KV_PAGE / 4][128] (f16 with q4r, f32 with f16 and q8), or q2r blocks; the pages past the context in use
        // lend their VRAM to the expert cache. Never cleared: every position is written before it is read.
        let rec = [512, 272, 144, 0][kvf as usize];
        let key_bytes = [512, 512, 256, KV_BLOCK][kvf as usize];
        let kv_layer = KV_PAGE * 4 * rec + KV_PAGE / 4 * key_bytes;
        let n_attn = layers.iter().filter(|l| matches!(l.mix, MixA::Attn { .. })).count();
        let kv_page = (n_attn * kv_layer).next_multiple_of(4096) as u64;
        let kv = Buffer::new(&ctx, kv_page * max_ctx.div_ceil(KV_PAGE) as u64, Mem::Device)?;
        let mut ai = 0;
        for l in layers.iter_mut() {
            if let MixA::Attn { kc, vc, pooled, .. } = &mut l.mix {
                *kc = kv.addr + (ai * kv_layer) as u64;
                if kvf == KV_Q2R {
                    *pooled = *kc + 264 * 4; // in each block, after K and V
                } else {
                    *vc = *kc + (KV_PAGE * 2 * rec) as u64;
                    *pooled = *vc + (KV_PAGE * 2 * rec) as u64;
                }
                ai += 1;
            }
        }

        // host io: [pos u32, checkpoint slot + 1 or 0 (see q4_delta); at 128: the MTP rows' first pos | at 256:
        // embeddings f32 [NT][D] | at 256 + 4 NT D: PLE rows f32 [NT][16 x 128] | at 256 + 8 NT D: the MTP rows'
        // embeddings f32 [NT][D]]
        let io = Buffer::new(&ctx, (256 + 12 * D * NT) as u64, Mem::Upload)?;
        let default_chunk = if kvf >= KV_Q4R { SINGLE_CHUNK } else { CHUNK };
        let requested_chunk = std::env::var("QWEN4_CHUNK").ok().map(|v| v.parse::<usize>()).transpose()?;
        let chunk = requested_chunk.unwrap_or(default_chunk);
        ensure!(chunk + 3 <= IK_RING, "prefill chunk over {} tokens", IK_RING - 3);
        let pio = Buffer::new(&ctx, (256 + 8 * D * chunk) as u64, Mem::Upload)?;
        let rpos = Buffer::new(&ctx, 16 * (max_ctx + 1) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, (4 * vocab * NT) as u64, Mem::Readback)?;
        let amax = Buffer::new(&ctx, (4 * NT + 4) as u64, Mem::Readback)?; // + the draft's
        let dlogits = Buffer::new(&ctx, (4 * vocab) as u64, Mem::Readback)?;
        let dvocab = mtp.is_some().then(|| DraftVocab::new(&ctx, &w.output)).transpose()?;
        let routes = Buffer::new(&ctx, (32 * n_layers * NT) as u64, Mem::Readback)?;
        let debug = debug.then(|| Buffer::new(&ctx, (4 * HC * D * n_layers) as u64, Mem::Readback)).transpose()?;
        let proutes = debug.is_some().then(|| Buffer::new(&ctx, (32 * n_layers * PROUTES) as u64, Mem::Readback)).transpose()?;

        // experts: in host memory, read over PCIe through the expert cache, except the MTP block's (not cached) and
        // those the GPU's host-memory limit (GTT, about half of RAM by default; less 1 GiB) forces into VRAM: the
        // most used per byte by the usage profile (without one, the largest blobs), which stay there. All other
        // VRAM is the cache, with the KV pages past the context in use. Should VRAM and GTT together be short,
        // the least used stay cold in the mapped file, staged into a GTT ring as passes need them (`cold.rs`).
        // BANANA_HOST_CAP_GB stands in for the GTT limit (to try a smaller machine's).
        let gib = |v: f64| (v * (1u64 << 30) as f64) as u64;
        let env_gb = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
        let (budget, used, _) = ctx.memory_budget().into_iter().find(|h| h.2).unwrap_or((0, 0, true));
        let free = budget.saturating_sub(used).saturating_sub(gib(env_gb("BANANA_VRAM_HEADROOM_GB", 0.25)));
        let host_cap = match std::env::var("BANANA_HOST_CAP_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            Some(v) => gib(v),
            None => ctx.memory_budget().into_iter().find(|h| !h.2).map_or(u64::MAX, |h| h.0.saturating_sub(h.1)).saturating_sub(gib(1.0)),
        };
        let ne = cfg.n_expert;
        let usage = cache::load_profile(PROFILE, n_layers, ne);
        let mut resident: Vec<Vec<bool>> = (0..layers.len()).map(|li| vec![li >= n_layers; ne]).collect();
        let mut cold: Vec<Vec<bool>> = vec![vec![false; ne]; layers.len()];
        let mut in_ram: u64 = (0..n_layers).map(|li| (blobs[li] * ne) as u64).sum();
        let mut order: Vec<(usize, usize)> = (0..n_layers).flat_map(|li| (0..ne).map(move |e| (li, e))).collect();
        let per_byte = |&(li, e): &(usize, usize)| usage[li][e] / blobs[li] as f32;
        order.sort_by(|a, b| per_byte(b).total_cmp(&per_byte(a)).then(blobs[b.0].cmp(&blobs[a.0])).then(b.0.cmp(&a.0)));
        let top = cfg.idx_top_k / cfg.kpool;
        // the VRAM the trunk's experts may take beside prefill chunks of the smallest size (then nothing is cold:
        // the chunk is cut instead, below) and of full size (placing cold experts)
        let mtp_vram: u64 = (n_layers..layers.len()).map(|li| (blobs[li] * ne) as u64).sum();
        // (+ a margin: the cache rounds its buffer down to whole slots of each format, and prefill must still be
        // able to borrow a full chunk's scratch from it, or it allocates more VRAM than there is)
        let margin = 256u64 << 20;
        let room_for = |chunk: usize| free.saturating_sub(mtp_vram + margin).saturating_sub(PScratch::new(0, chunk, max_ctx, top).1);
        let room = room_for(chunk);
        // room in RAM for the n-gram table (`PleCache::fill`) and 3 GiB to spare, as far as VRAM takes the experts instead
        let ngram_ram = w.ple_table.as_ref().filter(|_| crate::NGRAM_RAM.load(std::sync::atomic::Ordering::Relaxed)).map(|t| t.data.len() as u64);
        let ram = ngram_ram.zip(mem_available()).map_or(u64::MAX, |(t, m)| m.saturating_sub(t + gib(3.0)));
        let host_cap = host_cap.min(ram.max(in_ram.saturating_sub(room)));
        let (mut ring, mut slot) = (0u64, 0u64);
        if in_ram.saturating_sub(host_cap) <= room_for(256) {
            for &(li, e) in &order {
                if in_ram <= host_cap {
                    break;
                }
                resident[li][e] = true;
                in_ram -= blobs[li] as u64;
            }
        } else {
            // the hottest in VRAM while there is room, the next under the GTT limit, the rest cold; the ring the
            // cold ones need comes out of the GTT limit too, so place again until it is big enough
            loop {
                let cap = host_cap.saturating_sub(ring);
                let (mut v, mut h) = (0u64, 0u64);
                for &(li, e) in &order {
                    let b = blobs[li] as u64;
                    resident[li][e] = v + b <= room;
                    cold[li][e] = !resident[li][e] && h + b > cap;
                    if resident[li][e] {
                        v += b;
                    } else if !cold[li][e] {
                        h += b;
                    }
                }
                in_ram = h;
                slot = (0..n_layers).filter(|&li| cold[li].contains(&true)).map(|li| blobs[li] as u64).max().unwrap_or(0);
                let need = cold::ring_bytes((0..n_layers).map(|li| cold[li].iter().filter(|&&c| c).count()), slot);
                if need <= ring {
                    break;
                }
                ring = need;
                ensure!(ring < host_cap, "the GPU's host-memory limit ({:.2} GiB) leaves no room for staging cold experts", host_cap as f64 / gib(1.0) as f64);
            }
        }
        let in_vram: u64 = (0..layers.len()).map(|li| resident[li].iter().filter(|&&r| r).count() as u64 * blobs[li] as u64).sum();
        // deep in the context the KV pages are taken, so prefill scratch comes from the cache's own buffer: the
        // chunk must fit there (only short of VRAM, as with f16 KV at 262k, is it made smaller)
        let mut chunk = chunk;
        while chunk > 256 && PScratch::new(0, chunk, max_ctx, top).1 > free.saturating_sub(in_vram) {
            chunk /= 2;
        }
        if in_vram > free {
            // the context whose KV leaves room for them and full prefill chunks
            let short = in_vram + PScratch::new(0, CHUNK, max_ctx, top).1 - free;
            let per_token = kv_page / KV_PAGE as u64;
            let fit = max_ctx.saturating_sub(short.div_ceil(per_token) as usize) / 65536 * 65536;
            return Err(NoFit { need: in_vram, free, fit }.into());
        }
        if chunk < CHUNK {
            eprintln!("  note      prefill chunk cut to {chunk} tokens: VRAM is short");
        }
        // a layer's resident experts in one VRAM buffer, the others in one host buffer, each in expert order
        let fill = |b: &Buffer, li: usize, ids: &[usize]| {
            use rayon::prelude::*;
            let (l, blob) = (wl[li], blobs[li]);
            b.bytes_mut().par_chunks_mut(blob).zip(ids).for_each(|(o, &e)| {
                let mut v = Vec::with_capacity(blob);
                gpu_rows(&l.gate_exps, e * ff, ff, &mut v);
                gpu_rows(&l.up_exps, e * ff, ff, &mut v);
                gpu_rows(&l.down_exps, e * D, D, &mut v);
                o[..v.len()].copy_from_slice(&v);
            });
        };
        let mut keep = vec![dense];
        let mut outer = Vec::new();
        let in_host = |li: usize, e: usize| !resident[li][e] && !cold[li][e];
        let mut formats: Vec<_> = blobs.iter().enumerate()
            .filter_map(|(li, &blob)| (0..ne).any(|e| in_host(li, e)).then_some(blob)).collect();
        formats.sort_unstable();
        formats.dedup();
        // A cold layer's address table moves to host memory: the CPU rewrites it while the GPU waits mid-pass, and
        // its writes into VRAM through the BAR are not ordered with the doorbell it rings in host memory after them
        // (the GPU could see the doorbell first and read a stale address). Writes to host memory are.
        let tstride = (8 * ne).next_multiple_of(256) as u64;
        let n_cold = (0..layers.len()).filter(|&li| cold[li].contains(&true)).count() as u64;
        let ctables = (n_cold > 0).then(|| Buffer::new(&ctx, n_cold * tstride, Mem::Upload)).transpose()?;
        let mut cold_layers = Vec::new();
        for (li, l) in layers.iter_mut().enumerate() {
            let blob = blobs[li] as u64;
            let res: Vec<usize> = (0..ne).filter(|&e| resident[li][e]).collect();
            let host: Vec<usize> = (0..ne).filter(|&e| in_host(li, e)).collect();
            let chill: Vec<usize> = (0..ne).filter(|&e| cold[li][e]).collect();
            let mut tp = unsafe { keep[0].ptr().add((l.table - base) as usize) } as *mut u64;
            if !chill.is_empty() {
                let ct = ctables.as_ref().unwrap();
                let off = cold_layers.len() as u64 * tstride;
                l.table = ct.addr + off;
                tp = unsafe { ct.ptr().add(off as usize) } as *mut u64;
                let (gpu, cpu) = (Arc::new(HostEvent::new(&ctx)?), Arc::new(HostEvent::new(&ctx)?));
                l.cold = Some((gpu.clone(), cpu.clone()));
                let wl = wl[li];
                cold_layers.push(cold::ColdLayer {
                    run: li,
                    table: tp,
                    experts: chill,
                    gate: wl.gate_exps.clone(),
                    up: wl.up_exps.clone(),
                    down: wl.down_exps.clone(),
                    gpu,
                    cpu,
                });
            }
            let mut table = vec![0u64; ne];
            if !res.is_empty() {
                let b = Buffer::with_priority(&ctx, res.len() as u64 * blob, Mem::Rebar, 1.0)?;
                fill(&b, li, &res);
                for (i, &e) in res.iter().enumerate() {
                    table[e] = b.addr + i as u64 * blob;
                }
                keep.push(b);
            }
            l.vram = host.is_empty() && l.cold.is_none();
            if !host.is_empty() {
                let b = Buffer::new(&ctx, host.len() as u64 * blob, Mem::Upload)?;
                fill(&b, li, &host);
                let mut home = vec![None; ne];
                for (i, &e) in host.iter().enumerate() {
                    table[e] = b.addr + i as u64 * blob;
                    home[e] = Some(table[e]);
                }
                let fmt = formats.binary_search(&(blob as usize)).unwrap();
                outer.push(cache::OuterLayer { run: li, fmt, ram: b, blob, home, table: tp });
            }
            unsafe { std::ptr::copy_nonoverlapping(table.as_ptr(), tp, ne) };
        }
        if let Some(ct) = ctables {
            keep.push(ct);
        }
        eprintln!("  experts   {:.2} GiB in VRAM, {:.2} GiB in host memory", in_vram as f64 / gib(1.0) as f64, in_ram as f64 / gib(1.0) as f64);
        // the decode passes' predicate (`cold.rs`: an aborted pass skips its rest)
        let skip = (!cold_layers.is_empty()).then(|| Buffer::new(&ctx, 256, Mem::Rebar).map(Arc::new)).transpose()?;
        let cold = if cold_layers.is_empty() {
            None
        } else {
            let tier = cold::ColdTier::new(cold_layers, Buffer::new(&ctx, ring, Mem::Upload)?, skip.clone().unwrap(), slot, ne, ff);
            eprintln!(
                "  cold      {:.2} GiB of experts left in the mapped file ({:.2} GiB of host memory stages them; {:.2} GiB of VRAM was free)",
                tier.cold_bytes() as f64 / gib(1.0) as f64,
                tier.ring_bytes() as f64 / gib(1.0) as f64,
                free as f64 / gib(1.0) as f64
            );
            if in_vram < gib(1.0) {
                eprintln!("  note      almost no VRAM was free for experts: is another program using the GPU? Decoding will be slow.");
            }
            Some(tier)
        };
        let cache = cache::ExpertCache::new(&ctx, outer, n_layers, free - in_vram, Some(kv), ne, PROFILE)?;
        eprintln!("  cache     {:.2} GiB of host experts cached in VRAM", cache.cached_bytes() as f64 / (1u64 << 30) as f64);

        let prof = std::env::var_os("BANANA_PROFILE").map(|_| Timestamps::new(&ctx, 8192)).transpose()?;
        let cmds = (0..NT).map(|_| Cmd::new(&ctx)).collect::<Result<Vec<_>>>()?;
        // (+ one more per cold layer: its command buffer ends before the layer's routed experts)
        let pcmd = (0..n_layers.div_ceil(LAYERS_PER_CMD) + 1 + n_cold as usize).map(|_| Cmd::new(&ctx)).collect::<Result<Vec<_>>>()?;
        let ple_ev = Arc::new(HostEvent::new(&ctx)?);
        let g = Graph {
            cfg: cfg.clone(),
            ple_ev: ple_ev.clone(),
            layers,
            n_trunk: n_layers,
            mtp,
            dlogits: dlogits.addr,
            head,
            dhead: dvocab.as_ref().map(|d| d.lin()),
            s,
            io: io.addr,
            rpos: rpos.addr,
            ple_ring,
            zero,
            zeros: zero,
            one,
            ablate,
            routes: routes.addr,
            logits: logits.addr,
            amax: amax.addr,
            debug: debug.as_ref().map(|b| b.addr),
            proutes: proutes.as_ref().map(|b| b.addr),
            max_ctx,
            pg: (kv_page / 4096) as u32,
            kvf,
            skip,
        };
        let mut labels = (1..=NT).map(|nt| g.record(&cmds[nt - 1], &pipes, prof.as_ref(), nt)).collect::<Result<Vec<_>>>()?;
        labels.push(Vec::new());
        let mcmds = match g.mtp {
            Some(_) => (1..=NT).map(|nt| -> Result<Cmd> {
                let c = Cmd::new(&ctx)?;
                g.record_mtp(&c, &pipes, nt, true)?;
                Ok(c)
            }).collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let mrows = if mcmds.is_empty() {
            Vec::new()
        } else {
            (1..=NT).map(|nt| -> Result<Cmd> {
                let c = Cmd::new(&ctx)?;
                g.record_mtp(&c, &pipes, nt, false)?;
                Ok(c)
            }).collect::<Result<Vec<_>>>()?
        };
        let mut e = Self {
            ctx,
            ple_ev,
            _keep: keep,
            cache,
            cold,
            state,
            snap,
            snap_fixed,
            snap_keys,
            kv_hot: 0,
            snap_at: None,
            parked: Vec::new(),
            kv_page,
            io,
            pio,
            rpos,
            imgs: Vec::new(),
            logits,
            amax,
            routes,
            debug,
            proutes,
            cmds,
            mcmds,
            mrows,
            dlogits,
            pcmd,
            prof,
            labels,
            last_nt: 1,
            from: 0,
            g,
            p: pipes,
            vocab,
            n_layers,
            chunk,
            keep_step_tail: requested_chunk.is_none() && default_chunk == SINGLE_CHUNK,
            max_ctx,
            pos: 0,
            tokens: Vec::new(),
            routes_seen: Vec::new(),
            pre: None,
            ple_cache: w.ple_table.as_ref().and_then(|t| PleCache::new(&w.gguf, t)),
            dvocab,
            w,
        };
        // everything but these is in VRAM or pinned host memory now: free its file pages
        let keep: Vec<&[u8]> = [Some(e.w.tok_embd.data), Some(e.w.output.data), e.w.ple_table.as_ref().map(|t| t.data)].into_iter().flatten().collect();
        e.w.gguf.release_except(&keep);
        if let (Some(c), Some(t), Some(_)) = (&e.ple_cache, &e.w.ple_table, ngram_ram) {
            c.fill(t);
        }
        if let Some(c) = &e.cold {
            c.prefetch();
        }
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
        self.kv_hot = 0;
        self.last_nt = 1;
        self.from = 0;
        self.tokens.clear();
        self.imgs.clear();
        self.snap_at = None;
        self.routes_seen.clear();
        self.pre = None;
        if let Some(d) = &mut self.dvocab {
            d.seen = 0;
        }
        Ok(())
    }

    /// The tokens run so far (a prompt's, then each one fed back).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Snapshots the recurrent state and the trunk's last streams at the current position (`restore` returns to
    /// it; KV and pooled keys need no copy: positions are written before they are read).
    pub fn save(&mut self) -> Result<()> {
        self.settle()?;
        self.state_copy(self.pos, true)?;
        self.snap_at = Some(self.pos);
        Ok(())
    }

    /// The position of the last `save`, if any.
    pub fn saved(&self) -> Option<usize> {
        self.snap_at
    }

    /// Goes back to the last `save` (dropping the tokens and images after it).
    pub fn restore(&mut self) -> Result<()> {
        let at = self.snap_at.ok_or_else(|| anyhow::anyhow!("nothing saved"))?;
        self.state_copy(at, false)?;
        self.pos = at;
        // the ring may have moved on: older positions are read from their 2-bit blocks
        self.kv_hot = self.kv_hot.min(at.saturating_sub(NT - 1) & !3);
        self.from = 0;
        self.pre = None;
        self.tokens.truncate(at);
        self.imgs.retain(|i| i.start < at);
        Ok(())
    }

    fn state_copy(&self, pos: usize, save: bool) -> Result<()> {
        let c = Cmd::new(&self.ctx)?;
        c.begin(false)?;
        let copy = |live, snap, bytes| {
            if save {
                c.copy(&self.state, live, &self.snap, snap, bytes);
            } else {
                c.copy(&self.snap, snap, &self.state, live, bytes);
            }
        };
        for &(live, snap, bytes) in &self.snap_fixed {
            copy(live, snap, bytes);
        }
        for &(live, snap, tail, w) in &self.snap_keys {
            let start = pos.saturating_sub(tail);
            for (i, t) in (start..pos).enumerate() {
                copy(live + ((t % IK_RING) * w * 4) as u64, snap + (i * w * 4) as u64, w as u64 * 4);
            }
        }
        c.host_barrier().end()?;
        c.submit_wait()
    }

    /// Writes pos, the checkpoint flag and the tokens' embeddings to `io` (their PLE rows follow in `upload_ple`,
    /// while the GPU already runs layer 0); returns whether slot 0 was all there already (`pre`).
    fn upload(&mut self, toks: &[u32]) -> bool {
        let pos0 = self.pos;
        let hot = self.hot(pos0 + toks.len());
        self.io.write(0, &[pos0 as u32, self.from, hot]);
        let pre = self.pre == Some((pos0, toks[0]));
        for (t, &tok) in toks.iter().enumerate().skip(pre as usize) {
            self.embed_slot(t, tok);
        }
        self.pre = None;
        pre
    }

    /// The PLE rows of the tokens `upload` wrote (slot 0's too unless `skip0`); then appends them to self.tokens.
    fn upload_ple(&mut self, toks: &[u32], skip0: bool) {
        for (t, &tok) in toks.iter().enumerate().skip(skip0 as usize) {
            self.ple_slot(t, tok, &toks[..t]);
        }
        self.tokens.extend_from_slice(toks);
    }

    /// Writes slot t's inputs: token `tok` at position pos + t, after self.tokens and `before`.
    fn upload_slot(&self, t: usize, tok: u32, before: &[u32]) {
        self.embed_slot(t, tok);
        self.ple_slot(t, tok, before);
    }

    fn embed_slot(&self, t: usize, tok: u32) {
        let mut x = vec![0f32; D];
        embed(&self.imgs, &self.w.tok_embd, self.pos + t, tok, &mut x);
        self.io.write(256 + 4 * D * t, &x);
        self.put_rpos(self.pos + t, 1);
    }

    /// Places image embeddings `emb` [nx * ny][D] (row-major merged patches, from `Engine::encode_image`) at slots
    /// start ..: the tokens run there must be the image's placeholders (their id also feeds PLE). M-RoPE gives them
    /// (time, height, width) = (p, p + y, p + x), p the image's rope position, and moves the following text on by
    /// max(nx, ny) instead of nx ny. `key` identifies the image's content.
    pub fn add_image(&mut self, key: u64, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        ensure!(emb.len() == nx * ny * D && start >= self.pos && self.imgs.last().is_none_or(|i| i.start + i.nx * i.ny <= start), "bad image placement");
        self.imgs.push(Image { key, start, nx, ny, emb });
        Ok(())
    }

    /// The RoPE position (time, height, width) of slot s.
    fn rope_pos(images: &[Image], s: usize) -> [u32; 3] {
        let mut shift = 0; // slots - positions of the images before s
        for i in images {
            let n = i.nx * i.ny;
            if s < i.start {
                break;
            }
            let p = (i.start - shift) as u32;
            if s < i.start + n {
                let k = s - i.start;
                return [p, p + (k / i.nx) as u32, p + (k % i.nx) as u32];
            }
            shift += n - i.nx.max(i.ny);
        }
        [(s - shift) as u32; 3]
    }

    /// Writes the RoPE positions of slots s .. s + n.
    fn put_rpos(&self, s: usize, n: usize) {
        let n = n.min((self.max_ctx + 1).saturating_sub(s));
        let positions: Vec<_> = (s..s + n).flat_map(|pos| {
            let [t, h, w] = Self::rope_pos(&self.imgs, pos);
            [t, h, w, 0]
        }).collect();
        self.rpos.write(16 * s, &positions);
    }

    /// Slot t's PLE table rows (in parallel: each is a random read of the mmapped table, almost always a page
    /// fault to disk).
    fn ple_slot(&self, t: usize, tok: u32, before: &[u32]) {
        let (Some(p), Some(table)) = (&self.w.cfg.ple, &self.w.ple_table) else { return };
        let history = &self.tokens;
        let n = history.len() + before.len();
        let at = |q: usize| if q < history.len() { history[q] } else { before[q - history.len()] };
        let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| n.checked_sub(s).map(at)).collect();
        let mut rows = vec![0f32; p.n_heads() * p.dim];
        ple_fill(p, table, self.ple_cache.as_ref(), tok, &prev, &mut rows);
        self.io.write(256 + 4 * D * NT + 4 * t * rows.len(), &rows);
    }

    /// Clears the cold layers' doorbells (once the submission that rang them is done).
    fn reset_cold(&self) -> Result<()> {
        self.cold.as_ref().map_or(Ok(()), |c| c.reset())
    }

    /// Shows the last decode's experts to the cache (which may move experts between VRAM and host memory).
    fn observe(&mut self) -> Result<()> {
        let routes = std::mem::take(&mut self.routes_seen);
        self.cache.observe_batch(&routes, 8 * self.n_layers)
    }

    /// Runs one token at the current position; returns the logits (empty with QWEN4_LAYERS).
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.verify(&[token])
    }

    fn read_logits(&self, row: usize) -> Vec<f32> {
        if self.n_layers == self.w.cfg.n_layer {
            self.logits.read(4 * self.vocab * row, self.vocab)
        } else {
            Vec::new()
        }
    }

    /// Runs 1 ..= NT tokens at the current position in one pass (each computed exactly as `step` would); returns
    /// their logits [n][vocab] (empty with QWEN4_LAYERS). `rewind` then drops the last ones if a draft was wrong.
    pub fn verify(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        Ok(self.verify_view(toks)?.to_vec())
    }

    /// As in verify(), but borrow the completed GPU readback until the next mutable engine
    /// operation. Sampling can discard rows of rejected proposals without copying the vocabulary.
    pub fn verify_view(&mut self, toks: &[u32]) -> Result<&[f32]> {
        let nt = self.run(toks)?;
        if self.n_layers != self.w.cfg.n_layer {
            return Ok(&[]);
        }
        let count = self.vocab * nt;
        assert!(count <= self.logits.size as usize / size_of::<f32>());
        let ptr = self.logits.ptr().cast::<f32>();
        assert!(ptr.is_aligned());
        // SAFETY: run() waits for the device to finish writing all nt rows to the host-coherent
        // f32 readback buffer. The exclusive engine borrow keeps the mapping alive and prevents
        // any further submission that could overwrite it while this view is in use.
        Ok(unsafe { std::slice::from_raw_parts(ptr, count) })
    }

    /// `verify`, returning each token's argmax (computed on the GPU: ties go to the last index) instead of the
    /// logits.
    pub fn verify_top(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        let nt = self.run(toks)?;
        Ok(self.amax.read(0, nt))
    }

    fn run(&mut self, toks: &[u32]) -> Result<usize> {
        let nt = toks.len();
        ensure!((1..=NT).contains(&nt), "1 to {NT} tokens per step");
        ensure!(self.pos + nt <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.observe()?;
        self.cache.set_kv(self.kv_bytes(self.pos + nt + 1))?; // + 1: the MTP row a draft may add
        let pre = self.upload(toks);
        // the GPU starts on layer 0 while the PLE rows (wanted from layer 1 on) are fetched
        self.cmds[nt - 1].submit()?;
        let since = std::time::Instant::now();
        self.upload_ple(toks, pre);
        self.ple_ev.set()?;
        let served = match &mut self.cold {
            Some(c) => serve_decode(c, &self.g, &self.p, &self.ctx, &self.routes, self.n_layers, nt, &self.cmds[nt - 1], since),
            None => Ok(None),
        };
        self.cmds[nt - 1].wait()?;
        if let Ok(Some(rest)) = &served {
            rest.wait()?;
        }
        self.ple_ev.reset()?;
        self.reset_cold()?;
        served?;
        self.from = 0;
        self.last_nt = nt;
        self.pos += nt;
        self.routes_seen = self.routes.read(0, 8 * self.n_layers * nt);
        Ok(nt)
    }

    /// Drops the last n (< the step's token count) tokens of the last `verify`: the next step continues from
    /// the delta-net checkpoint after its token count - n tokens; KV, PLE and conv ring rows of the dropped
    /// positions are rewritten before they are read again.
    pub fn rewind(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        assert!(n < self.last_nt && self.from == 0, "rewind only within the last verify");
        self.pos -= n;
        self.tokens.truncate(self.pos);
        self.from = (self.last_nt - n) as u32;
    }

    /// The first position to read from the 4-bit KV ring once positions up to `end` are written.
    fn hot(&mut self, end: usize) -> u32 {
        self.kv_hot = self.kv_hot.max(end.saturating_sub(IK_RING).next_multiple_of(4));
        self.kv_hot as u32
    }

    /// KV bytes positions 0 .. n take (whole pages).
    fn kv_bytes(&self, n: usize) -> u64 {
        n.min(self.max_ctx).div_ceil(KV_PAGE) as u64 * self.kv_page
    }

    /// Positions left in the context.
    pub fn room(&self) -> usize {
        self.max_ctx - self.pos
    }

    /// Whether the model has an MTP block (`draft`).
    pub fn has_mtp(&self) -> bool {
        !self.mcmds.is_empty()
    }

    /// Runs the MTP block for the last toks.len() (<= NT) positions up to and including `pos` (the next token to
    /// run, not yet in the trunk), toks being their tokens; the trunk's streams of the positions before them must
    /// be the last ones it produced (true after `prefill`, after `step`, and after `verify` of [t, d] with
    /// toks = [d, next] or, rewound, [next]). Every position needs one MTP row, in order. Returns the draft: the
    /// block's guess of the token after `pos`.
    pub fn draft(&mut self, toks: &[u32]) -> Result<u32> {
        if let Some(d) = &mut self.dvocab {
            d.sync(&self.tokens, toks, &self.w.output);
        }
        self.update_draft(toks, true)?;
        let i = self.amax.read::<u32>(4 * NT, 1)[0];
        Ok(self.dvocab.as_ref().map_or(i, |d| d.token[i as usize]))
    }

    /// Update MTP history when the proposed continuation comes from prompt lookup.
    pub fn draft_history(&mut self, toks: &[u32]) -> Result<()> {
        self.update_draft(toks, false)
    }

    fn update_draft(&mut self, toks: &[u32], output: bool) -> Result<()> {
        let nt = toks.len();
        ensure!(self.has_mtp() && (1..=NT).contains(&nt), "no MTP block, or not 1 to {NT} rows");
        let hot = self.hot(self.pos + 1);
        self.io.write(128, &[(self.pos + 1 - nt) as u32, 0, hot]);
        self.put_rpos(self.pos + 1 - nt, nt);
        let mut x = vec![0f32; D * nt];
        for (x, &t) in x.chunks_exact_mut(D).zip(toks) {
            row(&self.w.tok_embd, t as usize, x);
        }
        self.io.write(256 + 8 * D * NT, &x);
        let cmd = if output { &self.mcmds[nt - 1] } else { &self.mrows[nt - 1] };
        cmd.submit()?;
        // while the GPU drafts (the MTP block reads its own experts and inputs): the next verify's first token
        // (the last one here, at pos)
        let next = *toks.last().unwrap();
        if self.pos < self.max_ctx {
            self.upload_slot(0, next, &[]);
            self.pre = Some((self.pos, next));
        }
        // The draft uses permanently resident MTP experts. Trunk cache updates can run alongside it.
        let observed = self.observe();
        let cmd = if output { &self.mcmds[nt - 1] } else { &self.mrows[nt - 1] };
        cmd.wait()?;
        observed
    }

    /// Scores behind the last draft, with original vocabulary IDs when the draft head was packed.
    /// When the IDs are absent, the scores are already in target vocabulary order.
    pub fn draft_scores(&self) -> (Vec<f32>, Option<&[u32]>) {
        match &self.dvocab {
            Some(d) => (self.dlogits.read(0, d.token.len()), Some(&d.token)),
            None => (self.dlogits.read(0, self.vocab), None),
        }
    }

    /// The logits behind the last draft, scattered to full vocabulary order.
    pub fn draft_logits(&self) -> Vec<f32> {
        let (scores, tokens) = self.draft_scores();
        let Some(tokens) = tokens else { return scores };
        let mut out = vec![f32::NEG_INFINITY; self.vocab];
        for (&t, v) in tokens.iter().zip(scores) {
            out[t as usize] = v;
        }
        out
    }

    /// Makes a pending checkpoint (`rewind`) the delta-net state, for passes that do not read the flag (prefill).
    fn settle(&mut self) -> Result<()> {
        if self.from == 0 {
            return Ok(());
        }
        let c = Cmd::new(&self.ctx)?;
        c.begin(false)?;
        let r = Rec { cmds: std::slice::from_ref(&c), cur: Default::default(), p: &self.p, prof: None, labels: Default::default(), tn: 1 };
        for l in &self.g.layers {
            if let MixA::Delta { state, ck, .. } = &l.mix {
                copy(&r, ck + ((self.from as usize - 1) * 32 * 128 * 128 * 4) as u64, *state, 32 * 128 * 128, false);
            }
        }
        c.host_barrier().end()?;
        c.submit_wait()?;
        self.from = 0;
        Ok(())
    }

    /// Runs a prompt in chunks of up to CHUNK tokens; returns the logits after its last token (empty with
    /// QWEN4_LAYERS). The chunk scratch is borrowed from the expert cache (or allocated if the cache is too small)
    /// and the cache refilled after.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(tokens, &mut |_| {})
    }

    /// `prefill`, calling `progress` with the tokens done after each chunk.
    pub fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= self.max_ctx - self.tokens.len(), "context full ({} tokens)", self.max_ctx);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            return self.step(tokens[0]);
        }
        self.settle()?;
        self.observe()?;
        self.pre = None;
        let top = self.g.cfg.idx_top_k / self.g.cfg.kpool;
        let tn = tokens.len().min(self.chunk);
        let bytes = PScratch::new(0, tn, self.max_ctx, top).1;
        let used = self.kv_bytes(self.pos + tokens.len() + 1);
        let mut own = None;
        let mut borrowed = false;
        let base = if let Some(base) = self.cache.borrow(bytes, used)? {
            borrowed = true;
            base
        } else {
            self.cache.set_kv(used)?;
            own.insert(Buffer::new(&self.ctx, bytes, Mem::Device)?).addr
        };
        let (ps, _, group) = PScratch::new(base, tn, self.max_ctx, top);
        let mut logits = Vec::new();
        let mut done = 0;
        // A one-token tail uses the decode path, not f16 prefill GEMMs.
        // Keep the same final step when coalescing two default 4096-token tiles.
        let tail = self.keep_step_tail && self.chunk == SINGLE_CHUNK && tokens.len() % CHUNK == 1;
        let bulk = tokens.len() - usize::from(tail);
        let mut chunks: Vec<&[u32]> = tokens[..bulk].chunks(self.chunk).collect();
        if tail {
            chunks.push(&tokens[bulk..]);
        }
        // Fill the next chunk once during GPU execution. Reusing the decoded rows also
        // avoids a second SSD read if two PLE rows collide in the cache. Do not retain
        // inputs across calls: image placements may change in between.
        let mut prepared = Vec::new();
        for (ci, &chunk) in chunks.iter().enumerate() {
            done += chunk.len();
            if chunk.len() == 1 {
                logits = self.step(chunk[0])?;
                progress(done);
                continue;
            }
            let pos0 = self.tokens.len();
            let trace = std::env::var_os("BANANA_COLD_TRACE").is_some();
            let t_chunk = std::time::Instant::now();
            self.upload_chunk(chunk, &prepared);
            let t_upload = t_chunk.elapsed();
            let (labels, parts, gates) = self.g.record_chunk(&self.pcmd, &self.p, self.prof.as_ref(), &ps, chunk.len(), pos0, self.pio.addr, group)?;
            self.labels[NT] = labels;
            // the command buffers up to the first cold layer's routed experts go now; each later one once the host
            // has staged its cold layer's experts (on their own thread, a layer ahead of the GPU, while this one
            // prepares the next chunk)
            let first = gates.first().copied().unwrap_or(parts);
            for c in &self.pcmd[..first] {
                c.submit()?;
            }
            let submitted = std::sync::atomic::AtomicUsize::new(first);
            let mut cold = self.cold.take();
            let pcmd = &self.pcmd;
            let served = std::thread::scope(|sc| {
                let (gates, submitted) = (&gates, &submitted);
                let staging = cold.as_mut().map(|c| {
                    sc.spawn(move || {
                        c.prefill(|k| {
                            let end = gates.get(k + 1).copied().unwrap_or(parts);
                            for (i, cb) in pcmd.iter().enumerate().take(end).skip(gates[k]) {
                                cb.submit()?;
                                submitted.store(i + 1, std::sync::atomic::Ordering::Relaxed);
                            }
                            Ok(())
                        })
                    })
                });
                let t_fill = std::time::Instant::now();
                let next = chunks.get(ci + 1).copied().unwrap_or(&[]);
                let len = next.len() * 2 * D;
                if ci + 1 < chunks.len() && next.len() > 1 && prepared.try_reserve(len.saturating_sub(prepared.len())).is_ok() {
                    prepared.resize(len, 0.0);
                    self.fill_chunk(next, &mut prepared);
                } else if !next.is_empty() {
                    prepared.clear();
                    self.ple_prefetch(&self.tokens, next);
                }
                let fill = t_fill.elapsed();
                (staging.map_or(Ok(()), |h| h.join().expect("cold expert staging panicked")), fill)
            });
            let (served, t_fill) = served;
            self.cold = cold;
            // (after a staging error the later command buffers were never submitted; none of them waits on the host)
            for c in &self.pcmd[..submitted.into_inner()] {
                c.wait()?;
            }
            self.reset_cold()?;
            served?;
            ensure!(gates.is_empty() || self.cold.is_some(), "cold layers without a cold tier");
            if trace {
                eprintln!(
                    "  chunk     at {pos0}: {:.0} ms (upload {:.0} ms, next chunk's inputs {:.0} ms)",
                    t_chunk.elapsed().as_secs_f64() * 1e3,
                    t_upload.as_secs_f64() * 1e3,
                    t_fill.as_secs_f64() * 1e3
                );
            }
            self.pos += chunk.len();
            logits = self.read_logits(0);
            progress(done);
        }
        if borrowed {
            self.cache.give_back(self.kv_bytes(self.pos + NT + 1))?;
        }
        drop(own);
        Ok(logits)
    }

    /// Faults in the PLE table rows of `next` (the tokens after those uploaded) while the GPU runs a chunk: on a
    /// cold page cache they are random SSD reads, which would otherwise stall the next upload.
    fn ple_prefetch(&self, old: &[u32], next: &[u32]) {
        use rayon::prelude::*;
        let (Some(p), Some(table)) = (&self.w.cfg.ple, &self.w.ple_table) else { return };
        let rb = table.ty.row_bytes(table.cols());
        let at = |q: usize| if q < old.len() { old[q] } else { next[q - old.len()] };
        let row_cache = self.ple_cache.as_ref();
        (0..next.len()).into_par_iter().for_each(|i| {
            let pos = old.len() + i;
            let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| pos.checked_sub(s).map(at)).collect();
            for r in p.rows(next[i], &prev) {
                if let Some(cache) = row_cache {
                    cache.prefetch(table, r);
                } else {
                    // SAFETY: a byte inside the mapped table; the volatile read makes sure the page is touched.
                    std::hint::black_box(unsafe { std::ptr::read_volatile(&table.data[r as usize * rb]) });
                }
            }
        });
    }

    /// Write the chunk's start and embeddings followed by its PLE rows. The
    /// preceding GPU command has finished using the upload buffer by this point.
    fn upload_chunk(&mut self, tokens: &[u32], prepared: &[f32]) {
        let pos0 = self.tokens.len();
        let n = tokens.len();
        let hot = self.hot(pos0 + n);
        self.pio.write(0, &[pos0 as u32, 0, hot]);
        if prepared.is_empty() {
            // SAFETY: pio has 2 * D floats per token beyond the header and no
            // submitted command is reading this region until upload completes.
            let buf = unsafe { std::slice::from_raw_parts_mut(self.pio.ptr().add(256) as *mut f32, 2 * n * D) };
            self.fill_chunk(tokens, buf);
        } else {
            debug_assert_eq!(prepared.len(), 2 * n * D);
            self.pio.write(256, prepared);
        }
        self.tokens.extend_from_slice(tokens);
        self.put_rpos(pos0, n);
    }

    /// Prepare inputs against the history immediately before this chunk, without
    /// advancing the context or modifying anything the GPU may still be using.
    fn fill_chunk(&self, tokens: &[u32], buf: &mut [f32]) {
        use rayon::prelude::*;
        let w = &self.w;
        let old = &self.tokens;
        let pos0 = old.len();
        let (emb, rows) = buf.split_at_mut(tokens.len() * D);
        let imgs = &self.imgs;
        emb.par_chunks_mut(D).zip(tokens).enumerate().for_each(|(i, (x, &t))| embed(imgs, &w.tok_embd, pos0 + i, t, x));
        if let (Some(p), Some(table)) = (&w.cfg.ple, &w.ple_table) {
            let at = |q: usize| if q < pos0 { old[q] } else { tokens[q - pos0] };
            let row_cache = self.ple_cache.as_ref();
            rows.par_chunks_mut(D).enumerate().for_each(|(i, e)| {
                let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| (pos0 + i).checked_sub(s).map(at)).collect();
                ple_fill(p, table, row_cache, tokens[i], &prev, &mut e[..p.n_heads() * p.dim]);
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
        let labels = &self.labels[if prefill { NT } else { self.last_nt - 1 }];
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

    /// The 8 experts each layer chose for the first token of the last decode step.
    pub fn routes(&self) -> Vec<u32> {
        self.routes.read(0, 8 * self.n_layers)
    }

    /// The experts of every token of the last decode step, [token][layer][8].
    pub fn step_routes(&self) -> Vec<u32> {
        self.routes.read(0, 8 * self.n_layers * self.last_nt)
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

/// The q4_mv pipeline for (type, mode, tokens, LDS floats, BAT).
fn mv_pipeline(ctx: &Arc<Context>, (ty, mode, nt, lds, bat): (u32, u32, u32, u32, u32)) -> Result<Pipeline> {
    let opts = PipelineOptions { spec: vec![ty, mode, nt, lds, bat, 0, 0, WAVE_SIZE], subgroup_size: Some(WAVE_SIZE) };
    Pipeline::new(ctx, "q4_mv", shaders::Q4_MV, &opts)
}

fn pipelines(ctx: &Arc<Context>, kvf: u32) -> Result<Pipes> {
    let opts = |ty: u32, mode: u32| PipelineOptions {
        spec: vec![ty, mode, 0, 0, 0, 0, 0, WAVE_SIZE],
        subgroup_size: Some(WAVE_SIZE),
    };
    let p = |name: &str, spv: &[u8]| Pipeline::new(ctx, name, spv, &opts(0, 0));
    let mut moe = HashMap::new();
    let tys = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    for ty in tys {
        for mode in 0..4 {
            moe.insert((ty, mode), Pipeline::new(ctx, "q4_moe", shaders::Q4_MOE, &opts(ty, mode))?);
        }
    }
    let gemm = tys.into_iter().map(|ty| Ok((ty, Pipeline::new(ctx, "q4_gemm", shaders::Q4_GEMM, &opts(ty, 0))?))).collect::<Result<_>>()?;
    let dense = tys.into_iter().map(|ty| {
        Ok((ty, Pipeline::new(ctx, "q4_gemm_dense", shaders::Q4_GEMM_DENSE, &opts(ty, 0))?))
    }).collect::<Result<_>>()?;
    let bat = (0..10).map(|m| Pipeline::new(ctx, "q4_bat", shaders::Q4_BAT, &opts(0, m))).collect::<Result<_>>()?;
    let grid = Buffer::new(ctx, model::ggml::IQ_GRIDS.len() as u64, Mem::Rebar)?;
    grid.write(0, &model::ggml::IQ_GRIDS[..]);
    Ok(Pipes {
        grid,
        ctx: ctx.clone(),
        mv: Default::default(),
        moe,
        gemm,
        hc_gemm_q8: (ctx.props.limits.max_compute_shared_memory_size >= 36 * 1024)
            .then(|| Pipeline::new(ctx, "q4_hc_gemm", shaders::Q4_GEMM, &opts(ty_id(GgmlType::Q8_0)?, 1))).transpose()?,
        dense,
        gemm8: Pipeline::new(ctx, "gemm8", shaders::GEMM8, &PipelineOptions { spec: vec![1], subgroup_size: Some(WAVE_SIZE) })?,
        to_i8: p("to_i8", shaders::TO_I8)?,
        combine: p("q4_combine", shaders::Q4_COMBINE)?,
        bat,
        delta_prep: p("q4_delta_prep", shaders::Q4_DELTA_PREP)?,
        delta_scan: p("q4_delta_scan", shaders::Q4_DELTA_SCAN)?,
        group: p("group", shaders::GROUP)?,
        copy: p("copy", shaders::COPY)?,
        topk: p("q4_topk", shaders::Q4_TOPK)?,
        delta: p("q4_delta", shaders::Q4_DELTA)?,
        attn_prep: p("q4_attn_prep", if kvf == KV_Q2R { shaders::Q2_ATTN_PREP } else { shaders::Q4_ATTN_PREP })?,
        cold_kv: p("q4_cold", shaders::Q4_COLD)?,
        decode_score: (1..=NT).map(|count| {
            let mut options = opts(8, 0);
            options.spec[2] = count as u32;
            options.spec[3] = SCORE_KEYS;
            Pipeline::new(ctx, "q4_score_decode", shaders::Q4_SCORE, &options)
        }).collect::<Result<_>>()?,
        iscore: Pipeline::new(ctx, "q4_iscore", shaders::Q4_ISCORE, &opts(kvf, 0))?,
        pattn: if kvf >= KV_Q4R { Pipeline::new(ctx, "q4_fattn", shaders::Q4_FATTN, &opts(kvf, 0))? } else { Pipeline::new(ctx, "q4_pattn", shaders::Q4_PATTN, &opts(kvf, 0))? },
        pselect: p("q4_pselect", shaders::Q4_PSELECT)?,
        pselect16: Pipeline::new(ctx, "q4_pselect", shaders::Q4_PSELECT, &opts(1, 0))?,
        vit: p("vit", shaders::VIT)?,
        vit_attn: Pipeline::new(ctx, "vit_attn", shaders::VIT_ATTN, &PipelineOptions { spec: vec![72, 80], subgroup_size: Some(WAVE_SIZE) })?,
        select: p("q4_select", shaders::Q4_SELECT)?,
        attn: Pipeline::new(ctx, "q4_attn", shaders::Q4_ATTN, &opts(ATTN_GROUP, 0))?,
        attn_merge: p("q4_attn_merge", shaders::Q4_ATTN_MERGE)?,
        ple: p("q4_ple", shaders::Q4_PLE)?,
    })
}

/// Everything the recordings need.
struct Graph {
    cfg: Config,
    /// set by the host once a decode step's PLE rows are in `io` (the step waits for it before layer 1)
    ple_ev: Arc<HostEvent>,
    /// the trunk's n_trunk layers, then the MTP block's
    layers: Vec<LayerA>,
    n_trunk: usize,
    mtp: Option<MtpA>,
    dlogits: u64,
    head: Option<(HcA, Lin)>,
    /// the draft's output head: the rows of `DraftVocab` (else the full head)
    dhead: Option<Lin>,
    s: Scratch,
    io: u64,
    /// RoPE positions [pos][4] u32 (time, height, width, 0): q4_attn_prep
    rpos: u64,
    ple_ring: u64,
    zero: u64,
    /// D zero floats, and a 1.0 (for unused combine inputs)
    zeros: u64,
    one: u64,
    /// `set_ablation`'s directions and their count
    ablate: Option<(u64, u64)>,
    routes: u64,
    logits: u64,
    amax: u64,
    debug: Option<u64>,
    /// QWEN4_DEBUG: the routes of prefill tokens at positions below PROUTES, [layer][PROUTES][8]
    proutes: Option<u64>,
    max_ctx: usize,
    /// KV page stride (KV_PAGE positions of every attention layer) in 4 KiB units
    pg: u32,
    /// KV format (KV_F16, KV_Q8, KV_Q4R, KV_Q2R)
    kvf: u32,
    /// with cold experts: the predicate every decode dispatch is conditional on (`cold.rs`)
    skip: Option<Arc<Buffer>>,
}

/// The PLE table rows of `tok` (predecessors `prev`, see `Ple::rows`) into `out` [heads][dim], in parallel (each
/// may be an SSD read).
fn ple_fill(p: &Ple, table: &Tensor, cache: Option<&PleCache>, tok: u32, prev: &[Option<u32>], out: &mut [f32]) {
    use rayon::prelude::*;
    out.par_chunks_mut(p.dim).zip(p.rows(tok, prev)).for_each(|(out, r)| match cache {
        Some(cache) => cache.row(table, r, out),
        None => row(table, r as usize, out),
    });
}

// q4_bat modes
const EMBED: usize = 0;
const HC_NORM: usize = 1;
const HC_LO: usize = 2;
const HC_MIXB: usize = 3;
const GNORM: usize = 4;
const COMBINE_B: usize = 5;
const TO_F16: usize = 6;
const MTP_IN: usize = 7;
const ABLATE: usize = 8;
/// HC_MIXB with f16 gates
const HC_MIX16: usize = 9;

/// Y[tn][ldy] (from column `col`) = A W^T for A f16 [tn][k], a dispatch per part of `lin`.
#[allow(clippy::too_many_arguments)]
fn gemm(r: &Rec<'_, Pipes>, ps: &PScratch, label: &str, lin: &Lin, a: u64, y: u64, ldy: usize, col: usize) {
    if lin.k % 256 == 0 && lin.parts.iter().any(|p| ty_of(p.0) == GgmlType::Q8_0) {
        to_i8(r, ps, a, lin.k);
    }
    gemm_rows(r, Some(ps), label, lin, a, y, ldy, col, r.tn);
}


/// The int8 GEMM input of f16 rows `a` [tn][k], at `ps.a8`.
fn to_i8(r: &Rec<'_, Pipes>, ps: &PScratch, a: u64, k: usize) {
    let push = Push::new().u64(a).u64(ps.a8).u64(ps.as8).u32(k as u32).u32(r.tn.next_multiple_of(256) as u32);
    r.go("to_i8", &r.p.to_i8, [(k / 256) as u32, r.tn as u32, 1], push, true);
}

/// Y [rows][ldy] = columns `k0 .. k0 + k` of the input at `ps.a8` (`ka` columns), times Q8_0 weights at w (their row 0, column k0).
#[allow(clippy::too_many_arguments)]
fn gemm8(r: &Rec<'_, Pipes>, ps: &PScratch, label: &str, w: u64, n: usize, (k0, k, ka): (usize, usize, usize), y: u64, ldy: usize, flags: u32, barrier: bool) {
    let m = r.tn.next_multiple_of(256);
    let push = Push::new().u64(ps.a8 + k0 as u64).u64(ps.as8 + (4 * (k0 / 256) * m) as u64).u64(w).u64(0).u64(y);
    let push = push.u32(n as u32).u32(k as u32).u32(ldy as u32).u32(m as u32).u32(flags).u32(ka as u32);
    r.go(label, &r.p.gemm8, [n.div_ceil(128) as u32, (m / 256) as u32, 1], push, barrier);
}

/// `gemm` for m rows of A. Q8_0 parts take the int8 input in `i8`, if there is one.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(r: &Rec<'_, Pipes>, i8: Option<&PScratch>, label: &str, lin: &Lin, a: u64, y: u64, ldy: usize, col: usize, m: usize) {
    for &(ty, w, n, r0) in &lin.parts {
        if let Some(ps) = i8.filter(|_| ty_of(ty) == GgmlType::Q8_0 && lin.k % 256 == 0) {
            gemm8(r, ps, label, w, n, (0, lin.k, lin.k), y + 4 * (col + r0) as u64, ldy, 0, true);
            continue;
        }
        let push = Push::new().u64(a).u64(w).u64(y + 4 * (col + r0) as u64).u64(0).u64(0).u64(0);
        let push = push.u32(m as u32).u32(n as u32).u32(lin.k as u32).u32(0).u32(ldy as u32).u32(0).u32(0).u64(r.p.grid.addr);
        // Full rows and aligned 16-column fragments can load and store directly. The
        // general kernel retains all tail, split-K and expert-list handling.
        let kernel = if m % 256 == 0 && n % 16 == 0 && ldy % 4 == 0 && (col + r0) % 4 == 0 {
            &r.p.dense[&ty]
        } else {
            &r.p.gemm[&ty]
        };
        r.go(label, kernel, [n.div_ceil(64) as u32, m.div_ceil(256) as u32, 1], push, true);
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
/// plain, then the last workgroup runs the router top-k (q4_mv mode 4)
const ROUTER: u32 = 4;
/// plain, then each token's argmax (q4_mv mode 5)
const OUTPUT: u32 = 5;
/// Enables q4_mv's shared activation layout for multiple decode rows where k allows it.
const BATCHED: u32 = 16;
/// Row groups per workgroup in moe_down and moe_gate_up (more measured slower: fewer workgroups in flight).
const DROWS: u32 = 1;
const GROWS: u32 = 1;
/// Threads per q4_moe workgroup (its local_size_x).
const MOE_WG: usize = 256;

/// Serves a submitted decode step's cold layers (`cold.rs`; `first` was recorded for `rows` tokens and submitted
/// at `since`). Should the tier abort the pass at a cold layer, waits for it, has the layer staged
/// and submits the rest of the step from there (again and again, should a later layer abort too); returns the
/// last such submission, for the caller to wait for.
#[allow(clippy::too_many_arguments)]
fn serve_decode(
    cold: &mut cold::ColdTier,
    g: &Graph,
    p: &Pipes,
    ctx: &Arc<Context>,
    routes: &Buffer,
    n_runs: usize,
    rows: usize,
    first: &Cmd,
    since: std::time::Instant,
) -> Result<Option<Cmd>> {
    let (mut from, mut since, mut last): (usize, _, Option<Cmd>) = (0, since, None);
    loop {
        let served = cold.decode(routes, n_runs, rows, from, since);
        let i = match served {
            Ok(cold::Served::Done) => return Ok(last),
            Ok(cold::Served::Abort(i)) => i,
            Err(e) => {
                if let Some(c) = &last {
                    c.wait()?;
                }
                return Err(e);
            }
        };
        last.as_ref().unwrap_or(first).wait()?;
        cold.stage_layer(i, routes, n_runs, rows)?;
        let rest = Cmd::new(ctx)?;
        g.record_from(&rest, p, None, rows, Some(cold.run(i)))?;
        rest.submit()?;
        (from, since, last) = (i + 1, std::time::Instant::now(), Some(rest));
    }
}

impl Graph {
    /// `set_ablation`: removes the directions from the 4 streams of `rows` tokens at `res`.
    fn ablate(&self, r: &Rec<'_, Pipes>, res: u64, rows: usize) {
        if let Some((q, k)) = self.ablate {
            let push = Push::new().u64(res).u64(0).u64(q).u64(k).u64(0).f32(0.0);
            r.go("ablate", &r.p.bat[ABLATE], [(HC * rows) as u32, 1, 1], push, true);
        }
    }

    /// Records the decode of nt tokens (position, checkpoint flag and inputs from `io`).
    fn record(&self, cmd: &Cmd, p: &Pipes, prof: Option<&Timestamps>, nt: usize) -> Result<Vec<String>> {
        self.record_from(cmd, p, prof, nt, None)
    }

    /// `record`, or with `from` = Some(li) only the rest of a step aborted at trunk layer li's cold doorbell
    /// (`cold.rs`): from that layer's routed experts on (for one use: `begin(false)`).
    fn record_from(&self, cmd: &Cmd, p: &Pipes, prof: Option<&Timestamps>, nt: usize, from: Option<usize>) -> Result<Vec<String>> {
        let cmds = std::slice::from_ref(cmd);
        let r = Rec { cmds, cur: Default::default(), p, prof, labels: Default::default(), tn: nt };
        cmd.begin(from.is_none())?;
        if let Some(ts) = prof {
            cmd.reset_timestamps(ts).timestamp(ts, 0);
        }
        if let Some(skip) = &self.skip {
            cmd.skip_if_zero(skip, 0);
        }
        let (s, io) = (&self.s, self.io);
        if from.is_none() {
            // the 4 streams start as the embedding
            r.go("embed", &p.bat[EMBED], [nt as u32, 1, 1], Push::new().u64(io + 256).u64(s.res).u64(0).u64(0).u64(0).f32(0.0), true);
            self.ablate(&r, s.res, nt);
        }
        let start = from.unwrap_or(0);
        for (li, l) in self.layers[..self.n_trunk].iter().enumerate().skip(start) {
            let tail = from == Some(li);
            self.decode_layer(&r, nt, l, io, self.routes + 32 * li as u64, self.debug.map(|d| d + (li * HC * D * 4) as u64), false, tail);
        }
        if self.mtp.is_some() {
            copy(&r, s.res, s.h, nt * HC * D, false);
        }
        if let Some((h, out)) = &self.head {
            self.hc_mix(&r, nt, h);
            // alongside the output head: no read needs these blocks before they leave the 4-bit ring
            self.layers[..self.n_trunk].iter().for_each(|l| self.cold_kv(&r, l, io, nt));
            self.mv(&r, nt, "output", OUTPUT | BATCHED, out, s.x, self.logits, [self.amax, s.apart, self.zeros, s.ctr + 4], [0, 0]);
        }
        if self.skip.is_some() {
            cmd.end_skip();
        }
        cmd.host_barrier().end()?;
        Ok(r.labels.into_inner())
    }

    /// Records the MTP block for nt rows (first position at io[128], embeddings at io + 256 + 8 NT D, streams h
    /// in s.h): its last row's logits go to `dlogits`.
    fn record_mtp(&self, cmd: &Cmd, p: &Pipes, nt: usize, output: bool) -> Result<()> {
        let m = self.mtp.as_ref().expect("no MTP block");
        let r = Rec { cmds: std::slice::from_ref(cmd), cur: Default::default(), p, prof: None, labels: Default::default(), tn: nt };
        let (s, io) = (&self.s, self.io);
        cmd.begin(true)?;
        let push = Push::new().u64(io + (256 + 8 * D * NT) as u64).u64(s.proj).u64(s.h).u64(m.norms).u64(s.h + (HC * D * 4) as u64);
        r.go("mtp_in", &p.bat[MTP_IN], [4 * nt as u32, 1, 1], push.f32(self.cfg.eps), true);
        gemm_rows(&r, None, "eh_proj", &m.eh, s.proj, s.res, D, 0, 4 * nt);
        self.ablate(&r, s.res, nt);
        self.decode_layer(&r, nt, &self.layers[self.n_trunk], io + 128, 0, None, !output, false);
        self.cold_kv(&r, &self.layers[self.n_trunk], io + 128, nt);
        if output {
            self.hc_mix(&r, nt, &m.head);
            let out = self.dhead.as_ref().unwrap_or(&self.head.as_ref().expect("output head").1);
            let a = [self.amax + 4 * NT as u64, s.apart, self.zeros, s.ctr + 8];
            self.mv(&r, 1, "mtp_output", OUTPUT, out, s.x + ((nt - 1) * D * 4) as u64, self.dlogits, a, [0, 0]);
        }
        cmd.host_barrier().end()?;
        Ok(())
    }

    /// q2r: writes the 2-bit blocks that the n tokens at `params`' position complete in layer `l`. No barrier after.
    fn cold_kv(&self, r: &Rec<'_, Pipes>, l: &LayerA, params: u64, n: usize) {
        if let (KV_Q2R, MixA::Attn { kc, vc, .. }) = (self.kvf, &l.mix) {
            let push = Push::new().u64(*kc).u64(*vc).u64(params).u32(self.pg).u32(n as u32);
            r.go("cold_kv", &r.p.cold_kv, [4, (n as u32 + 2) / 4 + 1, 1], push, false);
        }
    }

    /// Decode: one layer over the nt tokens' residual streams s.res (positions from `params`; `routes`: where
    /// topk leaves the experts for the cache, 0 for nowhere; `dbg`: where the last token's streams go).
    /// `tail`: only what follows the cold doorbell (the routed experts on), resuming an aborted step.
    #[allow(clippy::too_many_arguments)]
    fn decode_layer(&self, r: &Rec<'_, Pipes>, nt: usize, l: &LayerA, params: u64, routes: u64, dbg: Option<u64>, state_only: bool, tail: bool) {
        let (p, s, io, eps, n32) = (r.p, &self.s, self.io, self.cfg.eps, nt as u32);
        let top = (self.cfg.idx_top_k / self.cfg.kpool) as u32; // pooled blocks a token attends to
        let ff = self.cfg.n_ff_exp;
        let stride = (self.max_ctx / 4) as u32;
        let sh_act = s.act + (NT * 8 * ff * 4) as u64; // the shared expert's activations [nt][ff], after the routed
        let bat = if nt > 1 { BATCHED } else { 0 };
        if !tail {
            if let Some(pl) = &l.ple {
                r.cmd().wait_host(&self.ple_ev);
                self.mv(r, nt, "ple_kv", PLAIN, &pl.kv, io + (256 + 4 * D * NT) as u64, s.proj, [0; 4], [0, 0]);
                let push = Push::new().u64(s.proj).u64(s.res).u64(pl.gk).u64(pl.gq).u64(pl.gc).u64(pl.conv).u64(self.ple_ring).u64(params);
                let push = push.u64(0).u64(0).f32(eps).u32(0);
                for offset in (0..nt).step_by(3) {
                    r.go("ple", &p.ple, [HC as u32, (nt - offset).min(3) as u32, 1], push.clone().u32(offset as u32), true);
                }
                self.ablate(r, s.res, nt);
            }
            self.hc_mix(r, nt, &l.ahc);
            let inject = s.lo + 256 * 4;
            match &l.mix {
                MixA::Delta { proj, conv, dt, a, norm, out, ring, state, ck } => {
                    self.mv(r, nt, "delta_proj", PLAIN | bat, proj, s.x, s.proj, [0; 4], [0, 0]);
                    let push = Push::new().u64(s.proj).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(*norm).u64(*state).u64(s.mixo).u64(params);
                    r.go("delta", &p.delta, [32, 1, 1], push.u64(*ck).f32(eps).u32(n32), true);
                    if state_only {
                        return;
                    }
                    self.mv(r, nt, "delta_out", COMBINE | bat, out, s.mixo, 0, [s.res, inject, self.zeros, self.one], [0, 0]);
                    self.ablate(r, s.res, nt);
                }
                MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                    self.mv(r, nt, "attn_proj", PLAIN | bat, proj, s.x, s.proj, [0; 4], [12352, 0]);
                    let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                    let push = Push::new().u64(s.proj).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(s.qr).u64(*kc).u64(*vc).u64(s.iqr);
                    let push = push.u64(*ikc).u64(*pooled).u64(params).u64(self.rpos).f32(eps).f32(ts);
                    if nt == 1 {
                        r.go("attn_prep", &p.attn_prep, [23, 1, 1], push.u32(0).u32(self.pg).u32(self.kvf), true);
                    } else {
                        // Pooling may need a raw key written by another workgroup.
                        r.go("attn_prep", &p.attn_prep, [23, n32, 1], push.clone().u32(1).u32(self.pg).u32(self.kvf), true);
                        r.go("attn_prep", &p.attn_prep, [1, n32, 1], push.u32(2).u32(self.pg).u32(self.kvf), true);
                    }
                    // A lookup proposal only needs the MTP block's K/V and pooled keys for future drafts.
                    if state_only {
                        return;
                    }
                    let push = Push::new().u64(s.iqr).u64(*pooled).u64(s.scores).u64(params).u32(top).u32(0).u32(stride).u32(self.pg).u32(self.kvf);
                    r.go("qsa_score", &p.decode_score[nt - 1], [stride.div_ceil(SCORE_KEYS), 1, 1], push, true);
                    let select = if self.max_ctx <= 1048576 { &p.pselect } else { &p.select };
                    let push = Push::new().u64(s.scores).u64(s.sel).u64(params).u32(top).u32(0).u32(stride);
                    r.go("qsa_select", select, [n32, 1, 1], push, true);
                    let push = Push::new().u64(s.qr).u64(*kc).u64(*vc).u64(s.sel).u64(s.part).u64(params).u32(top).u32(SPLITS as u32).u32(self.pg).u32(self.kvf);
                    r.go("attn", &p.attn, [16 / ATTN_GROUP, SPLITS as u32, n32], push, true);
                    let push = Push::new().u64(s.part).u64(s.proj).u64(s.mixo).u32(SPLITS as u32).u32(0).u32(self.kvf);
                    r.go("attn_merge", &p.attn_merge, [16, n32, 1], push, true);
                    self.mv(r, nt, "attn_out", COMBINE | bat, o, s.mixo, 0, [s.res, inject, self.zeros, self.one], [0, 0]);
                    self.ablate(r, s.res, nt);
                }
            }
        }
        // MoE: the router (+ the shared expert's gate row; its last workgroup picks the top 8) and the shared
        // expert's gate/up; gate/up for the 8 and the shared expert's down (to s.moe); their down, which adds the
        // MoE output to the streams
        let rows_wg = |k: usize| (MOE_WG / WAVE_SIZE as usize) as usize * (WAVE_SIZE as usize / (k / 64).min(WAVE_SIZE as usize));
        let gu = |ty: u32, mode: u32, ids: u64, table: u64, y: u64, up: u32, ne: u32, barrier: bool| {
            let push = Push::new().u64(s.x).u64(ids).u64(0).u64(table).u64(y).u32(up).u32(0).u32(D as u32).u32(ff as u32).u32(ne).u32(GROWS);
            let push = push.u64(0).u64(0).u32(0).u64(p.grid.addr);
            let rows = if mode == 2 { n32 / 2 } else { ne * n32 };
            r.go("moe_gate_up", &p.moe[&(ty, mode)], [ff.div_ceil(rows_wg(D) * GROWS as usize) as u32, rows, 1], push, barrier);
        };
        // cold experts (`cold.rs`): the routes go to the host, which stages the cold experts among them while the
        // GPU runs the shared expert; the routed experts wait for its answer. The barrier after the router writes
        // the routes back to memory before the event tells the host to read them (the event alone does not), and
        // the event wait makes the host's ring and table writes visible.
        let cold = l.cold.as_ref().filter(|_| routes != 0);
        if !tail {
            self.hc_mix(r, nt, &l.fhc);
            self.mv_b(r, nt, "router", ROUTER | bat, &l.router, s.x, s.rl, [s.ids, s.wts, routes, s.ctr], [0, (8 * self.n_trunk) as u32], cold.is_some());
            if let Some((gpu, _)) = cold {
                r.cmd().set_host(gpu);
            }
            gu(l.sh_ty, if nt % 2 == 0 { 2 } else { 0 }, self.zero, l.sh_table, sh_act, l.sh_up_off, 1, true);
            self.mv_b(r, nt, "shared_down", PLAIN, &l.sh_down, sh_act, s.moe, [0; 4], [D as u32, 0], false);
            if let Some((_, cpu)) = cold {
                r.cmd().wait_host(cpu);
            }
        } else {
            // the aborted pass ran the router; the shared expert (recorded after the doorbell the host saw) may
            // have been skipped, so it runs again (from s.x, which nothing after the router overwrote)
            r.cmd().barrier();
            gu(l.sh_ty, if nt % 2 == 0 { 2 } else { 0 }, self.zero, l.sh_table, sh_act, l.sh_up_off, 1, true);
            self.mv_b(r, nt, "shared_down", PLAIN, &l.sh_down, sh_act, s.moe, [0; 4], [D as u32, 0], true);
        }
        gu(l.gu_ty, if nt > 1 { 3 } else { 0 }, s.ids, l.table, s.act, l.up_off, 8, true);
        let push = Push::new().u64(s.act).u64(s.ids).u64(s.wts).u64(l.table).u64(s.res).u32(0).u32(l.down_off).u32(ff as u32).u32(D as u32).u32(8).u32(DROWS);
        let push = push.u64(s.lo + 256 * 4).u64(s.moe).u32((HC * (self.cfg.hc_rank + 4)) as u32).u64(p.grid.addr);
        r.go("moe_down", &p.moe[&(l.d_ty, 1)], [n32, (D / (MOE_WG / WAVE_SIZE as usize) / DROWS as usize) as u32, 1], push, true);
        self.ablate(r, s.res, nt);
        if let Some(dbg) = dbg {
            copy(r, s.res + ((nt - 1) * HC * D * 4) as u64, dbg, HC * D, true);
        }
    }

    /// Records a prefill chunk of `tn` tokens at positions pos0 .. (inputs in host memory at `pio`, see
    /// `Engine::pio`) over cmds[0 ..], LAYERS_PER_CMD layers per command buffer; returns the labels and the
    /// number of command buffers used. Leaves every recurrent state, ring and cache as decode expects it (the MTP
    /// block's too: its rows for the chunk, and the last token's streams in s.h), and the last token's logits in
    /// `logits`.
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
    ) -> Result<(Vec<String>, usize, Vec<usize>)> {
        let r = Rec { cmds, cur: Default::default(), p, prof, labels: Default::default(), tn };
        let gates = std::cell::RefCell::new(Vec::new());
        r.cmd().begin(false)?;
        if let Some(ts) = prof {
            r.cmd().reset_timestamps(ts).timestamp(ts, 0);
        }
        let (eps, t32) = (self.cfg.eps, tn as u32);
        let bat = |label: &str, mode: usize, groups: [u32; 3], a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &p.bat[mode], groups, push, true);
        };
        bat("to_f16", TO_F16, [t32, 1, 1], [pio + 256 + (4 * D * tn) as u64, ps.e16, 0, 0, 0]);
        bat("embed", EMBED, [t32, 1, 1], [pio + 256, ps.res, 0, 0, 0]);
        self.ablate(&r, ps.res, tn);
        for (li, l) in self.layers[..self.n_trunk].iter().enumerate() {
            if li > 0 && li % LAYERS_PER_CMD == 0 {
                r.cmd().end()?;
                r.cur.set(r.cur.get() + 1);
                r.cmd().begin(false)?;
                r.cmd().barrier();
            }
            self.chunk_layer(&r, l, Some(li), ps, tn, pos0, pio, group, &gates)?;
        }
        // logits of the last token, through the decode kernels
        if let Some((h, out)) = &self.head {
            copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, self.s.res, HC * D, true);
            self.hc_mix(&r, 1, h);
            self.mv(&r, 1, "output", PLAIN, out, self.s.x, self.logits, [0; 4], [0, 0]);
        }
        // the MTP block's rows: token t with the trunk's streams of t - 1 (of the previous chunk's last token, in
        // s.h, for t = 0)
        if let Some(m) = &self.mtp {
            bat("mtp_in", MTP_IN, [4 * t32, 1, 1], [pio + 256, ps.big, self.s.h, m.norms, ps.res]);
            copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, self.s.h, HC * D, true);
            gemm_rows(&r, None, "gemm eh_proj", &m.eh, ps.big, ps.res, D, 0, 4 * tn);
            self.ablate(&r, ps.res, tn);
            self.chunk_layer(&r, &self.layers[self.n_trunk], None, ps, tn, pos0, pio, group, &gates)?;
        }
        r.cmd().host_barrier().end()?;
        Ok((r.labels.take(), r.cur.get() + 1, gates.into_inner()))
    }

    /// Prefill: a trunk layer over the chunk's residual streams, or the MTP layer
    /// (`li == None`) only through its state updates. No later layer consumes its output. A cold layer ends the
    /// command buffer before its routed experts and appends the next one's index to `gates`.
    #[allow(clippy::too_many_arguments)]
    fn chunk_layer(&self, r: &Rec<'_, Pipes>, l: &LayerA, li: Option<usize>, ps: &PScratch, tn: usize, pos0: usize, pio: u64, group: usize, gates: &std::cell::RefCell<Vec<usize>>) -> Result<()> {
        let (p, eps, t32) = (r.p, self.cfg.eps, tn as u32);
        let top = self.cfg.idx_top_k / self.cfg.kpool;
        let params = pio;
        let ple_ring = self.ple_ring;
        let bat = |label: &str, mode: usize, groups: [u32; 3], a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &p.bat[mode], groups, push, true);
        };
        let big = ps.big;
        let f = |n: usize| 4 * (n * tn.next_multiple_of(256)) as u64; // byte offset of n floats per token, as in PScratch
        if let Some(pl) = &l.ple {
            let (kv, nb) = (big, big + f(10240));
            gemm(r, ps, "gemm ple_kv", &pl.kv, ps.e16, kv, 10240, 0);
            let push = Push::new().u64(kv).u64(ps.res).u64(pl.gk).u64(pl.gq).u64(pl.gc).u64(pl.conv).u64(ple_ring).u64(params);
            let push = push.u64(nb).u64(ps.gates).f32(eps);
            r.go("ple", &p.ple, [HC as u32, t32, 1], push.clone().u32(1).u32(0), true);
            r.go("ple", &p.ple, [HC as u32, t32, 1], push.u32(2).u32(0), true);
            for t in tn.saturating_sub(PLE_RING)..tn {
                let slot = (pos0 + t) % PLE_RING;
                copy(r, nb + (t * HC * D * 4) as u64, ple_ring + (slot * HC * D * 4) as u64, HC * D, t + 1 == tn);
            }
            self.ablate(r, ps.res, tn);
        }
        self.hc_mix_chunk(r, &l.ahc, ps, tn, li.is_some_and(|li| li > 0) && l.ple.is_none());
        match &l.mix {
            MixA::Delta { proj, conv, dt, a, norm, out, ring, state, .. } => {
                let (dq, o) = (big + f(12352), ps.xn16);
                gemm(r, ps, "gemm delta_proj", proj, ps.x16, big, 12352, 0);
                let push = Push::new().u64(big).u64(*conv).u64(*ring).u64(*dt).u64(*a).u64(dq).u64(params).f32(eps);
                r.go("delta_prep", &p.delta_prep, [64, t32, 1], push, true);
                // the conv ring of decode: the chunk's last 4 rows of q, k, v
                for t in tn.saturating_sub(4)..tn {
                    copy(r, big + (t * 12352 * 4) as u64, *ring + (((pos0 + t) % 8) * 8192 * 4) as u64, 8192, false);
                }
                // Four groups per value head, 32 columns per group.
                r.go("delta_scan", &p.delta_scan, [32 * 4, 1, 1], Push::new().u64(dq).u64(*state).u64(o).u32(t32), true);
                if li.is_none() {
                    return Ok(()); // As in draft_history, the recurrent state is all we need.
                }
                bat("gnorm", GNORM, [16, t32, 1], [o, ps.m16, 0, *norm, big]);
                gemm(r, ps, "gemm delta_out", out, ps.m16, ps.y, D, 0);
            }
            MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                let (qr, part) = (big + f(12352), big + f(12352 + 4096));
                gemm(r, ps, "gemm attn_proj", proj, ps.x16, big, 12352, 0);
                let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                let push = Push::new().u64(big).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(qr).u64(*kc).u64(*vc).u64(ps.iqr);
                let push = push.u64(*ikc).u64(*pooled).u64(params).u64(self.rpos).f32(eps).f32(ts);
                r.go("attn_prep", &p.attn_prep, [23, t32, 1], push.clone().u32(1).u32(self.pg).u32(self.kvf), true);
                r.go("attn_prep", &p.attn_prep, [1, t32, 1], push.u32(2).u32(self.pg).u32(self.kvf), true);
                self.cold_kv(r, l, params, tn);
                if li.is_none() {
                    // The next draft consumes this layer's K, V, raw and pooled index
                    // keys, all of which are now complete. The logits and the streams
                    // in s.h were produced by the trunk before entering this layer.
                    return Ok(());
                }
                // QSA: only tokens that see more than `top` complete blocks select
                let first = (4 * top + 3).saturating_sub(pos0).min(tn);
                let stride = (self.max_ctx / 4).next_multiple_of(2);
                for t0 in (first..tn).step_by(group) {
                    let g = group.min(tn - t0) as u32;
                    let push = Push::new().u64(ps.iqr).u64(*pooled).u64(ps.scores).u64(params).u32(t0 as u32).u32(g).u32(stride as u32).u32(self.pg).u32(self.kvf);
                    r.go("qsa_score", &p.iscore, [stride.div_ceil(256) as u32, g.div_ceil(32), 1], push, true);
                    let push = Push::new().u64(ps.scores).u64(ps.sel).u64(params).u32(top as u32).u32(t0 as u32).u32(stride as u32);
                    r.go("qsa_select", &p.pselect16, [g, 1, 1], push, true);
                }
                let push = Push::new().u64(qr).u64(*kc).u64(*vc).u64(ps.sel).u64(part).u64(params).u32(top as u32).u32(1).u32(self.pg).u32(self.kvf);
                r.go("attn", &p.pattn, [2, 1, t32], push, true);
                let push = Push::new().u64(part).u64(big).u64(ps.m16).u32(1).u32(1).u32(self.kvf);
                r.go("attn_merge", &p.attn_merge, [16, t32, 1], push, true);
                gemm(r, ps, "gemm attn_out", o, ps.m16, ps.y, D, 0);
            }
        }
        self.combine_chunk(r, ps, tn, [0, 0], Some(&l.fhc));
        self.ablate(r, ps.res, tn);
        self.hc_mix_chunk(r, &l.fhc, ps, tn, true);
        // MoE: router, top 8, grouping by expert, gate/up (routed by tile list, shared on all rows), down
        gemm(r, ps, "gemm router", &l.router, ps.x16, ps.rl, 257, 0);
        let push = Push::new().u64(ps.rl).u64(ps.ids).u64(ps.wts).u64(0).u32(0);
        r.go("topk", &p.topk, [t32, 1, 1], push, true);
        let push = Push::new().u64(ps.ids).u64(ps.list).u64(ps.tiles).u32(8 * t32).u32(self.cfg.n_expert as u32);
        r.go("group", &p.group, [1, 1, 1], push, true);
        let cold = l.cold.as_ref().filter(|_| li.is_some());
        if cold.is_some() {
            // the layer's cold experts (`cold.rs`): the command buffer ends here, and the host submits the next one
            // once it has staged them. The GPU never waits on the host inside a submission: the kernel kills a
            // submission that runs ~2 s (a silent queue reset), and staging from the SSD can take that long.
            r.cmd().end()?;
            r.cur.set(r.cur.get() + 1);
            r.cmd().begin(false)?;
            r.cmd().barrier();
            gates.borrow_mut().push(r.cur.get());
        }
        let ff = self.cfg.n_ff_exp as u32;
        let tiles = (8 * tn / 256 + self.cfg.n_expert) as u32;
        let ex = |a: u64, w: u64, y: u64, n: u32, k: u32, mode: u32, off: u32, listed: bool| {
            let (table, list, tl) = if listed { (l.table, ps.list, ps.tiles) } else { (0, 0, 0) };
            Push::new().u64(a).u64(w).u64(y).u64(table).u64(list).u64(tl).u32(t32).u32(n).u32(k).u32(mode).u32(D as u32).u32(off).u32(0).u64(p.grid.addr)
        };
        let at = if l.vram { "vram" } else { "host" };
        let push = ex(ps.x16, 0, ps.act16, 2 * ff, D as u32, 1, 0, true);
        r.go(&format!("gemm moe_gate_up {at}"), &p.gemm[&l.gu_ty], [2 * ff / 64, tiles, 1], push, false);
        let push = ex(ps.x16, l.sh_blob, ps.sact16, 2 * ff, D as u32, 1, 0, false);
        r.go("gemm shared_gate_up", &p.gemm[&l.sh_ty], [2 * ff / 64, tn.div_ceil(256) as u32, 1], push, true);
        let push = ex(ps.act16, 0, big, D as u32, ff, 2, l.down_off, true);
        r.go(&format!("gemm moe_down {at}"), &p.gemm[&l.d_ty], [(D / 64) as u32, tiles, 1], push, false);
        gemm(r, ps, "gemm shared_down", &l.sh_down, ps.sact16, ps.y, D, 0);
        let next = li.map(|li| &self.layers[li + 1..self.n_trunk]).and_then(|n| n.first()).filter(|n| n.ple.is_none());
        self.combine_chunk(r, ps, tn, [ps.wts, big], next.map(|n| &n.ahc));
        if let Some((gpu, _)) = cold {
            r.cmd().set_host(gpu); // the layer's staging half is free again
        }
        self.ablate(r, ps.res, tn);
        if let (Some(dbg), Some(li)) = (self.debug, li) {
            copy(r, ps.res + ((tn - 1) * HC * D * 4) as u64, dbg + (li * HC * D * 4) as u64, HC * D, true);
            copy(r, ps.ids + ((tn - 1) * 8 * 4) as u64, self.routes + (li * 32) as u64, 8, true);
            if let Some(pr) = self.proutes
                && pos0 < PROUTES
            {
                copy(r, ps.ids, pr + ((li * PROUTES + pos0) * 32) as u64, 8 * tn.min(PROUTES - pos0), true);
            }
        }
        Ok(())
    }

    /// Whether `combine_chunk` also prepares the int8 input of `h`.
    fn fuses(&self, h: &HcA) -> bool {
        self.ablate.is_none() && ty_of(h.down.parts[0].0) == GgmlType::Q8_0
    }

    /// Prefill: a sublayer's output y back into the streams (the MoE's with its [weights, expert outputs]); `next`: the
    /// hyper-connection that reads them next.
    fn combine_chunk(&self, r: &Rec<'_, Pipes>, ps: &PScratch, tn: usize, moe: [u64; 2], next: Option<&HcA>) {
        let push = Push::new().u64(ps.y).u64(ps.res).u64(ps.lo).u64(moe[0]).u64(moe[1]);
        if let Some(h) = next.filter(|h| self.fuses(h)) {
            let push = push.u64(h.norm).u64(ps.a8).u64(ps.as8).u64(ps.rinv).f32(self.cfg.eps).u32(tn.next_multiple_of(256) as u32);
            r.go("combine", &r.p.combine, [tn as u32, 1, 1], push, true);
        } else {
            r.go("combine", &r.p.bat[COMBINE_B], [(D / 256) as u32, tn as u32, 1], push.f32(self.cfg.eps), true);
        }
    }

    /// Prefill: x16 = the hyper-connection mix of every token's streams (inject logits at lo [t][256..260]).
    /// `after`: a `combine_chunk` came right before.
    fn hc_mix_chunk(&self, r: &Rec<'_, Pipes>, h: &HcA, ps: &PScratch, tn: usize, after: bool) {
        let (t32, eps) = (tn as u32, self.cfg.eps);
        let bat = |label: &str, mode: usize, a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &r.p.bat[mode], [t32, 1, 1], push, true);
        };
        let ready = after && self.fuses(h);
        if !ready {
            bat("hc_norm", HC_NORM, [ps.res, ps.xn16, ps.rinv, h.norm, 0]);
        }
        let (k, kl) = (HC * D, HC * D / HC_KS);
        let &[(ty, w, n, 0)] = &h.down.parts[..] else { unreachable!() };
        let i8 = ty_of(ty) == GgmlType::Q8_0;
        if i8 && !ready {
            to_i8(r, ps, ps.xn16, k);
        }
        let lot = tn.next_multiple_of(256) * 260; // floats per partial
        for s in 0..HC_KS {
            let w = w + (s * gpu_row_bytes(ty_of(ty), kl)) as u64; // kl columns are whole blocks in every format
            if i8 {
                gemm8(r, ps, "gemm hc_down", w, n, (s * kl, kl, k), ps.lo + (4 * s * lot) as u64, 260, 0, s + 1 == HC_KS);
                continue;
            }
            let push = Push::new().u64(ps.xn16 + (2 * s * kl) as u64).u64(w).u64(ps.lo + (4 * s * lot) as u64).u64(0).u64(0).u64(0);
            let push = push.u32(tn as u32).u32(n as u32).u32(k as u32).u32(0).u32(260).u32(0).u32(kl as u32).u64(r.p.grid.addr);
            let kernel = r.p.hc_gemm_q8.as_ref().filter(|_| ty_of(ty) == GgmlType::Q8_0).unwrap_or(&r.p.gemm[&ty]);
            r.go("gemm hc_down", kernel, [n.div_ceil(64) as u32, tn.div_ceil(256) as u32, 1], push, s + 1 == HC_KS);
        }
        bat("hc_lo", HC_LO, [ps.lo, ps.l16, HC_KS as u64, lot as u64, 0]);
        let half = match h.up.parts[..] {
            [(ty, w, n, 0)] if ty_of(ty) == GgmlType::Q8_0 => {
                to_i8(r, ps, ps.l16, h.up.k);
                gemm8(r, ps, "gemm hc_up", w, n, (0, h.up.k, h.up.k), ps.big, HC * D, 1, true);
                true
            }
            _ => {
                gemm(r, ps, "gemm hc_up", &h.up, ps.l16, ps.big, HC * D, 0);
                false
            }
        };
        bat("hc_mix", if half { HC_MIX16 } else { HC_MIXB }, [ps.res, ps.x16, ps.rinv, h.norm, ps.big]);
    }

    /// x = the hyper-connection mix of the residual streams of nt tokens (also leaves the inject logits at
    /// lo[t][256..260]).
    fn hc_mix(&self, r: &Rec<'_, Pipes>, nt: usize, h: &HcA) {
        let s = &self.s;
        self.mv(r, nt, "hc_down", HC_DOWN, &h.down, s.res, s.lo, [h.norm, s.rinv, 0, 0], [0, 0]);
        self.mv(r, nt, "hc_up", HC_UP, &h.up, s.lo, s.x, [s.res, h.norm, s.rinv, 0], [0, 0]);
    }

    /// One q4_mv dispatch per part of `lin` for nt tokens (part rows land at y[t] + first row); `st` = the
    /// per-token strides of a2 and a3 in combine mode, in plain mode st[0] = y's (0: the matrix's rows).
    #[allow(clippy::too_many_arguments)]
    fn mv(&self, r: &Rec<'_, Pipes>, nt: usize, label: &str, mode: u32, lin: &Lin, x: u64, y: u64, a: [u64; 4], st: [u32; 2]) {
        self.mv_b(r, nt, label, mode, lin, x, y, a, st, true)
    }

    /// `mv`, with a barrier after it only if `bar` (the parts of a matrix write disjoint rows: none between them).
    #[allow(clippy::too_many_arguments)]
    fn mv_b(&self, r: &Rec<'_, Pipes>, nt: usize, label: &str, mode: u32, lin: &Lin, x: u64, y: u64, a: [u64; 4], st: [u32; 2], bar: bool) {
        let sg = WAVE_SIZE as usize;
        // HC down products of several rows reuse their normalized tile. Two-row Q8_0 projections use a whole wave (32
        // lanes a row); the other formats, and the large output head, keep eight (their decode is dearer per
        // byte, and more rows in flight hide it: GSQ's mixed K/IQ quants verify 0.6 ms a step faster).
        let bat = sg == 32 && ((mode & BATCHED != 0 && nt > 1 && lin.k % 2048 == 0)
            || (mode == HC_DOWN && nt > 1 && D == 2048));
        let mode = mode & !BATCHED;
        assert!(mode == PLAIN || lin.parts.len() == 1, "{label}: only plain products take mixed formats");
        let ks = match mode {
            HC_DOWN => D,
            HC_UP => 256,
            _ => lin.k,
        };
        let lds = match mode {
            _ if bat => (if nt > 3 { 1088 } else { 2176 }) * nt as u32,
            HC_DOWN => 2176,
            HC_UP => 2176,
            _ => 64,
        };
        let ys = if st[0] > 0 { st[0] } else { lin.parts.iter().map(|p| p.2).sum::<usize>() as u32 }; // plain
        for (pi, &(ty, w, n, r0)) in lin.parts.iter().enumerate() {
            let wide = bat && nt == 2 && mode != OUTPUT && ty_of(ty) == GgmlType::Q8_0;
            let tpr = match mode {
                _ if wide => 32,
                _ if bat => 8,
                HC_UP => sg / 4,
                _ => sg,
            }.min(ks / 64);
            let per = (256 / sg) * (sg / tpr); // rows per workgroup
            let push = Push::new().u64(w).u64(x).u64(y + 4 * r0 as u64).u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]);
            let push = push.u32(n as u32).u32(lin.k as u32).u32(D as u32).u32(256).f32(self.cfg.eps);
            let push = push.u32(st[0]).u32(st[1]).u32(ys);
            let gy = if mode == HC_DOWN { HC as u32 } else { 1 };
            let key = (ty, mode, nt as u32, lds, if wide { 2 } else { bat as u32 });
            let pl = r.p.mv.borrow_mut().entry(key).or_insert_with(|| Arc::new(mv_pipeline(&r.p.ctx, key).expect("q4_mv pipeline"))).clone();
            r.go(label, &pl, [n.div_ceil(per) as u32, gy, 1], push, bar && pi + 1 == lin.parts.len());
        }
    }
}

/// Test hook: Y [m][n] = X W[r0 .. r0 + n]^T for a GGUF matrix and X f32 [m][k], on the prefill GEMM (X is
/// rounded to f16 on the way, as in prefill; `i8`: on to int8, for Q8_0 weights).
pub fn gemm_test(t: &Tensor, r0: usize, n: usize, x: &[f32], i8: bool) -> Result<Vec<f32>> {
    let ctx = Arc::new(Context::new(false)?);
    let p = pipelines(&ctx, KV_F16)?;
    let (k, m) = (t.cols(), x.len() / t.cols());
    let mut b = Vec::new();
    gpu_rows(t, r0, n, &mut b);
    let wb = Buffer::new(&ctx, b.len() as u64, Mem::Upload)?;
    wb.write(0, &b);
    let xb = Buffer::new(&ctx, 4 * x.len() as u64, Mem::Upload)?;
    xb.write(0, x);
    let x16 = Buffer::new(&ctx, 2 * x.len() as u64, Mem::Device)?;
    let yb = Buffer::new(&ctx, (4 * m.next_multiple_of(256) * n) as u64, Mem::Readback)?;
    let sb = Buffer::new(&ctx, PScratch::new(0, m, 256, 1).1, Mem::Device)?;
    let ps = PScratch::new(sb.addr, m, 256, 1).0;
    let cmd = Cmd::new(&ctx)?;
    cmd.begin(false)?;
    let r = Rec { cmds: std::slice::from_ref(&cmd), cur: Default::default(), p: &p, prof: None, labels: Default::default(), tn: m };
    let push = Push::new().u64(xb.addr).u64(x16.addr).u64(0).u64(0).u64(0).f32(0.0);
    assert!(m * k % D == 0);
    r.go("to_f16", &p.bat[TO_F16], [(m * k / D) as u32, 1, 1], push, true);
    if i8 {
        to_i8(&r, &ps, x16.addr, k);
    }
    gemm_rows(&r, i8.then_some(&ps), "gemm", &Lin { k, parts: vec![(ty_id(t.ty)?, wb.addr, n, 0)] }, x16.addr, yb.addr, n, 0, m);
    cmd.host_barrier().end()?;
    cmd.submit_wait()?;
    Ok(yb.read(0, m * n))
}

/// The draft's output head over the tokens the context has seen (CLOCK eviction), starting from the lowest ids
/// (the most common BPE pieces): 1/8 of the full head's bytes. Drafts only steer speculation: speed, not output.
struct DraftVocab {
    buf: Buffer,
    row: usize,
    ty: u32,
    k: usize,
    /// slot -> token, token -> slot (u32::MAX: absent), the CLOCK reference bits and hand
    token: Vec<u32>,
    slot: Vec<u32>,
    used: Vec<bool>,
    hand: usize,
    /// history tokens already added
    seen: usize,
}

const DRAFT_VOCAB: usize = 32768;

impl DraftVocab {
    fn new(ctx: &Arc<Context>, out: &Tensor) -> Result<Self> {
        let n = DRAFT_VOCAB.min(out.rows());
        let row = gpu_row_bytes(out.ty, out.cols());
        let buf = Buffer::new(ctx, (n * row) as u64, Mem::Rebar)?;
        let mut b = Vec::with_capacity(n * row);
        gpu_rows(out, 0, n, &mut b);
        buf.write(0, &b);
        let mut slot = vec![u32::MAX; out.rows()];
        for (i, s) in slot[..n].iter_mut().enumerate() {
            *s = i as u32;
        }
        Ok(Self { buf, row, ty: ty_id(out.ty)?, k: out.cols(), token: (0..n as u32).collect(), slot, used: vec![false; n], hand: 0, seen: 0 })
    }

    fn lin(&self) -> Lin {
        Lin { k: self.k, parts: vec![(self.ty, self.buf.addr, self.token.len(), 0)] }
    }

    /// Adds the history's new tokens and `toks`.
    fn sync(&mut self, history: &[u32], toks: &[u32], out: &Tensor) {
        self.seen = self.seen.min(history.len());
        let new: Vec<u32> = history[self.seen..].iter().chain(toks).copied().collect();
        self.seen = history.len();
        let mut b = Vec::with_capacity(self.row);
        for t in new {
            let s = self.slot[t as usize];
            if s != u32::MAX {
                self.used[s as usize] = true;
                continue;
            }
            while self.used[self.hand] {
                self.used[self.hand] = false;
                self.hand = (self.hand + 1) % self.token.len();
            }
            let h = self.hand;
            self.slot[self.token[h] as usize] = u32::MAX;
            (self.token[h], self.slot[t as usize], self.used[h]) = (t, h as u32, true);
            self.hand = (h + 1) % self.token.len();
            b.clear();
            gpu_rows(out, t as usize, 1, &mut b);
            self.buf.write(h * self.row, &b);
        }
    }
}
