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

use super::{Arena, Pack, Rec, cache};

mod cold;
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
/// A larger single-sequence tile amortizes expert padding and per-chunk uploads.
/// Keep the serving scheduler's existing quantum and all explicit overrides.
const SINGLE_CHUNK: usize = CHUNK * 2;
/// The expert usage profile (cache.rs), in ~/.cache/banana
const PROFILE: &str = "expert-usage-qwen4.bin";
/// Positions per KV page (q4_attn_prep, q4_attn, q4_score). A page holds, per attention layer, K and V
/// [KV_PAGE][2 heads] records of 512 bytes (f16), 272 (q8_0), 144 (q4r) or 160 (q4r16), then the pooled keys (512
/// bytes per block of 4).
const KV_PAGE: usize = 1024;
/// KV formats (QWEN4_KV): f16, q8_0 (the default: 8 f16 scales, one per 32 values, then 256 int8 per head), or
/// 4-bit Gaussian levels with an f16 scale per 32 (q4r) or 16 (q4r16) values; all but f16 Hadamard-rotated
const KV_F16: u32 = 0;
const KV_Q8: u32 = 1;
const KV_Q4R: u32 = 2;
const KV_Q4R16: u32 = 3;
/// Positions in the ring of raw indexer keys (q4_attn_prep: a block's pooling reads its 4; a chunk writes all of
/// its own first).
const IK_RING: usize = 16384;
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
        GgmlType::IQ2XXS => 8,
        GgmlType::IQ2XS => 9,
        GgmlType::IQ2S => 10,
        GgmlType::IQ3XXS => 11,
        GgmlType::IQ3S => 12,
        GgmlType::IQ1M => 13,
        GgmlType::IQ4NL => anyhow::bail!("IQ4_NL matrices are not supported on the GPU"),
        GgmlType::Q4_1 => anyhow::bail!("Q4_1 matrices are not supported on the GPU"),
    })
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
    /// the IQ codebooks (q4.glsl's q4_grid)
    grid: Buffer,
    bat: Vec<Pipeline>,
    delta_prep: Pipeline,
    delta_scan: Pipeline,
    group: Pipeline,
    copy: Pipeline,
    topk: Pipeline,
    delta: Pipeline,
    batch_delta: Option<Pipeline>,
    attn_prep: Pipeline,
    decode_score: Vec<Pipeline>,
    batch_score: Option<Pipeline>,
    batch_select: Option<Pipeline>,
    iscore: Pipeline,
    pattn: Pipeline,
    pselect: Pipeline,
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

struct BatchDecode {
    cmd: Cmd,
    lanes: Vec<BatchLane>,
    subsets: HashMap<u8, Cmd>,
    _decode_lanes: Buffer,
}

struct BatchLane {
    cmd: Cmd,
    address: DecodeLane,
    state: Buffer,
    _kv: Buffer,
    params: Buffer,
    rpos: Buffer,
    tokens: Vec<u32>,
    images: Vec<Image>,
    snapshot: Option<Buffer>,
    saved: Option<usize>,
}

struct BatchScratch {
    base: u64,
    bytes: u64,
    own: Option<Buffer>,
}

#[derive(Clone, Copy)]
struct DecodeLane {
    index: u32,
    params: u64,
    rpos: u64,
    state_offset: u64,
    kv_offset: u64,
}

static ABLATION: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);

/// Directions of the residual stream for engines loaded from now on to remove: 1 to 4 orthonormal rows of 2048
/// f32 (None: none). They are projected out of the streams after every write to them, the same as removing them
/// from every weight that writes to the streams and from the embeddings (abliteration), without editing the
/// quantized weights.
pub fn set_ablation(rows: Option<Vec<u8>>) {
    *ABLATION.lock().unwrap() = rows;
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
    snap_keys: Vec<(u64, u64, usize)>, // (live ring offset, snapshot offset, tail rows)
    recurrent: u64, // full live-state prefix for batch forks, independent of snapshot size
    snap_at: Option<usize>,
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
    batch: Option<BatchDecode>,
    batch_scratch: Option<BatchScratch>,
    dlogits: Buffer,
    /// prefill command buffers (a chunk is split over them, LAYERS_PER_CMD layers each)
    pcmd: Vec<Cmd>,
    prof: Option<Timestamps>,
    /// Profile labels for serial decode, prefill and optional batched decode.
    /// `last_nt` counts tokens in the last serial decode, or is zero after a batch.
    labels: Vec<Vec<String>>,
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
/// KV cache; `fit`: the largest context per slot (a multiple of 64k) that leaves them room.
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
    /// Loads the GGUF at `path` for contexts up to `max_ctx`, KV cache format `kv` (f16, q8, q4r or q4r16), with or
    /// without the MTP block (`draft`; without it, plain decoding leaves its experts' and KV's VRAM to the expert
    /// cache, and prefill skips it). QWEN4_LAYERS=n keeps only the first n layers (and no output head: for checking
    /// layer outputs against the CPU reference on small machines); QWEN4_DEBUG=1 (or QWEN4_LAYERS) keeps every
    /// layer's residual of the last token (`layer_res`).
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, mtp: bool, kv: &str) -> Result<Self> {
        Self::load_inner(path, None, max_ctx, mtp, 1, kv)
    }

    /// `load_with` with MTP, its block taken from the GGUF at `draft`: another quant of the same model, whose
    /// better-kept block drafts more tokens that verify (drafts change the speed of speculative decoding, never
    /// what it samples).
    pub fn load_drafting(path: impl AsRef<Path>, draft: &Path, max_ctx: usize, kv: &str) -> Result<Self> {
        Self::load_inner(path, Some(draft), max_ctx, true, 1, kv)
    }

    /// Allocate a fixed batch of two or four text sequences, with a context limit per sequence.
    pub fn load_batch_with(path: impl AsRef<Path>, max_ctx: usize, sequences: usize, kv: &str) -> Result<Self> {
        ensure!([2, 4].contains(&sequences), "batch size must be 2 or 4");
        Self::load_inner(path, None, max_ctx, false, sequences, kv)
    }

    fn load_inner(path: impl AsRef<Path>, draft: Option<&Path>, max_ctx: usize, mtp: bool, sequences: usize, kv: &str) -> Result<Self> {
        let rows = sequences.max(NT);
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
            "q4r16" => KV_Q4R16,
            v => anyhow::bail!("KV format {v}: f16, q8, q4r or q4r16"),
        };
        let pipes = pipelines(&ctx, sequences > 1, kvf)?;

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
        let ablate = match ABLATION.lock().unwrap().as_deref() {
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
                MixA::Attn { ikc, .. } => {
                    *ikc = st.f32s(IK_RING * 128);
                    // Pooling reads the three preceding keys. The next MTP update can start up to NT-1
                    // positions earlier than the trunk, when it catches up after a wide verify.
                    let tail = if i < n_layers { 3 } else { 3 + NT - 1 };
                    snap_keys.push((*ikc, saved.f32s(tail * 128), tail));
                }
            }
        }
        let ple_ring = st.f32s(PLE_RING * HC * D);
        snap_fixed.push((ple_ring, saved.f32s(PLE_RING * HC * D), st.off - ple_ring));
        let recurrent = st.off;
        let mut a = st;
        let mut s = Scratch {
                res: a.f32s(rows * HC * D),
                h: a.f32s(rows * HC * D),
                lo: a.f32s(rows * 4 * 260),
                rinv: a.f32s(rows * 4),
                x: a.f32s(rows * D),
                proj: a.f32s(rows * 12352),
                mixo: a.f32s(rows * 4096),
                qr: a.f32s(rows * 4096),
                iqr: a.f32s(rows * 512),
                part: a.f32s(rows * 16 * SPLITS * 258),
                scores: a.f32s(rows * max_ctx / 4),
                sel: a.f32s(rows * cfg.idx_top_k / 4),
                rl: a.f32s(rows * 257),
                ids: a.f32s(rows * 8),
                wts: a.f32s(rows * 9),
                act: a.f32s(rows * 9 * ff),
                moe: a.f32s(rows * D),
                ctr: a.f32s(64),
                apart: a.f32s(rows * 2 * w.output.rows().div_ceil(8)),
        };
        let state = Buffer::new(&ctx, a.off, Mem::Device)?;
        // Multi-token verifies may leave several trunk rows for the next MTP update.
        snap_fixed.push((s.h, saved.f32s(rows * HC * D), (rows * HC * D * 4) as u64));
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
                MixA::Attn { ikc, .. } => *ikc += sb,
            }
        }
        let ple_ring = sb + ple_ring;

        // KV: pages of KV_PAGE positions, each holding every attention layer's K, V [KV_PAGE][2][256] (QWEN4_KV format) and
        // pooled indexer keys [KV_PAGE / 4][128] (f16 with q4r, f32 otherwise); the pages past the context in use
        // lend their VRAM to the expert cache. Never cleared: every position is written before it is read.
        let rec = [512, 272, 144, 160][kvf as usize];
        let key_bytes = if kvf >= KV_Q4R { 256 } else { 512 };
        let kv_layer = KV_PAGE * 4 * rec + KV_PAGE / 4 * key_bytes;
        let n_attn = layers.iter().filter(|l| matches!(l.mix, MixA::Attn { .. })).count();
        let kv_page = (n_attn * kv_layer) as u64;
        let kv = Buffer::new(&ctx, kv_page * max_ctx.div_ceil(KV_PAGE) as u64, Mem::Device)?;
        let kv_base = kv.addr;
        let mut ai = 0;
        for l in layers.iter_mut() {
            if let MixA::Attn { kc, vc, pooled, .. } = &mut l.mix {
                *kc = kv.addr + (ai * kv_layer) as u64;
                *vc = *kc + (KV_PAGE * 2 * rec) as u64;
                *pooled = *vc + (KV_PAGE * 2 * rec) as u64;
                ai += 1;
            }
        }

        // host io: [pos u32, checkpoint slot + 1 or 0 (see q4_delta); at 128: the MTP rows' first pos | at 256:
        // embeddings f32 [NT][D] | at 256 + 4 NT D: PLE rows f32 [NT][16 x 128] | at 256 + 8 NT D: the MTP rows'
        // embeddings f32 [NT][D]]
        let io = Buffer::new(&ctx, (256 + 12 * D * rows) as u64, Mem::Upload)?;
        let default_chunk = if sequences == 1 && kvf == KV_Q4R { SINGLE_CHUNK } else { CHUNK };
        let requested_chunk = std::env::var("QWEN4_CHUNK").ok().map(|v| v.parse::<usize>()).transpose()?;
        let chunk = requested_chunk.unwrap_or(default_chunk);
        ensure!(chunk + 3 <= IK_RING, "prefill chunk over {} tokens", IK_RING - 3);
        let pio = Buffer::new(&ctx, (256 + 8 * D * chunk) as u64, Mem::Upload)?;
        let rpos = Buffer::new(&ctx, 16 * (max_ctx + 1) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, (4 * vocab * rows) as u64, Mem::Readback)?;
        let amax = Buffer::new(&ctx, (4 * NT + 4) as u64, Mem::Readback)?; // + the draft's
        let dlogits = Buffer::new(&ctx, (4 * vocab) as u64, Mem::Readback)?;
        let dvocab = mtp.is_some().then(|| DraftVocab::new(&ctx, &w.output)).transpose()?;
        let routes = Buffer::new(&ctx, (32 * n_layers * rows) as u64, Mem::Readback)?;
        let debug = debug.then(|| Buffer::new(&ctx, (4 * HC * D * n_layers * sequences) as u64, Mem::Readback)).transpose()?;
        // Reserve the other lanes before sizing the shared expert cache.
        let lane_buffers = (1..sequences).map(|_| -> Result<_> {
            Ok((
                Buffer::new(&ctx, recurrent, Mem::Device)?,
                Buffer::new(&ctx, kv.size, Mem::Device)?,
                Buffer::new(&ctx, 8, Mem::Upload)?,
                Buffer::new(&ctx, rpos.size, Mem::Upload)?,
            ))
        }).collect::<Result<Vec<_>>>()?;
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
            // the context whose KV leaves room for them and full prefill chunks (each slot has its own KV)
            let short = in_vram + PScratch::new(0, CHUNK, max_ctx, top).1 - free;
            let per_token = kv_page / KV_PAGE as u64 * sequences as u64;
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
        let decode_lanes = if sequences > 1 {
            Some(Buffer::new(&ctx, (24 * sequences) as u64, Mem::Rebar)?)
        } else {
            None
        };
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
            pg: (kv_page / 65536) as u32,
            kvf,
            rows,
            decode_lanes: decode_lanes.as_ref().map_or(0, |b| b.addr),
            skip,
        };
        let mut labels = (1..=NT).map(|nt| g.record(&cmds[nt - 1], &pipes, prof.as_ref(), nt, &[])).collect::<Result<Vec<_>>>()?;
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
        let batch = if sequences > 1 {
            let mut addresses = vec![g.primary_lane(g.io)];
            let mut lanes = Vec::with_capacity(sequences - 1);
            for (i, (lane_state, lane_kv, params, lane_rpos)) in lane_buffers.into_iter().enumerate() {
                let address = DecodeLane {
                    index: (i + 1) as u32,
                    params: params.addr,
                    rpos: lane_rpos.addr,
                    state_offset: lane_state.addr.wrapping_sub(state.addr),
                    kv_offset: lane_kv.addr.wrapping_sub(kv_base),
                };
                let cmd = Cmd::new(&ctx)?;
                g.record(&cmd, &pipes, None, 1, &[address])?;
                addresses.push(address);
                lanes.push(BatchLane { cmd, address, state: lane_state, _kv: lane_kv, params, rpos: lane_rpos, tokens: Vec::new(), images: Vec::new(), snapshot: None, saved: None });
            }
            let decode_lanes = decode_lanes.expect("batch descriptors");
            let descriptors: Vec<_> = addresses.iter().flat_map(|lane| [lane.params, lane.state_offset, lane.kv_offset]).collect();
            decode_lanes.write(0, &descriptors);
            let cmd = Cmd::new(&ctx)?;
            labels.push(g.record(&cmd, &pipes, prof.as_ref(), sequences, &addresses)?);
            Some(BatchDecode { cmd, lanes, subsets: HashMap::new(), _decode_lanes: decode_lanes })
        } else {
            None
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
            recurrent,
            snap_at: None,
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
            batch,
            batch_scratch: None,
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
        if let Some(c) = &e.cold {
            c.prefetch();
        }
        e.reset()?;
        Ok(e)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.release_serving_scratch()?;
        let c = Cmd::new(&self.ctx)?;
        c.begin(false)?;
        c.fill(&self.state, 0, self.state.size, 0);
        if let Some(batch) = &self.batch {
            for lane in &batch.lanes {
                c.fill(&lane.state, 0, lane.state.size, 0);
            }
        }
        c.end()?;
        c.submit_wait()?;
        self.pos = 0;
        self.last_nt = 1;
        self.from = 0;
        self.tokens.clear();
        if let Some(batch) = &mut self.batch {
            for lane in &mut batch.lanes {
                lane.tokens.clear();
                lane.images.clear();
                lane.saved = None;
            }
        }
        self.imgs.clear();
        self.snap_at = None;
        self.routes_seen.clear();
        self.pre = None;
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
        for &(live, snap, tail) in &self.snap_keys {
            let start = pos.saturating_sub(tail);
            for (i, t) in (start..pos).enumerate() {
                copy(live + ((t % IK_RING) * 128 * 4) as u64, snap + (i * 128 * 4) as u64, 128 * 4);
            }
        }
        c.host_barrier().end()?;
        c.submit_wait()
    }

    /// Writes pos, the checkpoint flag and the tokens' embeddings to `io` (their PLE rows follow in `upload_ple`,
    /// while the GPU already runs layer 0); returns whether slot 0 was all there already (`pre`).
    fn upload(&mut self, toks: &[u32]) -> bool {
        let pos0 = self.pos;
        self.io.write(0, &[pos0 as u32, self.from]);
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
    /// max(nx, ny) instead of nx ny.
    pub fn add_image(&mut self, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        ensure!(emb.len() == nx * ny * D && start >= self.pos && self.imgs.last().is_none_or(|i| i.start + i.nx * i.ny <= start), "bad image placement");
        self.imgs.push(Image { start, nx, ny, emb });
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
        Self::write_rpos(&self.imgs, &self.rpos, s, n.min((self.max_ctx + 1).saturating_sub(s)));
    }

    fn write_rpos(images: &[Image], buffer: &Buffer, start: usize, count: usize) {
        let positions: Vec<_> = (start..start + count).flat_map(|pos| {
            let [t, h, w] = Self::rope_pos(images, pos);
            [t, h, w, 0]
        }).collect();
        buffer.write(16 * start, &positions);
    }

    /// Slot t's PLE table rows (in parallel: each is a random read of the mmapped table, almost always a page
    /// fault to disk).
    fn ple_slot(&self, t: usize, tok: u32, before: &[u32]) {
        if let Some(rows) = Self::ple_rows(&self.w, self.ple_cache.as_ref(), tok, &self.tokens, before) {
            self.write_ple_slot(t, &rows);
        }
    }

    fn ple_rows(w: &Weights, cache: Option<&PleCache>, tok: u32, history: &[u32], before: &[u32]) -> Option<Vec<f32>> {
        let (Some(p), Some(table)) = (&w.cfg.ple, &w.ple_table) else { return None };
        let n = history.len() + before.len();
        let at = |q: usize| if q < history.len() { history[q] } else { before[q - history.len()] };
        let prev: Vec<Option<u32>> = (1..p.ngram).map(|s| n.checked_sub(s).map(at)).collect();
        let mut e = vec![0f32; p.n_heads() * p.dim];
        ple_fill(p, table, cache, tok, &prev, &mut e);
        Some(e)
    }

    fn write_ple_slot(&self, t: usize, rows: &[f32]) {
        self.io.write(256 + 4 * D * self.g.rows + 4 * t * rows.len(), rows);
    }


    /// Clears the cold layers' doorbells (once the submission that rang them is done).
    fn reset_cold(&self) -> Result<()> {
        self.cold.as_ref().map_or(Ok(()), |c| c.reset())
    }

    /// Cold-expert routes since load, and how many of them were staged from the mapped file (None: no cold
    /// experts).
    pub fn cold_stats(&self) -> Option<(u64, u64)> {
        self.cold.as_ref().map(|c| (c.uses, c.staged))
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

    /// Advance an individual sequence while keeping the other histories resident.
    pub fn step_sequence(&mut self, sequence: usize, token: u32) -> Result<Vec<f32>> {
        if sequence == 0 {
            return self.step(token);
        }
        Ok(self.step_active(&[(sequence, token)])?.pop().expect("one logit row"))
    }

    /// Advance the selected slots, in increasing slot order, returning the corresponding logits.
    pub fn step_active(&mut self, tokens: &[(usize, u32)]) -> Result<Vec<Vec<f32>>> {
        use rayon::prelude::*;
        let batch = self.batch.as_ref().ok_or_else(|| anyhow::anyhow!("load with Engine::load_batch_with"))?;
        let count = batch.lanes.len() + 1;
        ensure!(!tokens.is_empty() && tokens.windows(2).all(|p| p[0].0 < p[1].0), "batch slots must be in increasing order");
        for &(seq, tok) in tokens {
            ensure!(seq < count && (tok as usize) < self.vocab, "invalid batch slot or token");
            ensure!(self.sequence_history(seq).len() < self.max_ctx, "batch context full");
        }
        let all = tokens.len() == count;
        let mask = tokens.iter().fold(0u8, |mask, &(seq, _)| mask | (1 << seq));
        if tokens.len() > 1 && !all && !batch.subsets.contains_key(&mask) {
            let addresses: Vec<_> = tokens.iter().map(|&(seq, _)| {
                if seq == 0 { self.g.primary_lane(self.g.io) } else { batch.lanes[seq - 1].address }
            }).collect();
            let cmd = Cmd::new(&self.ctx)?;
            self.g.record(&cmd, &self.p, None, tokens.len(), &addresses)?;
            self.batch.as_mut().unwrap().subsets.insert(mask, cmd);
        }
        self.observe()?;
        if tokens[0].0 == 0 {
            self.cache.set_kv(self.kv_bytes(self.pos + 1))?;
        }

        let batch = self.batch.as_ref().unwrap();
        let mut histories = Vec::with_capacity(tokens.len());
        for (row, &(seq, tok)) in tokens.iter().enumerate() {
            if seq == 0 {
                self.io.write(0, &[self.pos as u32, self.from]);
                self.embed_slot(row, tok);
                histories.push(&self.tokens);
            } else {
                let lane = &batch.lanes[seq - 1];
                let pos = lane.tokens.len();
                lane.params.write(0, &[pos as u32, 0]);
                Self::write_rpos(&lane.images, &lane.rpos, pos, 1);
                let mut x = vec![0f32; D];
                embed(&lane.images, &self.w.tok_embd, pos, tok, &mut x);
                self.io.write(256 + 4 * D * row, &x);
                histories.push(&lane.tokens);
            }
        }
        let cmd = match (all, tokens) {
            (true, _) => &batch.cmd,
            (false, [(0, _)]) => &self.cmds[0],
            (false, [(seq, _)]) => &batch.lanes[seq - 1].cmd,
            (false, _) => &batch.subsets[&mask],
        };
        cmd.submit(&[], &[])?;
        let since = std::time::Instant::now();
        let w = &self.w;
        let row_cache = self.ple_cache.as_ref();
        let ple: Vec<_> = histories.par_iter().zip(tokens).map(|(history, &(_, tok))| Self::ple_rows(w, row_cache, tok, history, &[])).collect();
        for (row, rows) in ple.into_iter().enumerate() {
            if let Some(rows) = rows {
                self.write_ple_slot(row, &rows);
            }
        }
        self.ple_ev.set()?;
        let rows = tokens.len();
        // the lanes `cmd` was recorded with (for the rest of an aborted step)
        let lanes: Vec<DecodeLane> = if tokens == [(0, tokens[0].1)] {
            Vec::new()
        } else {
            tokens.iter().map(|&(seq, _)| if seq == 0 { self.g.primary_lane(self.g.io) } else { batch.lanes[seq - 1].address }).collect()
        };
        let served = match &mut self.cold {
            Some(c) => serve_decode(c, &self.g, &self.p, &self.ctx, &self.routes, self.n_layers, rows, &lanes, cmd, since),
            None => Ok(None),
        };
        cmd.wait()?;
        if let Ok(Some(rest)) = &served {
            rest.wait()?;
        }
        self.ple_ev.reset()?;
        self.reset_cold()?;
        served?;

        let batch = self.batch.as_mut().unwrap();
        for &(seq, token) in tokens {
            if seq == 0 {
                self.tokens.push(token);
                self.pos += 1;
                self.from = 0;
                self.pre = None;
            } else {
                batch.lanes[seq - 1].tokens.push(token);
            }
        }
        self.last_nt = if all { 0 } else { 1 };
        self.routes_seen = self.routes.read(0, 8 * self.n_layers * tokens.len());
        Ok((0..tokens.len()).map(|row| self.read_logits(row)).collect())
    }

    /// Clear one slot for a new prompt. KV entries are replaced when that slot is next used.
    pub fn reset_sequence(&mut self, sequence: usize) -> Result<()> {
        let (state, used) = if sequence == 0 {
            (&self.state, self.state.size)
        } else {
            let state = &self.batch.as_ref().and_then(|batch| batch.lanes.get(sequence - 1))
                .ok_or_else(|| anyhow::anyhow!("invalid batch sequence"))?.state;
            (state, state.size)
        };
        let cmd = Cmd::new(&self.ctx)?;
        cmd.begin(false)?.fill(state, 0, used, 0).end()?;
        cmd.submit_wait()?;
        if sequence == 0 {
            self.pos = 0;
            self.from = 0;
            self.pre = None;
            self.snap_at = None;
            self.tokens.clear();
            self.imgs.clear();
        } else {
            let lane = &mut self.batch.as_mut().unwrap().lanes[sequence - 1];
            lane.tokens.clear();
            lane.images.clear();
            lane.saved = None;
        }
        Ok(())
    }

    /// Copy a text prefix at its current frontier into another batch slot.
    pub fn fork_sequence(&mut self, source: usize, target: usize) -> Result<usize> {
        let batch = self.batch.as_ref().ok_or_else(|| anyhow::anyhow!("fork needs batch slots"))?;
        ensure!(source != target && source <= batch.lanes.len() && target <= batch.lanes.len(), "invalid fork slots");
        let can_fork = if source == 0 {
            self.imgs.is_empty() && self.from == 0
        } else {
            batch.lanes[source - 1].images.is_empty()
        };
        ensure!(can_fork, "only settled text sequences can fork");
        let tokens = self.sequence_history(source).to_vec();
        ensure!(!tokens.is_empty(), "cannot fork an empty prefix");

        let kv_bytes = self.kv_bytes(tokens.len());
        if target == 0 {
            self.cache.set_kv(kv_bytes)?;
        }
        let batch = self.batch.as_ref().unwrap();
        let buffers = |slot: usize| {
            if slot == 0 {
                (&self.state, self.cache.kv_buffer(), &self.rpos)
            } else {
                let lane = &batch.lanes[slot - 1];
                (&lane.state, &lane._kv, &lane.rpos)
            }
        };
        let (source_state, source_kv, source_rpos) = buffers(source);
        let (target_state, target_kv, target_rpos) = buffers(target);
        let recurrent = self.recurrent;
        let cmd = Cmd::new(&self.ctx)?;
        // The indexer can still pool keys using earlier RoPE positions after the fork.
        cmd.begin(false)?.transfer_barrier().copy(source_state, 0, target_state, 0, recurrent)
            .copy(source_rpos, 0, target_rpos, 0, 16 * tokens.len() as u64);
        if kv_bytes != 0 {
            cmd.copy(source_kv, 0, target_kv, 0, kv_bytes);
        }
        cmd.transfer_barrier().end()?;
        cmd.submit_wait()?;

        let pos = tokens.len();
        if target == 0 {
            self.pos = pos;
            self.tokens = tokens;
            self.imgs.clear();
            self.from = 0;
            self.pre = None;
            self.snap_at = None;
        } else {
            let lane = &mut self.batch.as_mut().unwrap().lanes[target - 1];
            lane.tokens = tokens;
            lane.images.clear();
            lane.saved = None;
        }
        Ok(pos)
    }

    pub fn save_sequence(&mut self, sequence: usize) -> Result<()> {
        if sequence == 0 {
            return self.save();
        }
        let lane = &mut self.batch.as_mut().unwrap().lanes[sequence - 1];
        if lane.snapshot.is_none() {
            lane.snapshot = Some(Buffer::new(&self.ctx, lane.state.size, Mem::Upload)?);
        }
        let cmd = Cmd::new(&self.ctx)?;
        cmd.begin(false)?.transfer_barrier()
            .copy(&lane.state, 0, lane.snapshot.as_ref().unwrap(), 0, lane.state.size)
            .transfer_barrier().end()?;
        cmd.submit_wait()?;
        lane.saved = Some(lane.tokens.len());
        Ok(())
    }

    pub fn saved_sequence(&self, sequence: usize) -> Option<usize> {
        if sequence == 0 {
            self.saved()
        } else {
            self.batch.as_ref().unwrap().lanes[sequence - 1].saved
        }
    }

    pub fn restore_sequence(&mut self, sequence: usize) -> Result<usize> {
        let at = self.saved_sequence(sequence).ok_or_else(|| anyhow::anyhow!("nothing saved"))?;
        if sequence == 0 {
            self.restore()?;
        } else {
            let lane = &mut self.batch.as_mut().unwrap().lanes[sequence - 1];
            let cmd = Cmd::new(&self.ctx)?;
            cmd.begin(false)?.transfer_barrier()
                .copy(lane.snapshot.as_ref().unwrap(), 0, &lane.state, 0, lane.state.size)
                .transfer_barrier().end()?;
            cmd.submit_wait()?;
            lane.tokens.truncate(at);
            lane.images.retain(|image| image.start < at);
        }
        Ok(at)
    }

    pub fn add_sequence_image(&mut self, sequence: usize, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        if sequence == 0 {
            return self.add_image(start, nx, ny, emb);
        }
        let lane = self.batch.as_mut().and_then(|batch| batch.lanes.get_mut(sequence - 1))
            .ok_or_else(|| anyhow::anyhow!("invalid batch sequence"))?;
        ensure!(emb.len() == nx * ny * D && start >= lane.tokens.len()
            && lane.images.last().is_none_or(|image| image.start + image.nx * image.ny <= start), "bad image placement");
        lane.images.push(Image { start, nx, ny, emb });
        Ok(())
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
        self.cmds[nt - 1].submit(&[], &[])?;
        let since = std::time::Instant::now();
        self.upload_ple(toks, pre);
        self.ple_ev.set()?;
        let served = match &mut self.cold {
            Some(c) => serve_decode(c, &self.g, &self.p, &self.ctx, &self.routes, self.n_layers, nt, &[], &self.cmds[nt - 1], since),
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
        self.io.write(128, &[(self.pos + 1 - nt) as u32]);
        self.put_rpos(self.pos + 1 - nt, nt);
        let mut x = vec![0f32; D * nt];
        for (x, &t) in x.chunks_exact_mut(D).zip(toks) {
            row(&self.w.tok_embd, t as usize, x);
        }
        self.io.write(256 + 8 * D * NT, &x);
        let cmd = if output { &self.mcmds[nt - 1] } else { &self.mrows[nt - 1] };
        cmd.submit(&[], &[])?;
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
        self.prefill_sequence(0, tokens, progress)
    }

    /// Prefill a selected sequence and keep all other histories resident.
    pub fn prefill_sequence(&mut self, sequence: usize, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        self.release_serving_scratch()?;
        self.prefill_sequence_inner(sequence, tokens, progress, true, &[])
    }

    /// Process one serving chunk without reading logits, keeping the scratch between chunks.
    pub fn prefill_serving(&mut self, sequence: usize, tokens: &[u32], next: &[u32]) -> Result<()> {
        self.prefill_sequence_inner(sequence, tokens, &mut |_| {}, false, next)?;
        Ok(())
    }

    pub fn release_serving_scratch(&mut self) -> Result<()> {
        if let Some(scratch) = self.batch_scratch.take() {
            if scratch.own.is_none() {
                self.cache.give_back(self.kv_bytes(self.pos + 1))?;
            }
        }
        Ok(())
    }

    fn serving_scratch(&mut self, bytes: u64) -> Result<u64> {
        if let Some(scratch) = &self.batch_scratch {
            if bytes <= scratch.bytes && scratch.bytes <= bytes.saturating_mul(4) {
                return Ok(scratch.base);
            }
        }
        self.release_serving_scratch()?;
        let scratch = if let Some(base) = self.cache.borrow_own(bytes)? {
            BatchScratch { base, bytes, own: None }
        } else {
            let own = Buffer::new(&self.ctx, bytes, Mem::Device)?;
            BatchScratch { base: own.addr, bytes, own: Some(own) }
        };
        let base = scratch.base;
        self.batch_scratch = Some(scratch);
        Ok(base)
    }

    fn prefill_sequence_inner(&mut self, sequence: usize, tokens: &[u32], progress: &mut dyn FnMut(usize), output: bool, lookahead: &[u32]) -> Result<Vec<f32>> {
        let lane = if sequence == 0 {
            self.g.primary_lane(self.pio.addr)
        } else {
            self.batch.as_ref().and_then(|b| b.lanes.get(sequence - 1))
                .ok_or_else(|| anyhow::anyhow!("invalid batch sequence"))?.address
        };
        let pos = self.sequence_history(sequence).len();
        ensure!(tokens.len() <= self.max_ctx - pos, "context full ({} tokens)", self.max_ctx);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            return self.step_sequence(sequence, tokens[0]);
        }
        self.settle()?;
        self.observe()?;
        self.pre = None;
        let top = self.g.cfg.idx_top_k / self.g.cfg.kpool;
        let tn = tokens.len().min(self.chunk);
        let bytes = PScratch::new(0, tn, self.max_ctx, top).1;
        let used = self.kv_bytes(self.pos + if sequence == 0 { tokens.len() } else { 0 } + 1);
        let mut own = None;
        let mut borrowed = false;
        let base = if output {
            if let Some(base) = self.cache.borrow(bytes, used)? {
                borrowed = true;
                base
            } else {
                self.cache.set_kv(used)?;
                own.insert(Buffer::new(&self.ctx, bytes, Mem::Device)?).addr
            }
        } else {
            let base = self.serving_scratch(bytes)?;
            self.cache.set_kv(used)?;
            base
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
        // inputs across calls: sequences and image placements may change in between.
        let mut prepared = Vec::new();
        for (ci, &chunk) in chunks.iter().enumerate() {
            done += chunk.len();
            if chunk.len() == 1 {
                logits = self.step_sequence(sequence, chunk[0])?;
                progress(done);
                continue;
            }
            let pos0 = self.sequence_history(sequence).len();
            let trace = self.cold.is_some() && std::env::var_os("BANANA_COLD_TRACE").is_some();
            let t_chunk = std::time::Instant::now();
            self.upload_chunk(sequence, chunk, &prepared);
            let t_upload = t_chunk.elapsed();
            let (labels, parts, gates) = self.g.record_chunk(&self.pcmd, &self.p, self.prof.as_ref(), &ps, chunk.len(), pos0, self.pio.addr, group, lane, output)?;
            self.labels[NT] = labels;
            // the command buffers up to the first cold layer's routed experts go now; each later one once the host
            // has staged its cold layer's experts (on their own thread, a layer ahead of the GPU, while this one
            // prepares the next chunk)
            let first = gates.first().copied().unwrap_or(parts);
            for c in &self.pcmd[..first] {
                c.submit(&[], &[])?;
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
                                cb.submit(&[], &[])?;
                                submitted.store(i + 1, std::sync::atomic::Ordering::Relaxed);
                            }
                            Ok(())
                        })
                    })
                });
                let t_fill = std::time::Instant::now();
                let next = chunks.get(ci + 1).copied().unwrap_or(lookahead);
                let len = next.len() * 2 * D;
                if ci + 1 < chunks.len() && next.len() > 1 && prepared.try_reserve(len.saturating_sub(prepared.len())).is_ok() {
                    prepared.resize(len, 0.0);
                    self.fill_chunk(sequence, next, &mut prepared);
                } else if !next.is_empty() {
                    prepared.clear();
                    self.ple_prefetch(self.sequence_history(sequence), next);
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
            if sequence == 0 {
                self.pos += chunk.len();
            }
            if output {
                logits = self.read_logits(0);
            }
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

    pub fn sequence_history(&self, sequence: usize) -> &[u32] {
        if sequence == 0 {
            &self.tokens
        } else {
            &self.batch.as_ref().unwrap().lanes[sequence - 1].tokens
        }
    }

    /// Write the chunk's start and embeddings followed by its PLE rows. The
    /// preceding GPU command has finished using the upload buffer by this point.
    fn upload_chunk(&mut self, sequence: usize, tokens: &[u32], prepared: &[f32]) {
        let pos0 = self.sequence_history(sequence).len();
        let n = tokens.len();
        self.pio.write(0, &[pos0 as u32]);
        if prepared.is_empty() {
            // SAFETY: pio has 2 * D floats per token beyond the header and no
            // submitted command is reading this region until upload completes.
            let buf = unsafe { std::slice::from_raw_parts_mut(self.pio.ptr().add(256) as *mut f32, 2 * n * D) };
            self.fill_chunk(sequence, tokens, buf);
        } else {
            debug_assert_eq!(prepared.len(), 2 * n * D);
            self.pio.write(256, prepared);
        }
        if sequence == 0 {
            self.tokens.extend_from_slice(tokens);
            self.put_rpos(pos0, n);
        } else {
            let lane = &mut self.batch.as_mut().unwrap().lanes[sequence - 1];
            lane.tokens.extend_from_slice(tokens);
            Self::write_rpos(&lane.images, &lane.rpos, pos0, n);
        }
    }

    /// Prepare inputs against the history immediately before this chunk, without
    /// advancing the sequence or modifying anything the GPU may still be using.
    fn fill_chunk(&self, sequence: usize, tokens: &[u32], buf: &mut [f32]) {
        use rayon::prelude::*;
        let w = &self.w;
        let old = self.sequence_history(sequence);
        let pos0 = old.len();
        let (emb, rows) = buf.split_at_mut(tokens.len() * D);
        let imgs = if sequence == 0 { &self.imgs[..] } else { &self.batch.as_ref().unwrap().lanes[sequence - 1].images };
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
        let label_set = match (prefill, self.last_nt) {
            (true, _) => NT,
            (false, 0) => NT + 1,
            (false, nt) => nt - 1,
        };
        let labels = &self.labels[label_set];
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

fn pipelines(ctx: &Arc<Context>, batch: bool, kvf: u32) -> Result<Pipes> {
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
    let bat = (0..9).map(|m| Pipeline::new(ctx, "q4_bat", shaders::Q4_BAT, &opts(0, m))).collect::<Result<_>>()?;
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
        bat,
        delta_prep: p("q4_delta_prep", shaders::Q4_DELTA_PREP)?,
        delta_scan: p("q4_delta_scan", shaders::Q4_DELTA_SCAN)?,
        group: p("group", shaders::GROUP)?,
        copy: p("copy", shaders::COPY)?,
        topk: p("q4_topk", shaders::Q4_TOPK)?,
        delta: p("q4_delta", shaders::Q4_DELTA)?,
        batch_delta: batch.then(|| Pipeline::new(ctx, "q4_delta_batch", shaders::Q4_DELTA, &opts(1, 0))).transpose()?,
        attn_prep: p("q4_attn_prep", shaders::Q4_ATTN_PREP)?,
        decode_score: (1..=NT).map(|count| {
            let mut options = opts(8, 0);
            options.spec[2] = count as u32;
            options.spec[3] = SCORE_KEYS;
            Pipeline::new(ctx, "q4_score_decode", shaders::Q4_SCORE, &options)
        }).collect::<Result<_>>()?,
        batch_score: batch.then(|| {
            let mut options = opts(8, 1);
            options.spec[2] = 1;
            Pipeline::new(ctx, "q4_score_batch", shaders::Q4_SCORE, &options)
        }).transpose()?,
        batch_select: batch.then(|| Pipeline::new(ctx, "q4_pselect_batch", shaders::Q4_PSELECT, &opts(0, 1))).transpose()?,
        iscore: Pipeline::new(ctx, "q4_iscore", shaders::Q4_ISCORE, &opts(kvf, 0))?,
        pattn: Pipeline::new(ctx, "q4_pattn", shaders::Q4_PATTN, &opts(kvf, 0))?,
        pselect: p("q4_pselect", shaders::Q4_PSELECT)?,
        vit: p("vit", shaders::VIT)?,
        vit_attn: p("vit_attn", shaders::VIT_ATTN)?,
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
    /// KV page stride (KV_PAGE positions of every attention layer) in 64 KiB units
    pg: u32,
    /// KV format (KV_F16, KV_Q8, KV_Q4R, KV_Q4R16)
    kvf: u32,
    rows: usize,
    decode_lanes: u64,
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

/// Y[tn][ldy] (from column `col`) = A W^T for A f16 [tn][k], one q4_gemm per part of `lin`.
fn gemm(r: &Rec<'_, Pipes>, label: &str, lin: &Lin, a: u64, y: u64, ldy: usize, col: usize) {
    gemm_rows(r, label, lin, a, y, ldy, col, r.tn);
}

/// `gemm` for m rows of A.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(r: &Rec<'_, Pipes>, label: &str, lin: &Lin, a: u64, y: u64, ldy: usize, col: usize, m: usize) {
    for &(ty, w, n, r0) in &lin.parts {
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

/// Serves a submitted decode step's cold layers (`cold.rs`; `first` was recorded for `rows` tokens with `lanes`,
/// and submitted at `since`). Should the tier abort the pass at a cold layer, waits for it, has the layer staged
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
    lanes: &[DecodeLane],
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
        g.record_from(&rest, p, None, rows, lanes, Some(cold.run(i)))?;
        rest.submit(&[], &[])?;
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

    fn primary_lane(&self, params: u64) -> DecodeLane {
        DecodeLane { index: 0, params, rpos: self.rpos, state_offset: 0, kv_offset: 0 }
    }

    /// Records the decode of nt tokens (position, checkpoint flag and inputs from `io`).
    fn record(&self, cmd: &Cmd, p: &Pipes, prof: Option<&Timestamps>, nt: usize, lanes: &[DecodeLane]) -> Result<Vec<String>> {
        self.record_from(cmd, p, prof, nt, lanes, None)
    }

    /// `record`, or with `from` = Some(li) only the rest of a step aborted at trunk layer li's cold doorbell
    /// (`cold.rs`): from that layer's routed experts on (for one use: `begin(false)`).
    fn record_from(&self, cmd: &Cmd, p: &Pipes, prof: Option<&Timestamps>, nt: usize, lanes: &[DecodeLane], from: Option<usize>) -> Result<Vec<String>> {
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
            self.decode_layer(&r, nt, l, io, self.routes + 32 * li as u64, self.debug.map(|d| d + (li * HC * D * 4) as u64), lanes, false, tail);
        }
        if self.mtp.is_some() {
            copy(&r, s.res, s.h, nt * HC * D, false);
        }
        if let Some((h, out)) = &self.head {
            self.hc_mix(&r, nt, h);
            if !lanes.is_empty() {
                // step_batch reads logits, so it does not need the per-workgroup argmax reduction.
                let mode = if lanes.len() > 1 { PLAIN | BATCHED } else { PLAIN };
                self.mv(&r, nt, "output", mode, out, s.x, self.logits, [0; 4], [0, 0]);
            } else {
                self.mv(&r, nt, "output", OUTPUT | BATCHED, out, s.x, self.logits, [self.amax, s.apart, self.zeros, s.ctr + 4], [0, 0]);
            }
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
        gemm_rows(&r, "eh_proj", &m.eh, s.proj, s.res, D, 0, 4 * nt);
        self.ablate(&r, s.res, nt);
        self.decode_layer(&r, nt, &self.layers[self.n_trunk], io + 128, 0, None, &[], !output, false);
        if output {
            self.hc_mix(&r, nt, &m.head);
            let out = self.dhead.as_ref().unwrap_or(&self.head.as_ref().expect("output head").1);
            let a = [self.amax + 4 * NT as u64, s.apart, self.zeros, s.ctr + 8];
            self.mv(&r, 1, "mtp_output", OUTPUT, out, s.x + ((nt - 1) * D * 4) as u64, self.dlogits, a, [0, 0]);
        }
        cmd.host_barrier().end()?;
        Ok(())
    }

    /// Decode: one layer over the nt tokens' residual streams s.res (positions from `params`; `routes`: where
    /// topk leaves the experts for the cache, 0 for nowhere; `dbg`: where the last token's streams go).
    /// `tail`: only what follows the cold doorbell (the routed experts on), resuming an aborted step.
    #[allow(clippy::too_many_arguments)]
    fn decode_layer(&self, r: &Rec<'_, Pipes>, nt: usize, l: &LayerA, params: u64, routes: u64, dbg: Option<u64>, lanes: &[DecodeLane], state_only: bool, tail: bool) {
        let (p, s, io, eps, n32) = (r.p, &self.s, self.io, self.cfg.eps, nt as u32);
        let top = (self.cfg.idx_top_k / self.cfg.kpool) as u32; // pooled blocks a token attends to
        let ff = self.cfg.n_ff_exp;
        let stride = (self.max_ctx / 4) as u32;
        let sh_act = s.act + (self.rows * 8 * ff * 4) as u64; // the shared expert's activations [nt][ff], after the routed
        let bat = if nt > 1 { BATCHED } else { 0 };
        // Stateless ops process all rows together. Stateful ops see one contiguous sequence per dispatch.
        let spans = lanes.is_empty().then(|| (self.primary_lane(params), 0, nt)).into_iter()
            .chain(lanes.iter().copied().enumerate().map(|(row, lane)| (lane, row, 1)));
        if !tail {
            if let Some(pl) = &l.ple {
                r.cmd().wait_host(&self.ple_ev);
                self.mv(r, nt, "ple_kv", PLAIN, &pl.kv, io + (256 + 4 * D * self.rows) as u64, s.proj, [0; 4], [0, 0]);
                for (lane, row, count) in spans.clone() {
                    let proj = s.proj + (row * 5 * D * 4) as u64;
                    let res = s.res + (row * HC * D * 4) as u64;
                    let ring = self.ple_ring.wrapping_add(lane.state_offset);
                    let push = Push::new().u64(proj).u64(res).u64(pl.gk).u64(pl.gq).u64(pl.gc).u64(pl.conv).u64(ring).u64(lane.params);
                    let push = push.u64(0).u64(0).f32(eps).u32(0);
                    for offset in (0..count).step_by(3) {
                        let group = (count - offset).min(3);
                        r.go("ple", &p.ple, [HC as u32, group as u32, 1], push.clone().u32(offset as u32), group + offset < count || row + count == nt);
                    }
                }
                self.ablate(r, s.res, nt);
            }
            self.hc_mix(r, nt, &l.ahc);
            let inject = s.lo + 256 * 4;
            match &l.mix {
                MixA::Delta { proj, conv, dt, a, norm, out, ring, state, ck } => {
                    self.mv(r, nt, "delta_proj", PLAIN | bat, proj, s.x, s.proj, [0; 4], [0, 0]);
                    if lanes.len() > 1 {
                        let mask = lanes.iter().fold(0u32, |mask, lane| mask | (1 << lane.index));
                        let push = Push::new().u64(s.proj).u64(*conv).u64(*ring).u64(*dt).u64(*a)
                            .u64(*norm).u64(*state).u64(s.mixo).u64(params).u64(*ck)
                            .f32(eps).u32(1).u64(self.decode_lanes).u32(mask);
                        r.go("delta", p.batch_delta.as_ref().expect("batch delta pipeline"), [32, n32, 1], push, true);
                    } else {
                        for (lane, row, count) in spans {
                            let proj = s.proj + (row * 12352 * 4) as u64;
                            let mixo = s.mixo + (row * 4096 * 4) as u64;
                            let push = Push::new().u64(proj).u64(*conv).u64(ring.wrapping_add(lane.state_offset)).u64(*dt).u64(*a)
                                .u64(*norm).u64(state.wrapping_add(lane.state_offset)).u64(mixo).u64(lane.params);
                            r.go("delta", &p.delta, [32, 1, 1], push.u64(ck.wrapping_add(lane.state_offset)).f32(eps).u32(count as u32).u64(0).u32(0), row + count == nt);
                        }
                    }
                    if state_only {
                        return;
                    }
                    self.mv(r, nt, "delta_out", COMBINE | bat, out, s.mixo, 0, [s.res, inject, self.zeros, self.one], [0, 0]);
                    self.ablate(r, s.res, nt);
                }
                MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                    self.mv(r, nt, "attn_proj", PLAIN | bat, proj, s.x, s.proj, [0; 4], [12352, 0]);
                    let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                    // Record each stage for all active rows before its consumers.
                    let mut stages: [_; 5] = std::array::from_fn(|_| Vec::new());
                    let batch_indexer = lanes.len() > 1 && self.max_ctx <= 1048576;
                    if batch_indexer {
                        let mask = lanes.iter().fold(0u32, |mask, lane| mask | (1 << lane.index));
                        let push = Push::new().u64(s.iqr).u64(*pooled).u64(s.scores).u64(self.decode_lanes)
                            .u32(top).u32(0).u32(stride).u32(self.pg).u32(mask).u32(self.kvf);
                        stages[2].push(([stride.div_ceil(256), 1, n32], push));
                        let push = Push::new().u64(s.scores).u64(s.sel).u64(self.decode_lanes).u32(top).u32(0).u32(stride).u32(mask);
                        stages[3].push(([1, 1, n32], push));
                    }
                    for (lane, row, count) in spans {
                        let n = count as u32;
                        let offset = |addr: u64, width: usize| addr + (4 * row * width) as u64;
                        let proj = offset(s.proj, 12352);
                        let qr = offset(s.qr, 4096);
                        let iqr = offset(s.iqr, 512);
                        let part = offset(s.part, 16 * SPLITS * 258);
                        let scores = offset(s.scores, stride as usize);
                        let sel = offset(s.sel, top as usize);
                        let kc = kc.wrapping_add(lane.kv_offset);
                        let vc = vc.wrapping_add(lane.kv_offset);
                        let pooled = pooled.wrapping_add(lane.kv_offset);
                        let ikc = ikc.wrapping_add(lane.state_offset);
                        let params = lane.params;
                        let push = Push::new().u64(proj).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(qr).u64(kc).u64(vc).u64(iqr);
                        let push = push.u64(ikc).u64(pooled).u64(params).u64(lane.rpos).f32(eps).f32(ts);
                        if count == 1 {
                            stages[0].push(([23, 1, 1], push.u32(0).u32(self.pg).u32(self.kvf)));
                        } else {
                            // Pooling may need a raw key written by another workgroup.
                            stages[0].push(([23, n, 1], push.clone().u32(1).u32(self.pg).u32(self.kvf)));
                            stages[1].push(([1, n, 1], push.u32(2).u32(self.pg).u32(self.kvf)));
                        }
                        if state_only {
                            continue;
                        }
                        if !batch_indexer {
                            let push = Push::new().u64(iqr).u64(pooled).u64(scores).u64(params).u32(top).u32(0).u32(stride).u32(self.pg).u32(0).u32(self.kvf);
                            stages[2].push(([stride.div_ceil(SCORE_KEYS), 1, 1], push));
                            let push = Push::new().u64(scores).u64(sel).u64(params).u32(top).u32(0).u32(stride).u32(0);
                            stages[3].push(([n, 1, 1], push));
                        }
                        let push = Push::new().u64(qr).u64(kc).u64(vc).u64(sel).u64(part).u64(params).u32(top).u32(SPLITS as u32).u32(self.pg).u32(self.kvf);
                        stages[4].push(([16 / ATTN_GROUP, SPLITS as u32, n], push));
                    }
                    let batched = lanes.len() > 1;
                    let score = if batch_indexer {
                        p.batch_score.as_ref().expect("batch scoring pipeline")
                    } else {
                        &p.decode_score[if batched { 0 } else { nt - 1 }]
                    };
                    let select = if batch_indexer {
                        p.batch_select.as_ref().expect("batch selection pipeline")
                    } else if self.max_ctx <= 1048576 {
                        &p.pselect
                    } else {
                        &p.select
                    };
                    for ((label, pipeline), dispatches) in [
                        ("attn_prep", &p.attn_prep),
                        ("attn_prep", &p.attn_prep),
                        ("qsa_score", score),
                        ("qsa_select", select),
                        ("attn", &p.attn),
                    ].into_iter().zip(stages) {
                        let last = dispatches.len().saturating_sub(1);
                        for (i, (groups, push)) in dispatches.into_iter().enumerate() {
                            r.go(label, pipeline, groups, push, i == last);
                        }
                    }
                    // A lookup proposal only needs the MTP block's K/V and pooled keys for future drafts.
                    if state_only {
                        return;
                    }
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
        // the event wait makes the host's ring and table writes visible (vkprobe --poll checks both directions).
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
        gu(l.gu_ty, if nt % 2 == 0 { 3 } else { 0 }, s.ids, l.table, s.act, l.up_off, 8, true);
        let push = Push::new().u64(s.act).u64(s.ids).u64(s.wts).u64(l.table).u64(s.res).u32(0).u32(l.down_off).u32(ff as u32).u32(D as u32).u32(8).u32(DROWS);
        let push = push.u64(s.lo + 256 * 4).u64(s.moe).u32((HC * (self.cfg.hc_rank + 4)) as u32).u64(p.grid.addr);
        r.go("moe_down", &p.moe[&(l.d_ty, 1)], [(D / (MOE_WG / WAVE_SIZE as usize) / DROWS as usize) as u32, n32, 1], push, true);
        self.ablate(r, s.res, nt);
        if let Some(dbg) = dbg {
            let row_bytes = (HC * D * 4) as u64;
            if !lanes.is_empty() {
                for row in 0..nt {
                    copy(r, s.res + row as u64 * row_bytes, dbg + (row * self.n_trunk) as u64 * row_bytes, HC * D, row + 1 == nt);
                }
            } else {
                copy(r, s.res + (nt - 1) as u64 * row_bytes, dbg, HC * D, true);
            }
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
        lane: DecodeLane,
        output: bool,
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
            self.chunk_layer(&r, l, Some(li), ps, tn, pos0, pio, group, lane, &gates)?;
        }
        // logits of the last token, through the decode kernels
        if let Some((h, out)) = self.head.as_ref().filter(|_| output) {
            copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, self.s.res, HC * D, true);
            self.hc_mix(&r, 1, h);
            self.mv(&r, 1, "output", PLAIN, out, self.s.x, self.logits, [0; 4], [0, 0]);
        }
        // the MTP block's rows: token t with the trunk's streams of t - 1 (of the previous chunk's last token, in
        // s.h, for t = 0)
        if let Some(m) = &self.mtp {
            bat("mtp_in", MTP_IN, [4 * t32, 1, 1], [pio + 256, ps.big, self.s.h, m.norms, ps.res]);
            copy(&r, ps.res + ((tn - 1) * HC * D * 4) as u64, self.s.h, HC * D, true);
            gemm_rows(&r, "gemm eh_proj", &m.eh, ps.big, ps.res, D, 0, 4 * tn);
            self.ablate(&r, ps.res, tn);
            self.chunk_layer(&r, &self.layers[self.n_trunk], None, ps, tn, pos0, pio, group, lane, &gates)?;
        }
        r.cmd().host_barrier().end()?;
        Ok((r.labels.take(), r.cur.get() + 1, gates.into_inner()))
    }

    /// Prefill: a trunk layer over the chunk's residual streams, or the MTP layer
    /// (`li == None`) only through its state updates. No later layer consumes its output. A cold layer ends the
    /// command buffer before its routed experts and appends the next one's index to `gates`.
    #[allow(clippy::too_many_arguments)]
    fn chunk_layer(&self, r: &Rec<'_, Pipes>, l: &LayerA, li: Option<usize>, ps: &PScratch, tn: usize, pos0: usize, pio: u64, group: usize, lane: DecodeLane, gates: &std::cell::RefCell<Vec<usize>>) -> Result<()> {
        let (p, eps, t32) = (r.p, self.cfg.eps, tn as u32);
        let top = self.cfg.idx_top_k / self.cfg.kpool;
        let params = pio;
        let ple_ring = self.ple_ring.wrapping_add(lane.state_offset);
        let bat = |label: &str, mode: usize, groups: [u32; 3], a: [u64; 5]| {
            let push = Push::new().u64(a[0]).u64(a[1]).u64(a[2]).u64(a[3]).u64(a[4]).f32(eps);
            r.go(label, &p.bat[mode], groups, push, true);
        };
        let big = ps.big;
        let f = |n: usize| 4 * (n * tn) as u64; // byte offset of n floats per token
        if let Some(pl) = &l.ple {
            let (kv, nb) = (big, big + f(10240));
            gemm(r, "gemm ple_kv", &pl.kv, ps.e16, kv, 10240, 0);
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
        self.hc_mix_chunk(r, &l.ahc, ps, tn);
        match &l.mix {
            MixA::Delta { proj, conv, dt, a, norm, out, ring, state, .. } => {
                let (dq, o) = (big + f(12352), big + f(12352 + 8256));
                gemm(r, "gemm delta_proj", proj, ps.x16, big, 12352, 0);
                let push = Push::new().u64(big).u64(*conv).u64(ring.wrapping_add(lane.state_offset)).u64(*dt).u64(*a).u64(dq).u64(params).f32(eps);
                r.go("delta_prep", &p.delta_prep, [64, t32, 1], push, true);
                // the conv ring of decode: the chunk's last 4 rows of q, k, v
                for t in tn.saturating_sub(4)..tn {
                    copy(r, big + (t * 12352 * 4) as u64, ring.wrapping_add(lane.state_offset) + (((pos0 + t) % 8) * 8192 * 4) as u64, 8192, false);
                }
                // Four groups per value head, 32 columns per group.
                r.go("delta_scan", &p.delta_scan, [32 * 4, 1, 1], Push::new().u64(dq).u64(state.wrapping_add(lane.state_offset)).u64(o).u32(t32), true);
                if li.is_none() {
                    return Ok(()); // As in draft_history, the recurrent state is all we need.
                }
                bat("gnorm", GNORM, [16, t32, 1], [o, ps.m16, 0, *norm, big]);
                gemm(r, "gemm delta_out", out, ps.m16, ps.y, D, 0);
            }
            MixA::Attn { proj, qn, kn, iqn, ikn, o, kc, vc, ikc, pooled } => {
                let (qr, part) = (big + f(12352), big + f(12352 + 4096));
                gemm(r, "gemm attn_proj", proj, ps.x16, big, 12352, 0);
                let ts = self.cfg.rope_base.powf(-2.0 / self.cfg.n_rot as f32);
                let push = Push::new().u64(big).u64(*qn).u64(*kn).u64(*iqn).u64(*ikn).u64(qr).u64(kc.wrapping_add(lane.kv_offset)).u64(vc.wrapping_add(lane.kv_offset)).u64(ps.iqr);
                let push = push.u64(ikc.wrapping_add(lane.state_offset)).u64(pooled.wrapping_add(lane.kv_offset)).u64(params).u64(lane.rpos).f32(eps).f32(ts);
                r.go("attn_prep", &p.attn_prep, [23, t32, 1], push.clone().u32(1).u32(self.pg).u32(self.kvf), true);
                r.go("attn_prep", &p.attn_prep, [1, t32, 1], push.u32(2).u32(self.pg).u32(self.kvf), true);
                if li.is_none() {
                    // The next draft consumes this layer's K, V, raw and pooled index
                    // keys, all of which are now complete. The logits and the streams
                    // in s.h were produced by the trunk before entering this layer.
                    return Ok(());
                }
                // QSA: only tokens that see more than `top` complete blocks select
                let first = (4 * top + 3).saturating_sub(pos0).min(tn);
                let stride = self.max_ctx / 4;
                for t0 in (first..tn).step_by(group) {
                    let g = group.min(tn - t0) as u32;
                    let push = Push::new().u64(ps.iqr).u64(pooled.wrapping_add(lane.kv_offset)).u64(ps.scores).u64(params).u32(t0 as u32).u32(g).u32(stride as u32).u32(self.pg).u32(self.kvf);
                    r.go("qsa_score", &p.iscore, [stride.div_ceil(256) as u32, g.div_ceil(32), 1], push, true);
                    let push = Push::new().u64(ps.scores).u64(ps.sel).u64(params).u32(top as u32).u32(t0 as u32).u32(stride as u32).u32(0);
                    r.go("qsa_select", &p.pselect, [g, 1, 1], push, true);
                }
                let push = Push::new().u64(qr).u64(kc.wrapping_add(lane.kv_offset)).u64(vc.wrapping_add(lane.kv_offset)).u64(ps.sel).u64(part).u64(params).u32(top as u32).u32(1).u32(self.pg).u32(self.kvf);
                r.go("attn", &p.pattn, [2, 1, t32], push, true);
                let push = Push::new().u64(part).u64(big).u64(ps.m16).u32(1).u32(1).u32(self.kvf);
                r.go("attn_merge", &p.attn_merge, [16, t32, 1], push, true);
                gemm(r, "gemm attn_out", o, ps.m16, ps.y, D, 0);
            }
        }
        bat("combine", COMBINE_B, [(D / 256) as u32, t32, 1], [ps.y, ps.res, ps.lo, 0, 0]);
        self.ablate(r, ps.res, tn);
        self.hc_mix_chunk(r, &l.fhc, ps, tn);
        // MoE: router, top 8, grouping by expert, gate/up (routed by tile list, shared on all rows), down
        gemm(r, "gemm router", &l.router, ps.x16, ps.rl, 257, 0);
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
        gemm(r, "gemm shared_down", &l.sh_down, ps.sact16, ps.y, D, 0);
        bat("combine", COMBINE_B, [(D / 256) as u32, t32, 1], [ps.y, ps.res, ps.lo, ps.wts, big]);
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
            let w = w + (s * gpu_row_bytes(ty_of(ty), kl)) as u64; // kl columns are whole blocks in every format
            let push = Push::new().u64(ps.xn16 + (2 * s * kl) as u64).u64(w).u64(ps.lo + (4 * s * tn * 260) as u64).u64(0).u64(0).u64(0);
            let push = push.u32(tn as u32).u32(n as u32).u32(k as u32).u32(0).u32(260).u32(0).u32(kl as u32).u64(r.p.grid.addr);
            let kernel = r.p.hc_gemm_q8.as_ref().filter(|_| ty_of(ty) == GgmlType::Q8_0).unwrap_or(&r.p.gemm[&ty]);
            r.go("gemm hc_down", kernel, [n.div_ceil(64) as u32, tn.div_ceil(256) as u32, 1], push, s + 1 == HC_KS);
        }
        bat("hc_lo", HC_LO, [ps.lo, ps.l16, HC_KS as u64, (tn * 260) as u64, 0]);
        gemm(r, "gemm hc_up", &h.up, ps.l16, ps.big, HC * D, 0);
        bat("hc_mix", HC_MIXB, [ps.res, ps.x16, ps.rinv, h.norm, ps.big]);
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
        // Two-row HC down products reuse their normalized tile. Two-row Q8_0 projections use a whole wave (32
        // lanes a row); the other formats, and the large output head, keep eight (their decode is dearer per
        // byte, and more rows in flight hide it: GSQ's mixed K/IQ quants verify 0.6 ms a step faster).
        let bat = sg == 32 && ((mode & BATCHED != 0 && nt > 1 && lin.k % 2048 == 0)
            || (mode == HC_DOWN && nt == 2 && D == 2048));
        let mode = mode & !BATCHED;
        assert!(mode == PLAIN || lin.parts.len() == 1, "{label}: only plain products take mixed formats");
        let ks = match mode {
            HC_DOWN => D,
            HC_UP => 256,
            _ => lin.k,
        };
        let lds = match mode {
            _ if bat => 2176 * nt as u32,
            HC_DOWN => 2176 * nt as u32,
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
/// rounded to f16 on the way, as in prefill).
pub fn gemm_test(t: &Tensor, r0: usize, n: usize, x: &[f32]) -> Result<Vec<f32>> {
    let ctx = Arc::new(Context::new(false)?);
    let p = pipelines(&ctx, false, KV_F16)?;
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
