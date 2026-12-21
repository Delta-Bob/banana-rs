//! Muse Glimmer 1.5 (`muse-glimmer`) text engine on the GPU.
//!
//! Dense 52-layer GQA transformer. Weights stay in their GGUF Q4_K format in one device buffer (token embeddings
//! stay on the host and are dequantized per token); linears use `q4_mv` / `muse_mv` (decode) and
//! the int8 `muse_gemm` (prefill). The 39 local layers keep a 2048-position ring KV cache, the 13 global
//! layers a full-context cache; K/V may be f16, q8 (per-32 f32 scale) or q4 (per-32 f16 scale/offset).
//! The math is `cpu_ref::muse`'s.

pub mod vision;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use model::ggml::{GgmlType, row};
use model::gguf::Tensor;
use model::muse::{POST_NORM_EPS, Weights};
use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push, SparseBuffer};

const D: usize = 6656;
const NHEAD: usize = 32;
const NKV: usize = 2;
const HD: usize = 128;
const HQ: usize = NHEAD * HD; // 4096
const NFF: usize = 19968;
const NQKV: usize = HQ + 2 * NKV * HD + HQ; // 8704: q | k | v | gate
const N_GU: usize = 2 * NFF; // 39936
const WAVE: u32 = 32;
/// Granularity in which a global layer's KV cache takes VRAM. What does not fit goes to system RAM, page by page.
const KV_PAGE: u64 = 8 << 20;
/// Key-range splits of prefill attention in global layers: 2 KV heads x 64 token blocks x 3 is a multiple of ~7 x 56 CUs.
const SPLITS: usize = 3;

const KV_F16: u32 = 0;
const KV_Q8: u32 = 1;
const KV_Q4: u32 = 2;

fn head_bytes(fmt: u32) -> usize {
    match fmt {
        KV_F16 => 256,
        KV_Q8 => 144,
        _ => 80,
    }
}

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
        GgmlType::Q4_1 => 14,
        GgmlType::IQ4NL => bail!("IQ4_NL matrices are not supported on the GPU"),
    })
}

#[derive(Clone)]
struct Lin {
    k: usize,
    /// (type id, device address, rows, first output row)
    parts: Vec<(u32, u64, usize, usize)>,
    rows: usize,
}

impl Lin {
    fn single(pk: &mut Packer2, t: &Tensor) -> Result<Self> {
        let k = t.cols();
        let off = pk.tensor(t)?;
        Ok(Self { k, parts: vec![(ty_id(t.ty)?, off, t.rows(), 0)], rows: t.rows() })
    }
    fn concat(pk: &mut Packer2, k: usize, ts: &[&Tensor]) -> Result<Self> {
        let mut rows = 0usize;
        let mut end = 0u64;
        let mut first = None;
        for t in ts {
            ensure!(t.cols() == k, "Lin concat column mismatch");
            let off = pk.tensor(t)?;
            let ty = ty_id(t.ty)?;
            if rows == 0 {
                first = Some((ty, off));
            } else {
                ensure!(first.unwrap().0 == ty && off == end, "Lin parts not contiguous");
            }
            rows += t.rows();
            end = off + (t.ty.row_bytes(k) * t.rows()) as u64;
        }
        Ok(Self { k, parts: vec![(first.unwrap().0, first.unwrap().1, rows, 0)], rows })
    }
    fn rebase(&mut self, base: u64) {
        for p in &mut self.parts {
            p.1 += base;
        }
    }
}

struct Packer2 {
    off: u64,
    chunks: Vec<(u64, *const u8, usize)>,
}
unsafe impl Send for Packer2 {}
unsafe impl Sync for Packer2 {}

impl Packer2 {
    fn new() -> Self {
        Self { off: 0, chunks: Vec::new() }
    }
    fn tensor(&mut self, t: &Tensor) -> Result<u64> {
        ensure!(t.ty == GgmlType::Q4K, "Muse text weights must be Q4_K (got {:?})", t.ty);
        let off = self.off;
        self.chunks.push((off, t.data.as_ptr(), t.data.len()));
        self.off = (off + t.data.len() as u64).next_multiple_of(256);
        Ok(off)
    }
    fn f32s(&mut self, v: &[f32]) -> u64 {
        let off = self.off;
        let bytes = std::mem::size_of_val(v);
        self.chunks.push((off, v.as_ptr() as *const u8, bytes));
        self.off = (off + bytes as u64).next_multiple_of(256);
        off
    }
}

struct LayerA {
    attn_norm: u64,
    attn_post_norm: u64,
    ffn_norm: u64,
    ffn_post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: Lin,
    o: Lin,
    gateup: Lin,
    down: Lin,
    local: bool,
    kv_base: u64,
}

struct Pipes {
    mv: HashMap<u32, Arc<Pipeline>>,
    mv_o: Pipeline,
    gemm: HashMap<u32, Arc<Pipeline>>,
    embed: Pipeline,
    norm: Pipeline,
    act: Pipeline,
    rope_kv: Pipeline,
    attn_dec: Pipeline,
    fattn: Pipeline,
    fattn_merge: Pipeline,
    attn_merge: Pipeline,
    kv_copy: Pipeline,
    copy: Pipeline,
    vit: Pipeline,
    vit_attn: Pipeline,
}

fn p_opts(spec: Vec<u32>) -> PipelineOptions {
    PipelineOptions { spec, subgroup_size: Some(WAVE) }
}

fn build_pipes(ctx: &Arc<Context>, tys: &[u32]) -> Result<Pipes> {
    let plain = || p_opts(Vec::new());
    let mut mv = HashMap::new();
    let mut gemm = HashMap::new();
    for &ty in tys {
        mv.insert(ty, Arc::new(Pipeline::new(ctx, "q4_mv", shaders::Q4_MV, &p_opts(vec![ty, 0, 1, 64, 0, 0, 0, WAVE]))?));
        let gemm_spv = if ty == 4 { shaders::MUSE_GEMM } else { shaders::Q4_GEMM_DENSE };
        gemm.insert(ty, Arc::new(Pipeline::new(ctx, "muse_gemm", gemm_spv, &p_opts(vec![ty, 0, 0, 0, 0, 0, 0, WAVE]))?));
    }
    Ok(Pipes {
        mv,
        mv_o: Pipeline::new(ctx, "muse_mv", shaders::MUSE_MV, &p_opts(Vec::new()))?,
        gemm,
        embed: Pipeline::new(ctx, "muse_embed", shaders::MUSE_EMBED, &plain())?,
        norm: Pipeline::new(ctx, "muse_norm", shaders::MUSE_NORM, &plain())?,
        act: Pipeline::new(ctx, "muse_act", shaders::MUSE_ACT, &plain())?,
        rope_kv: Pipeline::new(ctx, "muse_rope_kv", shaders::MUSE_ROPE_KV, &plain())?,
        attn_dec: Pipeline::new(ctx, "muse_attn_dec", shaders::MUSE_ATTN_DEC, &plain())?,
        fattn: Pipeline::new(ctx, "muse_fattn", shaders::MUSE_FATTN, &plain())?,
        fattn_merge: Pipeline::new(ctx, "muse_fattn_merge", shaders::MUSE_FATTN_MERGE, &plain())?,
        attn_merge: Pipeline::new(ctx, "muse_attn_merge", shaders::MUSE_ATTN_MERGE, &plain())?,
        kv_copy: Pipeline::new(ctx, "muse_kv_copy", shaders::MUSE_KV_COPY, &plain())?,
        copy: Pipeline::new(ctx, "copy", shaders::COPY, &plain())?,
        vit: Pipeline::new(ctx, "muse_vit", shaders::MUSE_VIT, &plain())?,
        vit_attn: Pipeline::new(ctx, "muse_vit_attn", shaders::MUSE_VIT_ATTN, &plain())?,
    })
}

/// Scratch addresses inside one device buffer.
struct Scratch {
    x: u64,        // f32 [chunk][D]
    a8: u64,       // int8 [mp][D or HQ], the GEMM input
    as8: u64,      // f32 [D / 256][mp], its scales
    ff: u64,       // int8 [mp][NFF], the FFN down input
    ffs: u64,      // f32 [NFF / 256][mp], its scales
    y: u64,        // gate_up (f16), or f32: qkv and the attention partials
    kv_tmp: u64,   // quantized staging positions [chunk]
    final_norm: u64, // f32 [D]
    // decode f32 slices carved from the same buffer
    dec_x: u64,
    dec_xn: u64,
    dec_qkv: u64,
    dec_gated: u64,
    dec_o: u64,
    dec_gu: u64,
    dec_h: u64,
    dec_final: u64,
}

/// `y` holds the qkv rows, `SPLITS` attention partials and their (max, sum), or the gate_up rows (f16).
fn y_bytes(mp: usize) -> usize {
    (mp * NQKV * 4 + SPLITS * mp * (HQ + 2 * NHEAD) * 4 + 1024).max(mp * N_GU * 2)
}

impl Scratch {
    fn new(base: u64, chunk: usize, fmt: u32) -> (Self, u64) {
        let mut off = 0u64;
        let mut al = |bytes: u64| {
            let a = off;
            off = (off + bytes).next_multiple_of(256);
            a
        };
        let mp = chunk.next_multiple_of(256);
        let x = al((chunk * D * 4) as u64);
        let a8 = al((mp * D) as u64);
        let as8 = al((mp * D / 256 * 4) as u64);
        let ff = al((mp * NFF) as u64);
        let ffs = al((mp * NFF / 256 * 4) as u64);
        let y = al(y_bytes(mp) as u64);
        let kv_tmp = al((chunk * 4 * head_bytes(fmt)) as u64);
        let final_norm = al((D * 4) as u64);
        // decode slices reuse y where safe (never concurrent with prefill scratch use)
        let dec_gu = al((N_GU * 4) as u64);
        let dec_h = al((NFF * 4) as u64);
        let dec_qkv = al((NQKV * 4) as u64);
        let dec_gated = al((HQ * 4) as u64);
        let dec_o = al((D * 4) as u64);
        let dec_xn = al((D * 4) as u64);
        let s = Self {
            x: base + x,
            a8: base + a8,
            as8: base + as8,
            ff: base + ff,
            ffs: base + ffs,
            y: base + y,
            kv_tmp: base + kv_tmp,
            final_norm: base + final_norm,
            dec_x: base + x,
            dec_xn: base + dec_xn,
            dec_qkv: base + dec_qkv,
            dec_gated: base + dec_gated,
            dec_o: base + dec_o,
            dec_gu: base + dec_gu,
            dec_h: base + dec_h,
            dec_final: base + final_norm,
        };
        (s, off)
    }
}

struct Image {
    start: usize,
    nx: usize,
    ny: usize,
    emb: Vec<f32>,
}


pub struct Engine {
    ctx: Arc<Context>,
    w: Weights,
    _weights: Buffer,
    /// The local layers' KV rings, and a cache per global layer whose memory grows with the context.
    kv: Buffer,
    kv_global: Vec<SparseBuffer>,
    /// Prompt-cache snapshot (in host memory): a copy of the local layers' KV rings.
    snap: Buffer,
    snap_at: Option<usize>,
    /// Grows to `vision::SCRATCH_BYTES` with the first image.
    scratch: SparseBuffer,
    embed_host: Buffer,
    logits: Buffer,
    cmd: Cmd,
    p: Pipes,
    s: Scratch,
    layers: Vec<LayerA>,
    head: Lin,
    output_norm: u64,
    vocab: usize,
    pub n_layers: usize,
    max_ctx: usize,
    pos: usize,
    tokens: Vec<u32>,
    kv_fmt: u32,
    stride: usize,
    pub chunk: usize,
    pub vocab_size: usize,
    last_nt: usize,
    images: Vec<Image>,
    scratch_base: u64,
}

impl Engine {
    pub fn load_with(path: impl AsRef<Path>, max_ctx: usize, _spec: bool, kv: &str) -> Result<Self> {
        ensure!(max_ctx >= 1, "context must be positive");
        let kv_fmt = match kv {
            "f16" => KV_F16,
            "q8" => KV_Q8,
            "q4r" | "q4r16" | "q4" => KV_Q4,
            v => bail!("KV format {v}: use f16, q8 or q4r"),
        };
        let w = Weights::load(path)?;
        let c = w.cfg.clone();
        ensure!(c.n_embd == D && c.n_layer == 52 && c.n_head == NHEAD && c.n_head_kv == NKV && c.head_dim == HD, "unexpected Muse Glimmer shape");
        ensure!(c.n_ff == NFF && c.n_rot == HD, "unexpected Muse Glimmer FFN/RoPE shape");
        let ctx = Arc::new(Context::new(false)?);

        // Pack all text weights except token_embd (kept on host) into VRAM.
        let mut pk = Packer2::new();
        let mut layers_rel = Vec::new();
        let mut tys = Vec::new();
        for (i, l) in w.layers.iter().enumerate() {
            let attn_norm = pk.f32s(&l.attn_norm);
            let attn_post_norm = pk.f32s(&l.attn_post_norm);
            let ffn_norm = pk.f32s(&l.ffn_norm);
            let ffn_post_norm = pk.f32s(&l.ffn_post_norm);
            let q_norm = pk.f32s(&l.attn_q_norm);
            let k_norm = pk.f32s(&l.attn_k_norm);
            let qkv = Lin::concat(&mut pk, D, &[&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate])
                .with_context(|| format!("layer {i} qkv"))?;
            let o = Lin::single(&mut pk, &l.attn_o)?;
            let gateup = Lin::concat(&mut pk, D, &[&l.ffn_gate, &l.ffn_up])?;
            let down = Lin::single(&mut pk, &l.ffn_down)?;
            for p in qkv.parts.iter().chain(&o.parts).chain(&gateup.parts).chain(&down.parts) {
                if !tys.contains(&p.0) {
                    tys.push(p.0);
                }
            }
            layers_rel.push(LayerA { attn_norm, attn_post_norm, ffn_norm, ffn_post_norm, q_norm, k_norm, qkv, o, gateup, down, local: c.local[i], kv_base: 0 });
        }
        let output_norm = pk.f32s(&w.output_norm);
        let head = Lin::single(&mut pk, &w.output)?;
        if !tys.contains(&head.parts[0].0) {
            tys.push(head.parts[0].0);
        }
        // vision encoder reuses q4_gemm_dense for F32 patch / BF16 adapter / Q8_0 / Q4_1 vision weights
        for ty in [GgmlType::F32, GgmlType::BF16, GgmlType::Q8_0, GgmlType::Q4_1] {
            let id = ty_id(ty)?;
            if !tys.contains(&id) {
                tys.push(id);
            }
        }
        let total = pk.off;
        ensure!(total < (16u64 << 30), "Muse weights unexpectedly large");

        let weights_buf = Buffer::new(&ctx, total, Mem::Device)?;
        let base = weights_buf.addr;
        // upload in 128 MiB chunks through a host staging buffer
        const STAGE: usize = 128 << 20;
        let stage = Buffer::new(&ctx, STAGE as u64, Mem::Upload)?;
        let up = Cmd::new(&ctx)?;
        for &(off, ptr, len) in &pk.chunks {
            let src = unsafe { std::slice::from_raw_parts(ptr, len) };
            for (k, part) in src.chunks(STAGE).enumerate() {
                let dst_off = off + (k * STAGE) as u64;
                stage.write(0, part);
                up.begin(false)?;
                up.copy(&stage, 0, &weights_buf, dst_off, part.len() as u64);
                up.end()?;
                up.submit_wait()?;
            }
        }
        drop(stage);
        drop(pk);
        // make transfer writes visible to shaders
        up.begin(false)?;
        up.transfer_barrier().end()?;
        up.submit_wait()?;

        let mut layers = layers_rel;
        for l in &mut layers {
            l.attn_norm += base;
            l.attn_post_norm += base;
            l.ffn_norm += base;
            l.ffn_post_norm += base;
            l.q_norm += base;
            l.k_norm += base;
            l.qkv.rebase(base);
            l.o.rebase(base);
            l.gateup.rebase(base);
            l.down.rebase(base);
        }
        let mut head = head;
        head.rebase(base);
        let output_norm = output_norm + base;

        // KV cache: per local layer a `window` ring, per global layer `max_ctx` positions.
        let stride = 4 * head_bytes(kv_fmt);
        let n_local = layers.iter().filter(|l| l.local).count() as u64;
        let n_global = layers.len() as u64 - n_local;
        let local_bytes = n_local * c.sliding_window as u64 * stride as u64;
        let global_bytes = n_global * max_ctx as u64 * stride as u64;
        let kv_buf = Buffer::new(&ctx, local_bytes, Mem::Device)?;
        let snap = Buffer::new(&ctx, local_bytes, Mem::Readback)?;
        let kv_global = (0..n_global)
            .map(|_| SparseBuffer::new(&ctx, max_ctx as u64 * stride as u64, KV_PAGE))
            .collect::<Result<Vec<_>>>()?;
        let (mut li, mut gi) = (0, 0);
        for l in &mut layers {
            if l.local {
                l.kv_base = kv_buf.addr + li * c.sliding_window as u64 * stride as u64;
                li += 1;
            } else {
                l.kv_base = kv_global[gi].addr;
                gi += 1;
            }
        }

        // 1024 tokens per chunk amortizes per-layer submits and attention workgroups while fitting VRAM at 262k;
        // prefill submits a few layers at a time so no submission runs long enough to trip radv's ~2 s queue timeout.
        let chunk = std::env::var("MUSE_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        ensure!(chunk >= 2, "MUSE_CHUNK must be at least 2");
        let (s, text_scratch) = Scratch::new(0, chunk, kv_fmt);
        let scratch_bytes = text_scratch.max(vision::SCRATCH_BYTES as u64);
        let mut scratch_buf = SparseBuffer::new(&ctx, scratch_bytes, 2 << 20)?;
        scratch_buf.ensure_resident(text_scratch)?;
        let sb = scratch_buf.addr;
        let s = Scratch {
            x: s.x + sb,
            a8: s.a8 + sb,
            as8: s.as8 + sb,
            ff: s.ff + sb,
            ffs: s.ffs + sb,
            y: s.y + sb,
            kv_tmp: s.kv_tmp + sb,
            final_norm: s.final_norm + sb,
            dec_x: s.dec_x + sb,
            dec_xn: s.dec_xn + sb,
            dec_qkv: s.dec_qkv + sb,
            dec_gated: s.dec_gated + sb,
            dec_o: s.dec_o + sb,
            dec_gu: s.dec_gu + sb,
            dec_h: s.dec_h + sb,
            dec_final: s.dec_final + sb,
        };
        let embed_host = Buffer::new(&ctx, (4 * D * chunk) as u64, Mem::Upload)?;
        let vocab = w.output.rows();
        let logits = Buffer::new(&ctx, (4 * vocab) as u64, Mem::Readback)?;
        let p = build_pipes(&ctx, &tys)?;
        let cmd = Cmd::new(&ctx)?;

        eprintln!(
            "  muse      {} layers ({} local, {} global), {} KV, chunk {}, weights {:.2} GiB, KV {:.2} GiB",
            c.n_layer, n_local, n_global,
            match kv_fmt { KV_F16 => "f16", KV_Q8 => "q8", _ => "q4" },
            chunk, total as f64 / (1<<30) as f64, (local_bytes + global_bytes) as f64 / (1<<30) as f64,
        );
        let e = Self {
            ctx: ctx.clone(),
            w,
            _weights: weights_buf,
            kv: kv_buf,
            kv_global,
            snap,
            snap_at: None,
            scratch: scratch_buf,
            embed_host,
            logits,
            cmd,
            p,
            s,
            layers,
            head,
            output_norm,
            vocab,
            n_layers: c.n_layer,
            max_ctx,
            pos: 0,
            tokens: Vec::new(),
            kv_fmt,
            stride,
            chunk,
            vocab_size: vocab,
            last_nt: 1,
            images: Vec::new(),
            scratch_base: sb,
        };
        e.w.gguf.release_except(&[e.w.tok_embd.data]);
        Ok(e)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.snap_at = None;
        self.tokens.clear();
        self.images.clear();
        Ok(())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Snapshots the current position for the prompt cache. Global layers keep every position, so only the
    /// local layers' rings (which later tokens overwrite) need a copy; the snapshot holds while `pos` stays at or
    /// past it.
    pub fn save(&mut self) -> Result<()> {
        self.ring_copy(true)?;
        self.snap_at = Some(self.pos);
        Ok(())
    }

    pub fn saved(&self) -> Option<usize> {
        self.snap_at
    }

    /// Goes back to the last `save` (dropping the tokens and images after it).
    pub fn restore(&mut self) -> Result<()> {
        let at = self.snap_at.ok_or_else(|| anyhow::anyhow!("nothing saved"))?;
        self.ring_copy(false)?;
        self.pos = at;
        self.tokens.truncate(at);
        self.images.retain(|im| im.start < at);
        Ok(())
    }

    fn ring_copy(&self, save: bool) -> Result<()> {
        self.cmd.begin(false)?;
        if save {
            self.cmd.copy(&self.kv, 0, &self.snap, 0, self.snap.size);
        } else {
            self.cmd.copy(&self.snap, 0, &self.kv, 0, self.snap.size);
        }
        self.cmd.end()?;
        self.cmd.submit_wait()
    }

    pub fn room(&self) -> usize {
        self.max_ctx - self.pos
    }

    pub fn has_mtp(&self) -> bool {
        false
    }

    /// Drops the last `n` tokens. Past the local layers' window only `n <= 1` is possible: the dropped positions
    /// already overwrote ring slots that the window still needs.
    pub fn rewind(&mut self, n: usize) {
        assert!(
            n <= 1 || self.pos <= self.w.cfg.sliding_window,
            "Muse rewind of {n} tokens at position {} would corrupt the sliding-window KV ring", self.pos
        );
        if n > 0 {
            self.pos -= n;
            if self.snap_at.is_some_and(|at| at > self.pos) {
                self.snap_at = None;
            }
            self.tokens.truncate(self.pos);
            self.images.retain(|im| im.start + im.nx * im.ny <= self.pos);
        }
    }

    pub fn profile(&self, _prefill: bool) -> Result<Vec<(String, f64, usize)>> {
        Ok(Vec::new())
    }

    pub fn cache_hit_rate(&self) -> f64 {
        0.0
    }

    fn prepare_embeddings(&self, toks: &[u32], pos0: usize) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        assert!(!self.embed_host.ptr().is_null());
        let out = unsafe { std::slice::from_raw_parts_mut(self.embed_host.ptr() as *mut f32, toks.len() * D) };
        use rayon::prelude::*;
        out.par_chunks_mut(D).enumerate().for_each(|(i, row_out)| {
            let pos = pos0 + i;
            if let Some(im) = self.images.iter().find(|im| pos >= im.start && pos < im.start + im.nx * im.ny) {
                let off = (pos - im.start) * D;
                row_out.copy_from_slice(&im.emb[off..off + D]);
                return;
            }
            let tok = toks[i] as usize;
            row(&self.w.tok_embd, tok, row_out);
            let ss: f32 = row_out.iter().map(|v| v * v).sum();
            let r = (ss / D as f32 + self.w.cfg.eps).sqrt().recip();
            row_out.iter_mut().for_each(|v| *v *= r);
        });
        Ok(())
    }

    /// Stages raw Q4_K token embedding rows for the GPU embedding kernel (text-only chunks).
    fn prepare_embed_rows(&self, toks: &[u32]) -> Result<()> {
        for &t in toks {
            ensure!((t as usize) < self.vocab, "token {t} out of range");
        }
        let rb = self.w.tok_embd.ty.row_bytes(D);
        let n = toks.len() * rb;
        assert!(n <= self.embed_host.size as usize);
        let dst = unsafe { std::slice::from_raw_parts_mut(self.embed_host.ptr(), n) };
        let src = &self.w.tok_embd.data;
        for (i, &tok) in toks.iter().enumerate() {
            let o = tok as usize * rb;
            dst[i * rb..(i + 1) * rb].copy_from_slice(&src[o..o + rb]);
        }
        Ok(())
    }

    fn embed_gpu(&self, rows: usize, dst: u64) {
        let push = Push::new().u64(self.embed_host.addr).u64(dst).f32(self.w.cfg.eps);
        self.cmd.dispatch(&self.p.embed, [rows as u32, 1, 1], &push.0).barrier();
    }

    fn apply_logits(&self) {
        let ptr = self.logits.ptr() as *mut f32;
        assert!(!ptr.is_null());
        let out = unsafe { std::slice::from_raw_parts_mut(ptr, self.vocab) };
        let c = &self.w.cfg;
        use rayon::prelude::*;
        out.par_chunks_mut(8192).for_each(|p| p.iter_mut().for_each(|v| *v = c.softcap * ((*v * c.logit_scale) / c.softcap).tanh()));
    }

    fn norm(&self, mode: u32, rows: usize, padrows: usize, x: u64, y: u64, wpost: u64, wpre: u64, out16: u64, out32: u64, eps_post: f32, eps_pre: f32) {
        let push = Push::new()
            .u64(x).u64(y).u64(wpost).u64(wpre).u64(out16).u64(out32)
            .f32(eps_post).f32(eps_pre).u32(rows as u32).u32(padrows as u32).u32(mode).u32(0).u64(self.s.as8);
        let groups = match mode {
            2 => 1,
            4 => rows.max(1) as u32,
            _ => padrows.max(1) as u32,
        };
        self.cmd.dispatch(&self.p.norm, [groups, 1, 1], &push.0).barrier();
    }

    /// Decode: out f32 [NFF] = silu(gate) * up.
    fn act(&self, gate_up: u64, dst: u64) {
        let push = Push::new().u64(gate_up).u64(0).u64(dst).u32(1).u32(1).u32(3).u32(0);
        self.cmd.dispatch(&self.p.act, [NFF.div_ceil(256) as u32, 1, 1], &push.0).barrier();
    }

    fn rope_kv(&self, layer: &LayerA, qkv: u64, kv_dst: u64, pos0: usize, t: usize) {
        let push = Push::new()
            .u64(qkv).u64(layer.q_norm).u64(layer.k_norm).u64(kv_dst)
            .u32(pos0 as u32).u32(layer.local as u32).u32(self.kv_fmt)
            .f32(self.w.cfg.eps).f32(self.w.cfg.rope_base).u32(0);
        self.cmd.dispatch(&self.p.rope_kv, [t as u32, 1, 1], &push.0).barrier();
    }

    /// Prefill attention on the matrix units: a workgroup per (KV head, 16 tokens, split of the key range).
    fn attend_prefill(&self, layer: &LayerA, qkv: u64, out16: u64, kv_new: u64, pos0: usize, t: usize) {
        let mp = t.next_multiple_of(256);
        let qkv_bytes = (mp * NQKV * 4) as u64;
        let splits = if layer.local { 1 } else { SPLITS };
        let part_bytes = (splits * t * HQ * 4) as u64;
        let part = self.s.y + qkv_bytes;
        let part_ml = part + part_bytes.next_multiple_of(256);
        assert!(part_ml + (splits * t * 32 * 2 * 4) as u64 <= self.s.y + y_bytes(mp) as u64);
        let push = Push::new()
            .u64(qkv).u64(kv_new).u64(if layer.local { layer.kv_base } else { 0 })
            .u64(part).u64(part_ml)
            .u32(pos0 as u32).u32(layer.local as u32).u32(self.kv_fmt).u32(self.w.cfg.sliding_window as u32).u32(t as u32).u32(splits as u32);
        self.cmd.dispatch(&self.p.fattn, [NKV as u32, t.div_ceil(16) as u32, splits as u32], &push.0).barrier();
        let push = Push::new().u64(part).u64(part_ml).u64(qkv).u64(out16).u32(splits as u32).u32(t as u32).u32(mp as u32).u32(0).u64(self.s.as8);
        self.cmd.dispatch(&self.p.fattn_merge, [mp as u32, 1, 1], &push.0).barrier();
    }

    /// Decode attention (one token): split-K over the cached positions (`muse_attn_dec`), partials in the (idle
    /// during decode) prefill scratch `y`, then merged and gated into `dst`.
    fn attend_dec(&self, layer: &LayerA, qkv: u64, dst: u64, kv_new: u64, pos0: usize) {
        let window = self.w.cfg.sliding_window;
        let n = if layer.local { (pos0 + 1).min(window) } else { pos0 + 1 };
        // 6 waves per split, each with at least 2 tiles of 16 keys; at most a split per compute unit and KV head
        let splits = n.div_ceil(6 * 32).min(56) as u32;
        let push = Push::new()
            .u64(qkv).u64(self.s.y).u64(kv_new).u64(if layer.local { layer.kv_base } else { 0 })
            .u32(pos0 as u32).u32(layer.local as u32).u32(self.kv_fmt).u32(window as u32).u32(splits);
        self.cmd.dispatch(&self.p.attn_dec, [NKV as u32, splits, 1], &push.0).barrier();
        let push = Push::new().u64(self.s.y).u64(qkv).u64(dst).u32(splits);
        self.cmd.dispatch(&self.p.attn_merge, [4, 1, 1], &push.0).barrier();
    }

    fn commit_local(&self, layer: &LayerA, pos0: usize, t: usize) {
        let window = self.w.cfg.sliding_window;
        let npos = t.min(window);
        let start = pos0 + t - npos;
        let src = self.s.kv_tmp + ((t - npos) * self.stride) as u64;
        let push = Push::new()
            .u64(src).u64(layer.kv_base)
            .u32(npos as u32).u32(start as u32).u32(window as u32).u32(head_bytes(self.kv_fmt) as u32);
        self.cmd.dispatch(&self.p.kv_copy, [npos as u32, 1, 1], &push.0).barrier();
    }

    fn mv(&self, lin: &Lin, x: u64, y: u64) {
        if lin.k == 4096 && lin.parts.len() == 1 {
            let (ty, w, n, r0) = lin.parts[0];
            assert_eq!(ty, 4);
            let push = Push::new().u64(w).u64(x).u64(y + 4 * r0 as u64).u32(n as u32).u32(lin.k as u32);
            self.cmd.dispatch(&self.p.mv_o, [n.div_ceil(32) as u32, 1, 1], &push.0).barrier();
            return;
        }
        let ntask = lin.k / 64;
        let mut tpr = (WAVE as usize).min(ntask);
        while ntask % tpr != 0 {
            tpr >>= 1;
        }
        let per = 8 * (WAVE as usize / tpr);
        for &(ty, w, n, r0) in &lin.parts {
            let pl = &self.p.mv[&ty];
            let push = Push::new()
                .u64(w).u64(x).u64(y + 4 * r0 as u64).u64(0).u64(0).u64(0).u64(0)
                .u32(n as u32).u32(lin.k as u32).u32(D as u32).u32(0)
                .f32(self.w.cfg.eps).u32(0).u32(0).u32(lin.rows as u32);
            self.cmd.dispatch(pl, [n.div_ceil(per) as u32, 1, 1], &push.0);
        }
        self.cmd.barrier();
    }

    /// int8 input `a` [m_pad][k] with its scales, times `lin`, to `y` (f32, or f16 where `half`).
    fn gemm(&self, lin: &Lin, (a, scales): (u64, u64), y: u64, m_pad: usize, half: bool) {
        for &(ty, w, n, r0) in &lin.parts {
            let push = Push::new().u64(a).u64(scales).u64(w).u64(y + if half { 2 } else { 4 } * r0 as u64)
                .u32(n as u32).u32(lin.k as u32).u32(lin.rows as u32).u32(m_pad as u32).u32(half as u32);
            self.cmd.dispatch(&self.p.gemm[&ty], [n.div_ceil(128) as u32, (m_pad / 256) as u32, 1], &push.0);
        }
        self.cmd.barrier();
    }

    fn copy_f32(&self, src: u64, dst: u64, n: usize) {
        let push = Push::new().u64(src).u64(dst).u32(n as u32);
        self.cmd.dispatch(&self.p.copy, [n.div_ceil(256) as u32, 1, 1], &push.0).barrier();
    }

    fn run_prefill_chunk(&mut self, toks: &[u32], pos0: usize, logits: bool) -> Result<()> {
        let t = toks.len();
        let mp = t.next_multiple_of(256);
        let gpu_embed = self.images.is_empty() && self.w.tok_embd.ty == GgmlType::Q4K;
        if gpu_embed {
            self.prepare_embed_rows(toks)?;
        } else {
            self.prepare_embeddings(toks, pos0)?;
        }
        self.cmd.begin(false)?;
        self.cmd.host_write_barrier();
        if gpu_embed {
            self.embed_gpu(t, self.s.x);
        } else {
            self.copy_f32(self.embed_host.addr, self.s.x, t * D);
        }
        let c = self.w.cfg.clone();
        let sb = self.s.a8;
        let a8 = (sb, self.s.as8);
        let y = self.s.y;
        let x = self.s.x;
        let final_norm = self.s.final_norm;

        for li in 0..self.n_layers {
            let want_next = if li + 1 < self.n_layers { self.layers[li + 1].attn_norm } else { self.output_norm };
            if li == 0 {
                self.norm(0, t, mp, x, 0, 0, self.layers[0].attn_norm, sb, 0, 0.0, c.eps);
            }
            let layer = &self.layers[li];
            self.gemm(&layer.qkv, a8, y, mp, false);
            let kv_dst = if layer.local { self.s.kv_tmp } else { layer.kv_base + (pos0 * self.stride) as u64 };
            self.rope_kv(layer, y, kv_dst, pos0, t);
            self.attend_prefill(layer, y, sb, if layer.local { self.s.kv_tmp } else { layer.kv_base }, pos0, t);
            if layer.local {
                self.commit_local(layer, pos0, t);
            }
            self.gemm(&layer.o, a8, y, mp, false);
            self.norm(1, t, mp, x, y, layer.attn_post_norm, layer.ffn_norm, sb, x, POST_NORM_EPS, c.eps);
            self.gemm(&layer.gateup, a8, y, mp, true);
            let push = Push::new().u64(y).u64(self.s.ffs).u64(self.s.ff).u32(t as u32).u32(mp as u32).u32(1).u32(0);
            self.cmd.dispatch(&self.p.act, [(mp * NFF / 512) as u32, 1, 1], &push.0).barrier();
            self.gemm(&layer.down, (self.s.ff, self.s.ffs), y, mp, false);
            self.norm(1, t, mp, x, y, layer.ffn_post_norm, want_next, sb, x, POST_NORM_EPS, c.eps);
            // A few layers per submission: a whole chunk at long context could near radv's ~2 s queue timeout.
            if li % 8 == 7 {
                self.cmd.end()?;
                self.cmd.submit_wait()?;
                self.cmd.begin(false)?;
            }
        }
        if !logits {
            self.cmd.end()?;
            return self.cmd.submit_wait();
        }
        let last_row = x + ((t - 1) * D * 4) as u64;
        self.norm(2, 1, 1, last_row, 0, 0, self.output_norm, 0, final_norm, 0.0, c.eps);
        self.mv(&self.head, final_norm, self.logits.addr);
        self.cmd.host_barrier().end()?;
        self.cmd.submit_wait()?;
        Ok(())
    }

    fn run_decode_token(&mut self, tok: u32, pos0: usize) -> Result<()> {
        let gpu_embed = self.images.is_empty() && self.w.tok_embd.ty == GgmlType::Q4K;
        if gpu_embed {
            self.prepare_embed_rows(&[tok])?;
        } else {
            self.prepare_embeddings(&[tok], pos0)?;
        }
        self.cmd.begin(false)?;
        self.cmd.host_write_barrier();
        if gpu_embed {
            self.embed_gpu(1, self.s.dec_x);
        } else {
            self.copy_f32(self.embed_host.addr, self.s.dec_x, D);
        }
        let c = self.w.cfg.clone();
        let (dx, dxn, dqkv, dgated, do_, dgu, dh, dfinal) = (
            self.s.dec_x, self.s.dec_xn, self.s.dec_qkv, self.s.dec_gated,
            self.s.dec_o, self.s.dec_gu, self.s.dec_h, self.s.dec_final,
        );
        self.norm(2, 1, 1, dx, 0, 0, self.layers[0].attn_norm, 0, dxn, 0.0, c.eps);
        for li in 0..self.n_layers {
            let layer = &self.layers[li];
            self.mv(&layer.qkv, dxn, dqkv);
            let kv_dst = if layer.local { self.s.kv_tmp } else { layer.kv_base + (pos0 * self.stride) as u64 };
            self.rope_kv(layer, dqkv, kv_dst, pos0, 1);
            self.attend_dec(layer, dqkv, dgated, if layer.local { self.s.kv_tmp } else { layer.kv_base }, pos0);
            if layer.local {
                self.commit_local(layer, pos0, 1);
            }
            self.mv(&layer.o, dgated, do_);
            self.norm(5, 1, 1, dx, do_, layer.attn_post_norm, layer.ffn_norm, dxn, dx, POST_NORM_EPS, c.eps);
            self.mv(&layer.gateup, dxn, dgu);
            self.act(dgu, dh);
            self.mv(&layer.down, dh, do_);
            let (next_norm, dst) = if li + 1 < self.n_layers {
                (self.layers[li + 1].attn_norm, dxn)
            } else {
                (self.output_norm, dfinal)
            };
            self.norm(5, 1, 1, dx, do_, layer.ffn_post_norm, next_norm, dst, dx, POST_NORM_EPS, c.eps);
        }
        self.mv(&self.head, dfinal, self.logits.addr);
        self.cmd.host_barrier().end()?;
        self.cmd.submit_wait()?;
        Ok(())
    }

    /// `logits`: whether the last row's logits are wanted (a single token always computes them).
    fn run_chunk(&mut self, toks: &[u32], pos0: usize, logits: bool) -> Result<()> {
        for b in &mut self.kv_global {
            b.ensure_resident(((pos0 + toks.len()) * self.stride) as u64)?;
        }
        if toks.len() == 1 {
            self.run_decode_token(toks[0], pos0)?;
        } else {
            self.run_prefill_chunk(toks, pos0, logits)?;
        }
        self.pos += toks.len();
        self.tokens.extend_from_slice(toks);
        self.last_nt = toks.len();
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(tokens, &mut |_| {})
    }

    pub fn prefill_with(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= self.max_ctx - self.pos, "context full ({} tokens)", self.max_ctx);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let chunk = self.chunk;
        let mut done = 0;
        for chunk_toks in tokens.chunks(chunk) {
            let pos0 = self.pos;
            done += chunk_toks.len();
            self.run_chunk(chunk_toks, pos0, done == tokens.len())?;
            progress(done);
        }
        self.apply_logits();
        Ok(self.logits.read(0, self.vocab))
    }

    /// Logits of row `i` of the last prefill chunk (its hidden states stay in scratch until the next run).
    pub fn chunk_logits(&mut self, i: usize) -> Result<Vec<f32>> {
        ensure!(self.last_nt > 1 && i < self.last_nt, "no prefill row {i}");
        self.cmd.begin(false)?;
        self.norm(2, 1, 1, self.s.x + (i * D * 4) as u64, 0, 0, self.output_norm, 0, self.s.final_norm, 0.0, self.w.cfg.eps);
        self.mv(&self.head, self.s.final_norm, self.logits.addr);
        self.cmd.host_barrier().end()?;
        self.cmd.submit_wait()?;
        self.apply_logits();
        Ok(self.logits.read(0, self.vocab))
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.verify(&[token])
    }

    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self.verify_view(tokens)?.to_vec())
    }

    pub fn verify_view(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        ensure!(tokens.len() == 1, "Muse Glimmer currently verifies one token per step");
        ensure!(self.pos + tokens.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let pos0 = self.pos;
        self.run_chunk(tokens, pos0, true)?;
        self.apply_logits();
        let ptr = self.logits.ptr().cast::<f32>();
        assert!(ptr.is_aligned());
        // SAFETY: the GPU finished writing the readback buffer and the exclusive borrow keeps it alive.
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.vocab) })
    }

    // Batch API is not implemented yet; keep the methods so chat's generic wrapper compiles.
    pub fn load_batch_with(path: impl AsRef<Path>, max_ctx: usize, sequences: usize, kv: &str) -> Result<Self> {
        ensure!(sequences == 1, "Muse Glimmer does not support multi-slot batching yet");
        Self::load_with(path, max_ctx, false, kv)
    }

    pub fn reset_sequence(&mut self, sequence: usize) -> Result<()> {
        ensure!(sequence == 0, "Muse Glimmer has only one sequence");
        self.reset()
    }
    pub fn sequence_history(&self, sequence: usize) -> &[u32] {
        if sequence == 0 { &self.tokens } else { &[] }
    }
    pub fn saved_sequence(&self, sequence: usize) -> Option<usize> {
        if sequence == 0 { self.saved() } else { None }
    }
    pub fn restore_sequence(&mut self, sequence: usize) -> Result<usize> {
        ensure!(sequence == 0, "Muse Glimmer has only one sequence");
        self.restore()?;
        Ok(self.pos)
    }
    pub fn save_sequence(&mut self, sequence: usize) -> Result<()> {
        ensure!(sequence == 0, "Muse Glimmer has only one sequence");
        self.save()
    }
    pub fn fork_sequence(&mut self, _source: usize, _target: usize) -> Result<usize> {
        bail!("Muse Glimmer does not support forking")
    }
    pub fn add_sequence_image(&mut self, sequence: usize, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        ensure!(sequence == 0, "Muse Glimmer has only one sequence");
        self.add_image(start, nx, ny, emb)
    }
    pub fn release_serving_scratch(&mut self) -> Result<()> {
        Ok(())
    }
    pub fn prefill_serving(&mut self, _sequence: usize, tokens: &[u32], _next: &[u32]) -> Result<()> {
        self.prefill(tokens).map(|_| ())
    }
    pub fn step_sequence(&mut self, sequence: usize, token: u32) -> Result<Vec<f32>> {
        ensure!(sequence == 0, "Muse Glimmer has only one sequence");
        self.step(token)
    }
    pub fn step_active(&mut self, tokens: &[(usize, u32)]) -> Result<Vec<Vec<f32>>> {
        ensure!(tokens.len() == 1 && tokens[0].0 == 0, "Muse Glimmer does not support batched steps");
        Ok(vec![self.step(tokens[0].1)?])
    }
    pub fn add_image(&mut self, start: usize, nx: usize, ny: usize, emb: Vec<f32>) -> Result<()> {
        ensure!(emb.len() == nx * ny * D, "image embedding has {} values, expected {}", emb.len(), nx * ny * D);
        ensure!(self.images.last().is_none_or(|im| im.start + im.nx * im.ny <= start), "bad image placement");
        self.images.push(Image { start, nx, ny, emb });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `muse_rope_kv` against an f64 reference at small and very large positions (no model needed): RoPE angles
    /// reach `pos` radians, far past the range RDNA's sin/cos take directly.
    #[test]
    fn rope_kv_large_positions() -> Result<()> {
        let ctx = Arc::new(Context::new(false)?);
        let pipe = Pipeline::new(&ctx, "muse_rope_kv", shaders::MUSE_ROPE_KV, &p_opts(Vec::new()))?;
        let cmd = Cmd::new(&ctx)?;
        let (t, base, eps) = (4usize, 10_000f32, 1e-6f32);
        let qkv_bytes = t * NQKV * 4;
        let kv_bytes = t * 4 * head_bytes(KV_F16);
        let buf = Buffer::new(&ctx, (qkv_bytes + kv_bytes + 2 * HD * 4) as u64, Mem::Readback)?;
        let (qn, kn) = (qkv_bytes + kv_bytes, qkv_bytes + kv_bytes + HD * 4);
        let qw: Vec<f32> = (0..HD).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        buf.write(qn, &qw);
        buf.write(kn, &vec![1f32; HD]);
        for pos0 in [3usize, 1_500, 70_000, 250_000] {
            let x: Vec<f32> = (0..t * NQKV).map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0).collect();
            buf.write(0, &x);
            let push = Push::new()
                .u64(buf.addr).u64(buf.addr + qn as u64).u64(buf.addr + kn as u64).u64(buf.addr + qkv_bytes as u64)
                .u32(pos0 as u32).u32(1).u32(KV_F16).f32(eps).f32(base).u32(0);
            cmd.begin(false)?;
            cmd.dispatch(&pipe, [t as u32, 1, 1], &push.0).host_barrier().end()?;
            cmd.submit_wait()?;
            let got_q = buf.read::<f32>(0, t * NQKV);
            let got_kv = buf.read::<u16>(qkv_bytes, kv_bytes / 2);
            // reference: RMS norm * w, then interleaved RoPE with angles in f64
            let want = |src: &[f32], w: &[f32], pos: usize| -> Vec<f64> {
                let ms = src.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / HD as f64;
                let r = 1.0 / (ms + eps as f64).sqrt();
                let mut y: Vec<f64> = src.iter().zip(w).map(|(v, g)| *v as f64 * r * *g as f64).collect();
                for i in 0..HD / 2 {
                    let a = pos as f64 * (base as f64).powf(-((2 * i) as f64) / HD as f64);
                    let (c, s) = (a.cos(), a.sin());
                    let (u, v) = (y[2 * i], y[2 * i + 1]);
                    y[2 * i] = u * c - v * s;
                    y[2 * i + 1] = u * s + v * c;
                }
                y
            };
            let mut worst = 0f64;
            for ti in 0..t {
                let row = &x[ti * NQKV..(ti + 1) * NQKV];
                for h in 0..NHEAD {
                    let w = want(&row[h * HD..(h + 1) * HD], &qw, pos0 + ti);
                    for d in 0..HD {
                        worst = worst.max((got_q[ti * NQKV + h * HD + d] as f64 - w[d]).abs());
                    }
                }
                for h in 0..NKV {
                    let w = want(&row[HQ + h * HD..HQ + (h + 1) * HD], &[1f32; HD], pos0 + ti);
                    for d in 0..HD {
                        let g = f16_to_f32(got_kv[ti * 4 * HD + h * HD + d]) as f64;
                        worst = worst.max((g - w[d]).abs());
                    }
                }
            }
            eprintln!("pos {pos0}: max abs error {worst:.2e}");
            // f32 angles carry ~pos * 2^-24 rad of rounding; values are O(1)
            let tol = 1e-2 + (pos0 + t) as f64 * 2e-7;
            assert!(worst < tol, "RoPE at pos {pos0}: max abs error {worst:.3e} > {tol:.1e}");
        }
        Ok(())
    }

    fn f16_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
        let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
        if s == 1 { -v } else { v }
    }
}

