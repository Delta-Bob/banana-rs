//! Qwen4 GPU decode vs the CPU reference: every layer's residual streams, token by token, and (with all layers)
//! the logits. Off the GPU it runs on lavapipe:
//!
//!   BANANA_VK_CPU=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json QWEN4_LAYERS=4 \
//!   QWEN4_IDX_TOP_K=8 QWEN4_CACHE_GB=0 QWEN4_GGUF=<first .gguf part> cargo test --release -p engine --test qwen4_gpu -- --nocapture
//!
//! (QWEN4_IDX_TOP_K=8 keeps only 2 blocks, so a few tokens exercise QSA selection; skipped without QWEN4_GGUF).

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((x - y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

#[test]
fn qwen4_gpu_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let n_tok: usize = std::env::var("QWEN4_TOKENS").ok().map_or(16, |v| v.parse().unwrap());
    // decode is f32: the other tests leave the CPU reference's f16 GEMM rounding on
    cpu_ref::ops::EMULATE_F16_MM.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut gpu = engine::qwen4::Engine::load(&path, 256)?;
    let cpu = cpu_ref::qwen4::Model::new(model::qwen4::Weights::load(&path)?);
    let mut st = cpu.new_state();
    // a fixed mix of ordinary tokens, with an EOS (it cuts the PLE n-grams) in the middle
    let toks: Vec<u32> = [9707, 11, 1879, 0, 576, 1052, 3974, 13, 248044, 785, 4226, 374, 1430, 11, 1079, 2525, 30, 1207, 525, 3555]
        .into_iter()
        .cycle()
        .take(n_tok)
        .collect();
    let mut worst = 0f64;
    for (i, &t) in toks.iter().enumerate() {
        st.trace = Some(Vec::new());
        let cl = cpu.forward(&mut st, &[t], &[0]).pop().unwrap();
        let gl = gpu.step(t)?;
        let trace = st.trace.take().unwrap();
        let errs: Vec<f64> = (0..gpu.n_layers).map(|l| rel(&gpu.layer_res(l).unwrap(), &trace[l])).collect();
        let e = errs.iter().cloned().fold(0.0, f64::max);
        worst = worst.max(e);
        let lg = if gl.is_empty() { String::new() } else { format!("  logits rel {:.2e}", rel(&gl, &cl)) };
        eprintln!("token {i:2} ({t:6}): layers max rel {e:.2e} {:?}{lg}", errs.iter().map(|x| format!("{x:.1e}")).collect::<Vec<_>>());
    }
    assert!(worst < 2e-2, "GPU and CPU differ: worst layer rel error {worst:.3e}");
    Ok(())
}

/// The first (layer, token) whose 8 experts differ between the GPU (`gr` [layer][T][8]) and the CPU (`cpu`: per
/// layer, T entries of the 9 most probable (id, p)), with the CPU's relative gap between its 8th and 9th choice.
fn first_route_diff(gr: &[u32], cpu: &[Vec<(usize, f32)>], n_layers: usize, tn: usize) -> Option<(usize, usize, f32)> {
    for l in 0..n_layers {
        for t in 0..tn {
            let cr = &cpu[l * tn + t];
            let mut g: Vec<u32> = gr[(l * tn + t) * 8..][..8].to_vec();
            let mut c: Vec<u32> = cr[..8].iter().map(|x| x.0 as u32).collect();
            g.sort();
            c.sort();
            if g != c {
                eprintln!("  routes differ at layer {l} token {t}: gpu {g:?} cpu {c:?}; cpu 8th/9th p {:.6} {:.6}", cr[7].1, cr[8].1);
                return Some((l, t, (cr[7].1 - cr[8].1) / cr[7].1));
            }
        }
    }
    None
}

/// The prefill GEMM on every weight format, against the CPU with f16-rounded inputs and weights: 300 rows
/// (a full and a partial 256-row tile), 100 columns (a partial 64-column tile).
#[test]
fn qwen4_gemm_formats() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let g = model::gguf::Gguf::open(&path)?;
    cpu_ref::ops::EMULATE_F16_MM.store(true, std::sync::atomic::Ordering::Relaxed);
    for name in [
        "blk.0.ffn_gate_exps.weight",
        "blk.8.ffn_gate_exps.weight",
        "blk.32.ffn_gate_exps.weight",
        "blk.0.ssm_out.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.32.ffn_down_exps.weight",
    ] {
        let t = &g.tensors[name];
        let (k, m, n) = (t.cols(), 300, 100);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.5).collect();
        let r0 = t.rows() / 2 - 50;
        let y = engine::qwen4::gemm_test(t, r0, n, &x)?;
        let yc = cpu_ref::ops::qlinear(&x, m, t, r0, n);
        let e = rel(&y, &yc);
        cpu_ref::ops::EMULATE_F16_MM.store(false, std::sync::atomic::Ordering::Relaxed);
        let y32 = cpu_ref::ops::qlinear(&x, m, t, r0, n);
        cpu_ref::ops::EMULATE_F16_MM.store(true, std::sync::atomic::Ordering::Relaxed);
        eprintln!("{name:36} {:?} k {k:5}: rel {e:.2e} (vs f32 CPU {:.2e}; f16 CPU vs f32 CPU {:.2e})", t.ty, rel(&y, &y32), rel(&yc, &y32));
        if std::env::var_os("GEMM_DIAG").is_some() {
            for rb in [0usize, 1, 15, 16, 17, 31, 32, 255, 256, 299] {
                let row: Vec<String> = (0..n).step_by(7).map(|c| format!("{:.0e}", (y[rb * n + c] - yc[rb * n + c]).abs() / yc[rb * n + c].abs().max(1e-3))).collect();
                eprintln!("  row {rb:3}: {}", row.join(" "));
            }
        }
        assert!(e < 5e-5, "{name}: rel {e:.3e}");
    }
    Ok(())
}

/// Batched prefill vs the CPU reference: the last token's layers and logits after a prompt of QWEN4_TOKENS
/// (default 40) tokens, then 4 decode steps (the recurrent states, rings and caches prefill leaves behind). The
/// CPU rounds matmul inputs and weights to f16 as the GPU GEMMs do. The router of this model has frequent
/// near-ties between its 8th and 9th expert, which either side may break differently, after which the two
/// legitimately diverge: errors are checked up to the first routing difference, which must be such a tie.
/// QWEN4_CHUNK=7 (say) checks chunk boundaries, QWEN4_IDX_TOP_K=8 QSA selection, QWEN4_SEED picks another token
/// sequence. Needs QWEN4_DEBUG=1.
#[test]
fn qwen4_prefill_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let n_tok: usize = std::env::var("QWEN4_TOKENS").ok().map_or(40, |v| v.parse().unwrap());
    let mut gpu = engine::qwen4::Engine::load(&path, 4096)?;
    let cpu = cpu_ref::qwen4::Model::new(model::qwen4::Weights::load(&path)?);
    let mut st = cpu.new_state();
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 248044, 785, 4226, 374, 1430, 11, 1079, 2525, 30, 1207, 525, 3555, 279, 6722, 315, 9625];
    let seed: usize = std::env::var("QWEN4_SEED").ok().map_or(7, |v| v.parse().unwrap());
    let toks: Vec<u32> = (0..n_tok + 4).map(|i| base[(i * seed + i * i / 3 + i / base.len()) % base.len()]).collect();
    let f16 = |on: bool| cpu_ref::ops::EMULATE_F16_MM.store(on, std::sync::atomic::Ordering::Relaxed);
    let check = |what: &str, gl: &[f32], cl: &[f32], trace: &[Vec<f32>], gpu: &engine::qwen4::Engine, upto: usize| -> f64 {
        let errs: Vec<f64> = (0..upto).map(|l| rel(&gpu.layer_res(l).unwrap(), &trace[l])).collect();
        let e = errs.iter().cloned().fold(0.0, f64::max);
        let lg = if gl.is_empty() || upto < gpu.n_layers { 0.0 } else { rel(gl, cl) };
        eprintln!("{what}: {upto} layers max rel {e:.2e}  logits rel {lg:.2e} {:?}", errs.iter().map(|x| format!("{x:.1e}")).collect::<Vec<_>>());
        e.max(lg)
    };
    // prefill
    st.trace = Some(Vec::new());
    st.route_trace = Some(Vec::new());
    let t0 = std::time::Instant::now();
    let gl = gpu.prefill(&toks[..n_tok])?;
    eprintln!("gpu prefill {n_tok} tokens: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    f16(true);
    let cl = cpu.forward(&mut st, &toks[..n_tok], &[n_tok - 1]).pop().unwrap();
    f16(false);
    let diff = first_route_diff(&gpu.prefill_routes(n_tok), &st.route_trace.take().unwrap(), gpu.n_layers, n_tok);
    // a difference at layer l only shows in layer l's output onwards (for its token and later ones)
    let upto = diff.map_or(gpu.n_layers, |d| d.0);
    let mut worst = check(&format!("prefill {n_tok}"), &gl, &cl, &st.trace.take().unwrap(), &gpu, upto);
    let mut tie = diff.map(|d| d.2);
    // decode after it, while routing agrees
    if diff.is_none() {
        for &t in &toks[n_tok..] {
            st.trace = Some(Vec::new());
            st.route_trace = Some(Vec::new());
            let cl = cpu.forward(&mut st, &[t], &[0]).pop().unwrap();
            let gl = gpu.step(t)?;
            let diff = first_route_diff(&gpu.routes(), &st.route_trace.take().unwrap(), gpu.n_layers, 1);
            let upto = diff.map_or(gpu.n_layers, |d| d.0);
            worst = worst.max(check(&format!("decode {t:6}"), &gl, &cl, &st.trace.take().unwrap(), &gpu, upto));
            if let Some(d) = diff {
                tie = Some(d.2);
                break;
            }
        }
    }
    assert!(worst < 3e-3, "GPU prefill and CPU differ: worst rel error {worst:.3e}");
    if let Some(gap) = tie {
        assert!(gap < 2e-3, "routing differs where the CPU's 8th and 9th experts are {:.2}% apart", 100.0 * gap);
    }
    Ok(())
}
