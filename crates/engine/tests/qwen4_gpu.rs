//! Qwen4 GPU decode checks on the RX 9070. Set QWEN4_GGUF to the first GGUF part.
//!
//! QWEN4_LAYERS=4 and QWEN4_IDX_TOP_K=8 exercise the first four layers and sparse attention
//! on short inputs. Tests that require all layers or logits should use the full model.

/// The KV format under test: QWEN4_KV, default q4r.
fn kv() -> String {
    // QWEN4_NGRAM_RAM=1: the n-gram table in RAM, as --ngram-ram
    engine::NGRAM_RAM.store(std::env::var_os("QWEN4_NGRAM_RAM").is_some(), std::sync::atomic::Ordering::Relaxed);
    std::env::var("QWEN4_KV").unwrap_or_else(|_| "q4r".into())
}

/// The context a test loads: what it needs, or QWEN4_TEST_CTX if larger (the placement of a real 262k
/// context: less VRAM for experts, more in host memory or cold).
fn ctx(need: usize) -> usize {
    std::env::var("QWEN4_TEST_CTX").ok().and_then(|v| v.parse().ok()).map_or(need, |c: usize| c.max(need))
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((x - y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

/// Decode against the CPU reference, layer by layer. With f16 KV whatever QWEN4_KV says: the rounding of the others flips
/// near-ties between experts, a few percent of a layer. Needs QWEN4_DEBUG=1 or QWEN4_LAYERS.
#[test]
fn qwen4_gpu_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let n_tok: usize = std::env::var("QWEN4_TOKENS").ok().map_or(16, |v| v.parse().unwrap());
    // decode is f32: the other tests leave the CPU reference's f16 GEMM rounding on
    cpu_ref::ops::EMULATE_F16_MM.store(false, std::sync::atomic::Ordering::Relaxed);
    kv(); // (for QWEN4_NGRAM_RAM)
    let mut gpu = engine::qwen4::Engine::load_with(&path, 256, true, "f16")?;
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
    assert!(worst < 1e-3, "GPU and CPU differ: worst layer rel error {worst:.3e}");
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
    // a few dense matrices, and an expert gate and down matrix of every format the file has
    let mut names: Vec<&str> = vec!["blk.0.ssm_out.weight", "blk.3.indexer.q_proj.weight", "blk.0.ffn_gate_inp.weight", "blk.0.hc_attn_down_inject.weight"];
    let mut ex: Vec<&String> = g.tensors.keys().filter(|n| n.ends_with("gate_exps.weight") || n.ends_with("down_exps.weight")).collect();
    ex.sort();
    let mut seen = std::collections::HashSet::new();
    names.extend(ex.into_iter().filter(|n| seen.insert((n.ends_with("down_exps.weight"), g.tensors[*n].ty))).map(|n| n.as_str()));
    for name in names {
        let t = &g.tensors[name];
        let (k, m, n) = (t.cols(), 300, 100);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.5).collect();
        let r0 = t.rows() / 2 - 50;
        let y = engine::qwen4::gemm_test(t, r0, n, &x, false)?;
        // A complete row tile and a partial 64-column tile made of whole fragments
        // take the direct dense kernel. Compare every output bit with the tail kernel.
        let direct = engine::qwen4::gemm_test(t, r0, 96, &x[..256 * k], false)?;
        for row in 0..256 {
            for col in 0..96 {
                assert_eq!(direct[row * 96 + col].to_bits(), y[row * n + col].to_bits(),
                    "{name}: mismatch at row {row}, column {col}");
            }
        }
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

/// The int8 GEMM on Q8_0 matrices of every width, partial tiles included, vs the same int8 rounding on the CPU: the
/// input to a scale per row and 256 columns, the 8 scales of 256 weights to the largest.
#[test]
fn qwen4_gemm_i8() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let g = model::gguf::Gguf::open(&path)?;
    for name in ["blk.0.hc_attn_up.weight", "blk.0.ffn_down_shexp.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_down_inject.weight"] {
        let t = &g.tensors[name];
        if t.ty != model::ggml::GgmlType::Q8_0 {
            continue; // (other quants of the model keep some of these in other formats)
        }
        let (k, n, m) = (t.cols(), t.rows().min(336), 600);
        let half = |v: f32| model::quant::f16_to_f32(model::quant::f32_to_f16(v)); // as the GPU's input is
        let x: Vec<f32> = (0..m * k).map(|i| half(((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.5)).collect();
        let r0 = t.rows() - n;
        let y = engine::qwen4::gemm_test(t, r0, n, &x, true)?;
        let xq: Vec<f32> = x.chunks(256).flat_map(|b| {
            let s = b.iter().fold(0f32, |m, v| v.abs().max(m)) / 127.0;
            b.iter().map(move |v| (v / s).round_ties_even() * s)
        }).collect();
        let wq: Vec<f32> = t.data[r0 * t.ty.row_bytes(k)..].chunks(272).flat_map(|b| {
            let d = |i: usize| model::quant::f16_to_f32(u16::from_le_bytes([b[34 * i], b[34 * i + 1]]));
            let s = (0..8).map(d).fold(0f32, |m, v| v.abs().max(m));
            (0..256).map(move |i| (b[34 * (i / 32) + 2 + i % 32] as i8 as f32 * d(i / 32) / s).round_ties_even() * s)
        }).collect();
        let yc: Vec<f32> = xq.chunks(k).flat_map(|x| wq.chunks(k).map(move |w| x.iter().zip(w).map(|(a, b)| a * b).sum())).collect();
        let (e, r) = (rel(&y, &yc), rel(&y, &cpu_ref::ops::qlinear(&x, m, t, r0, n)));
        eprintln!("{name:36} {:?} k {k:5}: rel {e:.2e} (int8 rounding {r:.2e})", t.ty);
        assert!(e < 3e-3, "{name}: rel {e:.3e}");
    }
    Ok(())
}

/// Batched prefill vs the CPU reference: the last token's layers and logits after a prompt of QWEN4_TOKENS
/// (default 40) tokens, then 4 decode steps (the recurrent states, rings and caches prefill leaves behind). The
/// CPU rounds matmul inputs and weights to f16, or int8 for Q8_0 weights, as the GPU GEMMs do. The router of this model has frequent
/// near-ties between its 8th and 9th expert, which either side may break differently, after which the two
/// legitimately diverge: errors are checked up to the first routing difference, which must be such a tie. Int8
/// values that round the other way leave about 4e-3 of error in a layer, and 1% in an expert's probability.
/// QWEN4_CHUNK=7 (say) checks chunk boundaries, QWEN4_IDX_TOP_K=8 QSA selection, QWEN4_SEED picks another token
/// sequence. Needs QWEN4_DEBUG=1.
#[test]
fn qwen4_prefill_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let n_tok: usize = std::env::var("QWEN4_TOKENS").ok().map_or(40, |v| v.parse().unwrap());
    let mut gpu = engine::qwen4::Engine::load_with(&path, 4096, true, &kv())?;
    let cpu = cpu_ref::qwen4::Model::new(model::qwen4::Weights::load(&path)?);
    let mut st = cpu.new_state();
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 248044, 785, 4226, 374, 1430, 11, 1079, 2525, 30, 1207, 525, 3555, 279, 6722, 315, 9625];
    let seed: usize = std::env::var("QWEN4_SEED").ok().map_or(7, |v| v.parse().unwrap());
    let toks: Vec<u32> = (0..n_tok + 4).map(|i| base[(i * seed + i * i / 3 + i / base.len()) % base.len()]).collect();
    let f16 = |on: bool| {
        cpu_ref::ops::EMULATE_F16_MM.store(on, std::sync::atomic::Ordering::Relaxed);
        cpu_ref::ops::EMULATE_I8_MM.store(on, std::sync::atomic::Ordering::Relaxed);
    };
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
    let (gr, cr) = (gpu.prefill_routes(n_tok), st.route_trace.take().unwrap());
    let diff = first_route_diff(&gr, &cr, gpu.n_layers, n_tok);
    // a difference at layer l shows in layer l's output for its own token, and in later layers for later ones too
    let upto = diff.map_or(gpu.n_layers, |(l, ..)| {
        let last = l * n_tok + n_tok - 1;
        l + first_route_diff(&gr[last * 8..], &cr[last..], 1, 1).is_none() as usize
    });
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
    assert!(worst < 1e-2, "GPU prefill and CPU differ: worst rel error {worst:.3e}");
    if let Some(gap) = tie {
        assert!(gap < 2e-2, "routing differs where the CPU's 8th and 9th experts are {:.2}% apart", 100.0 * gap);
    }
    Ok(())
}

/// Speculative decoding's guarantee: `verify` of a token and a draft, with `rewind` after a wrong draft, gives
/// bit-identical logits to one `step` per token, also across a prefill after a rewind (the delta-net checkpoint
/// made the state). QWEN4_IDX_TOP_K=8 also covers QSA selection.
#[test]
fn qwen4_verify_matches_steps() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let mut gpu = engine::qwen4::Engine::load_with(&path, ctx(1024), true, &kv())?;
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 248044, 785, 4226, 374, 1430, 11, 1079, 2525, 30, 1207, 525, 3555];
    let toks: Vec<u32> = (0..60).map(|i| base[(i * 7 + i * i / 3) % base.len()]).collect();
    let (prompt, mid) = (5, 30); // prefill toks[..prompt], decode, prefill toks[mid .. mid + 6], decode the rest
    let v = gpu.vocab;
    let mut want = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        if i < prompt || (mid..mid + 6).contains(&i) {
            continue;
        }
        if i == prompt || i == mid + 6 {
            let p = if i == prompt { &toks[..prompt] } else { &toks[mid..mid + 6] };
            gpu.prefill(p)?;
        }
        want.push((i, gpu.step(t)?));
    }
    gpu.reset()?;
    let mut got: Vec<(usize, Vec<f32>)> = Vec::new();
    let (mut i, mut n) = (prompt, 0);
    gpu.prefill(&toks[..prompt])?;
    while i < toks.len() {
        if i == mid {
            gpu.prefill(&toks[mid..mid + 6])?;
            i += 6;
            continue;
        }
        // drafts: right twice, then wrong (a token that is never next), and none at the end or before mid
        n += 1;
        let ok = n % 3 != 0;
        let solo = i + 1 == toks.len() || i + 1 == mid;
        if solo {
            got.push((i, gpu.verify(&toks[i..i + 1])?));
            i += 1;
            continue;
        }
        let d = if ok { toks[i + 1] } else { 248044 };
        let l = gpu.verify(&[toks[i], d])?;
        got.push((i, l[..v].to_vec()));
        if ok {
            got.push((i + 1, l[v..].to_vec()));
            i += 2;
        } else {
            gpu.rewind(1);
            i += 1;
        }
    }
    assert_eq!(want.len(), got.len());
    for ((wi, w), (gi, g)) in want.iter().zip(&got) {
        assert_eq!(wi, gi);
        let diff = w.iter().zip(g).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert!(diff == 0, "position {wi}: {diff} logits differ (max abs {:.2e})", w.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    }
    eprintln!("{} positions bit-identical", want.len());
    Ok(())
}

/// Verify longer drafts with sparse attention active, including a rollback into a verified batch.
#[test]
fn qwen4_wide_verify_matches_steps() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let mut gpu = engine::qwen4::Engine::load_with(&path, ctx(9216), true, &kv())?;
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 785, 4226, 374, 1430, 11, 1079];
    let prompt: Vec<_> = (0..8190).map(|i| base[(i * 7 + i * i / 3) % base.len()]).collect();
    gpu.prefill(&prompt)?;
    gpu.save()?;
    let width = engine::qwen4::NT;
    let v = gpu.vocab;
    let next: Vec<u32> = base.iter().chain(&base).copied().take(2 * width).collect();
    let mut want = Vec::new();
    for &token in &next {
        want.extend(gpu.step(token)?);
    }
    let same = |got: &[f32], at: usize, what: &str| {
        let diff = got.iter().zip(&want[at * v..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let max: Vec<f32> = got.chunks(v).enumerate().map(|(t, g)| g.iter().zip(&want[(at + t) * v..]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)).collect();
        assert!(diff == 0, "{what}: {diff} logits differ from single steps, by up to {max:?} per token");
    };
    // the first `keep` of `count` tokens are right; after the rewind, a full-width step
    for count in 2..=width {
        for keep in 1..=count {
            gpu.restore()?;
            let mut draft = next[..count].to_vec();
            draft[keep..].fill(248044);
            let l = gpu.verify(&draft)?;
            same(&l[..keep * v], 0, &format!("{keep} of {count}"));
            gpu.rewind(count - keep);
            let l = gpu.verify(&next[keep..keep + width])?;
            same(&l, keep, &format!("after {keep} of {count}"));
        }
    }
    // Skipping the draft head and feed-forward work must leave identical MTP history.
    gpu.restore()?;
    for &token in &base[..width] {
        gpu.draft(&[token])?;
        gpu.verify_top(&[token])?;
    }
    let draft = gpu.draft(&base[width..width + 1])?;
    let logits = gpu.draft_logits();
    gpu.restore()?;
    for &token in &base[..width] {
        gpu.draft_history(&[token])?;
        gpu.verify_top(&[token])?;
    }
    assert_eq!(gpu.draft(&base[width..width + 1])?, draft);
    assert_eq!(gpu.draft_logits(), logits);
    Ok(())
}

/// Exercise restoring a non-aligned sparse-attention prompt after a divergent branch has
/// overwritten the raw indexer ring, then continue both trunk and MTP with two-row updates.
#[test]
fn qwen4_compact_snapshot_survives_ring_wrap() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let mut gpu = engine::qwen4::Engine::load_with(&path, ctx(32768), true, &kv())?;
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 785, 4226, 374, 1430, 11, 1079];
    let prefix: Vec<_> = (0..8190).map(|i| base[(i * 7 + i * i / 3) % base.len()]).collect();
    gpu.prefill(&prefix)?;
    gpu.save()?;

    let continuation = |gpu: &mut engine::qwen4::Engine| -> anyhow::Result<_> {
        gpu.draft(&base[..1])?;
        let proposal = gpu.draft_logits();
        let verify = gpu.verify(&base[..2])?;
        gpu.draft(&base[1..3])?;
        let proposal2 = gpu.draft_logits();
        let verify2 = gpu.verify(&base[2..4])?;
        gpu.rewind(1);
        Ok([proposal, verify, proposal2, verify2])
    };
    if kv() == "q2r" {
        // once a branch took the 4-bit ring, the prefix comes from its 2-bit blocks: so must the reference's
        let other: Vec<_> = (0..16400).map(|i| base[(3 + i * 5) % base.len()]).collect();
        gpu.prefill(&other)?;
        gpu.restore()?;
    }
    let reference = continuation(&mut gpu)?;
    let branch: Vec<_> = (0..16400).map(|i| base[(5 + i * 3) % base.len()]).collect();
    gpu.prefill(&branch)?;
    gpu.restore()?;
    assert_eq!(gpu.tokens(), prefix);
    let restored = continuation(&mut gpu)?;
    for (i, (a, b)) in reference.iter().zip(&restored).enumerate() {
        assert_eq!(a.len(), b.len());
        let diff = a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diff, 0, "restored projection {i} differs after the wrap");
    }
    // Save immediately after accepting two tokens. The next MTP call needs both hidden rows,
    // not just the first, even when a different continuation has since overwritten those rows.
    gpu.restore()?;
    gpu.draft(&base[..1])?;
    gpu.verify(&base[..2])?;
    gpu.save()?;
    gpu.draft(&base[1..3])?;
    let expected = gpu.draft_logits();
    gpu.verify(&base[5..7])?;
    gpu.restore()?;
    gpu.draft(&base[1..3])?;
    let got = gpu.draft_logits();
    assert_eq!(expected.len(), got.len());
    assert!(expected.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()));
    Ok(())
}

/// Two conversations taking turns: each goes on from its end, or from its last snapshot, exactly as if the other had
/// never run.
#[test]
fn qwen4_parked_conversations_resume() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    let n: usize = std::env::var("PARK_TOKENS").map_or(20_001, |v| v.parse().unwrap());
    let mut gpu = engine::qwen4::Engine::load_with(&path, ctx(32768), true, &kv())?;
    let base = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 785, 4226, 374, 1430, 11, 1079];
    let a: Vec<_> = (0..n).map(|i| base[(i * 7 + i * i / 3) % base.len()]).collect();
    let b: Vec<_> = (0..n - 3000).map(|i| base[(5 + i * 3) % base.len()]).collect();
    let go_on = |gpu: &mut engine::qwen4::Engine| -> anyhow::Result<_> {
        gpu.draft(&base[..1])?;
        let v = gpu.verify(&base[..2])?;
        gpu.draft(&base[1..3])?;
        Ok([v, gpu.verify(&base[2..4])?])
    };
    let with = |ids: &[u32], more: &[u32]| [ids, more].concat();

    // (once ahead of each reference: with q2r, running on moves the 4-bit ring for good)
    assert_eq!(gpu.resume(&a, &[], false)?, 0);
    gpu.prefill(&a)?;
    gpu.save()?;
    go_on(&mut gpu)?;
    go_on(&mut gpu)?;
    gpu.restore()?;
    let from_snap = go_on(&mut gpu)?;
    let end = gpu.tokens().to_vec();
    let from_end = go_on(&mut gpu)?;
    gpu.restore()?;
    go_on(&mut gpu)?;

    assert_eq!(gpu.resume(&b, &[], false)?, 0);
    gpu.prefill(&b)?;
    gpu.save()?;
    go_on(&mut gpu)?;
    gpu.restore()?;
    let b_want = go_on(&mut gpu)?;

    let t = std::time::Instant::now();
    assert_eq!(gpu.resume(&with(&a, &[1]), &[], false)?, n);
    eprintln!("switched conversations of {n} tokens in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    assert!(go_on(&mut gpu)? == from_snap, "a differs from its snapshot");
    assert_eq!(gpu.resume(&with(&b, &[1]), &[], false)?, b.len());
    assert!(go_on(&mut gpu)? == b_want, "b differs from its snapshot");
    assert_eq!(gpu.resume(&with(&end, &[1]), &[], false)?, end.len());
    assert_eq!(gpu.tokens(), end);
    assert!(go_on(&mut gpu)? == from_end, "a differs from its end");
    Ok(())
}

/// The GPU MTP block against the CPU one, its rows built by decode (f32, like the reference): the draft after p
/// steps, then a 2-row draft after a 2-token verify. Rows built by prefill (f16 GEMMs) drift from those as much as
/// the trunk's own logits do between prefill and decode (KL up to ~1e-2, the MoE routing flipping on near-ties),
/// so they are only checked loosely. Only the draft vocabulary is compared (the other logits are -inf), as closely as
/// the KV format allows: the CPU's KV is f32.
#[test]
fn qwen4_mtp_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("QWEN4_GGUF") else { return Ok(()) };
    cpu_ref::ops::EMULATE_F16_MM.store(false, std::sync::atomic::Ordering::Relaxed);
    let cpu = cpu_ref::qwen4::Model::new(model::qwen4::Weights::load(&path)?);
    let toks = [9707u32, 11, 1879, 0, 576, 1052, 3974, 13, 785, 4226, 374, 1430, 11, 1079, 2525, 30, 1207, 525, 3555, 279];
    let p = 16;
    // MTP row q: token q with the trunk's final streams at q - 1 (zeros for q = 0)
    let mut st = cpu.new_state();
    st.h_trace = Some(Vec::new());
    cpu.forward(&mut st, &toks[..p + 2], &[p + 1]);
    let h = st.h_trace.take().unwrap();
    let mut hs = vec![0f32; h.len() / (p + 2)];
    hs.extend_from_slice(&h);
    let cl = cpu.mtp_forward(&mut cpu.new_mtp_state(), &toks[..p + 3], &hs);
    drop(cpu);

    let mut gpu = engine::qwen4::Engine::load_with(&path, ctx(1024), true, &kv())?;
    gpu.draft(&toks[..1])?;
    for i in 0..p {
        gpu.step(toks[i])?;
        gpu.draft(&toks[i + 1..i + 2])?;
    }
    let gd = gpu.draft_logits();
    gpu.verify(&toks[p..p + 2])?;
    gpu.draft(&toks[p + 1..p + 3])?;
    let scored = |a: &[f32], b: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let v: (Vec<_>, Vec<_>) = a.iter().zip(b).filter(|(x, _)| x.is_finite()).unzip();
        assert!(!v.0.is_empty(), "no finite draft logits");
        v
    };
    let err = |gpu: &[f32], cpu: &[f32]| {
        let (g, c) = scored(gpu, cpu);
        rel(&g, &c)
    };
    let (e1, e2) = (err(&gd, &cl[p]), err(&gpu.draft_logits(), &cl[p + 2]));
    gpu.reset()?;
    gpu.prefill(&toks[..p])?;
    gpu.draft(&toks[p..p + 1])?;
    let (a, b) = scored(&gd, &gpu.draft_logits());
    let k = kl(&a, &b);
    eprintln!("MTP vs CPU: rel {e1:.2e} (draft after steps), {e2:.2e} (2 rows after verify); prefill-built KL {k:.2e}");
    let (e, kmax) = match kv().as_str() {
        "f16" => (1e-3, 3e-2),
        _ => (0.15, 0.1),
    };
    assert!(e1 < e && e2 < e && k < kmax, "MTP logits differ");
    Ok(())
}

/// KL(softmax a || softmax b).
fn kl(a: &[f32], b: &[f32]) -> f64 {
    let lse = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - la).exp() * ((x as f64 - la) - (y as f64 - lb))).sum()
}

/// The GPU vision encoder vs the CPU one (QWEN4_MMPROJ=<mmproj .gguf>), on a noisy gradient image whose patch
/// count (660) is not a multiple of the attention's 64-key blocks.
#[test]
fn qwen4_vision_gpu() -> anyhow::Result<()> {
    let (Ok(path), Ok(mm)) = (std::env::var("QWEN4_GGUF"), std::env::var("QWEN4_MMPROJ")) else { return Ok(()) };
    let mut gpu = engine::qwen4::Engine::load_with(&path, 4096, false, &kv())?;
    let v = engine::qwen4::vision::Vision::load(&mm)?;
    // QWEN4_VISION_SIZE=WxH (multiples of 32) for another size, e.g. 1472x1472 (the largest: 8464 patches)
    let (w, h) = std::env::var("QWEN4_VISION_SIZE").map_or((480, 352), |v| {
        let (a, b) = v.split_once('x').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    });
    let mut s = 1u32;
    let rgb: Vec<u8> = (0..w * h * 3)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((i / 3 % w + i / 3 / w) as u32 / 4 + (s >> 27)) as u8
        })
        .collect();
    let t = std::time::Instant::now();
    let (nx, ny, g) = gpu.encode_image(&v, &rgb, w, h)?;
    let t1 = t.elapsed();
    let t = std::time::Instant::now();
    let (_, _, g2) = gpu.encode_image(&v, &rgb, w, h)?;
    let tg = t.elapsed();
    assert_eq!(g, g2);
    assert_eq!((nx, ny), (w / 32, h / 32));
    assert_eq!(g.len(), nx * ny * v.dim);
    assert!(g.iter().all(|x| x.is_finite()) && g.iter().any(|&x| x != 0.0));
    println!("vision {nx} x {ny} on GPU: first call {t1:.2?}, second {tg:.2?}");
    Ok(())
}

/// QSA selects the largest scores, ties go to the lowest block index, and selected
/// indices are emitted in ascending order. Cover tail words, candidate sorting and
/// the >2048-equal-scores fallback independently of model logits.
#[test]
fn qwen4_block_selection_order() -> anyhow::Result<()> {
    use std::sync::Arc;
    use vk::{Buffer, Cmd, Context, Mem, Pipeline, PipelineOptions, Push};
    if std::env::var_os("QWEN4_GGUF").is_none() { return Ok(()) }
    let ctx = Arc::new(Context::new(false)?);
    let options = PipelineOptions { spec: vec![0, 0], subgroup_size: Some(32) };
    let select = Pipeline::new(&ctx, "q4_pselect", shaders::Q4_PSELECT, &options)?;
    let params = Buffer::new(&ctx, 4, Mem::Upload)?;
    for (n, top) in [(33u32, 7u32), (257, 256), (2048, 71), (4099, 256), (65536, 512), (262144, 512)] {
        let scores = Buffer::new(&ctx, 4 * n as u64, Mem::Upload)?;
        let chosen = Buffer::new(&ctx, 4 * top as u64, Mem::Readback)?;
        params.write(0, &[4 * n - 1]);
        let push = Push::new().u64(scores.addr).u64(chosen.addr).u64(params.addr)
            .u32(top).u32(0).u32(n);
        for pattern in 0..4 {
            let data: Vec<_> = (0..n).map(|i| {
                let h = i.wrapping_mul(0x9e37_79b9);
                match pattern {
                    0 => 0.0,
                    1 => (h % 23) as f32,
                    2 => f32::from_bits(1.0f32.to_bits() + (h & 0x3fff)),
                    _ => (h >> 8) as f32,
                }
            }).collect();
            scores.write(0, &data);
            let cmd = Cmd::new(&ctx)?;
            cmd.begin(false)?.dispatch(&select, [1, 1, 1], &push.0).host_barrier().end()?;
            cmd.submit_wait()?;
            let mut ids: Vec<_> = (0..n).collect();
            ids.sort_unstable_by(|&a, &b| data[b as usize].total_cmp(&data[a as usize]).then(a.cmp(&b)));
            ids.truncate(top as usize);
            ids.sort_unstable();
            assert_eq!(chosen.read::<u32>(0, top as usize), ids, "n={n}, pattern={pattern}");
        }
    }
    Ok(())
}

/// Times `verify_top` by width at three depths of a 262k context (CORPUS: a text file), on the corpus's own tokens.
#[test]
fn qwen4_verify_width_bench() -> anyhow::Result<()> {
    let (Ok(path), Ok(corpus)) = (std::env::var("QWEN4_GGUF"), std::env::var("CORPUS")) else { return Ok(()) };
    let tok = text::Tokenizer::from_gguf(&model::gguf::Gguf::open(&path)?)?;
    let toks = tok.encode(&std::fs::read_to_string(corpus)?, false);
    let rounds = 48;
    let need = 64 + 8 * rounds;
    let mut gpu = load_bench(&path)?;
    let mut done = 0;
    let depths = std::env::var("DEPTHS").map_or(vec![8192, 131_072, 262_144 - need - 8], |v| v.split(',').map(|d| d.parse().unwrap()).collect());
    for depth in depths {
        if done > 0 { gpu.restore()?; }
        gpu.prefill(&toks[done..depth])?;
        gpu.save()?;
        done = depth;
        for pass in 0..2 {
            for w in 1..=engine::qwen4::NT {
                gpu.restore()?;
                let mut ms = Vec::new();
                for r in 0..rounds + 8 {
                    let at = depth + r * w;
                    if at + w > toks.len() || at + w > 262_143 { break; }
                    let t = std::time::Instant::now();
                    gpu.verify_top(&toks[at..at + w])?;
                    if r >= 8 { ms.push(t.elapsed().as_secs_f64() * 1e3); }
                }
                ms.sort_by(f64::total_cmp);
                println!("depth {depth} pass {pass} width {w}: median {:.2} ms, mean {:.2}, cache hits {:.1}%", ms[ms.len() / 2], ms.iter().sum::<f64>() / ms.len() as f64, 100.0 * gpu.cache_hit_rate());
                if w == 8 {
                    let ids = gpu.step_routes();
                    let layers = ids.len() / 64;
                    let uniq = |n: usize| (0..layers).map(|l| (0..n).flat_map(|t| ids[8 * (t * layers + l)..][..8].to_vec()).collect::<std::collections::HashSet<_>>().len()).sum::<usize>() as f64 / layers as f64;
                    println!("   distinct experts per layer: 2 tokens {:.1}/16, 4 {:.1}/32, 8 {:.1}/64", uniq(2), uniq(4), uniq(8));
                }
                if std::env::var_os("WIDTH_PROFILE").is_some() {
                    let mut k = gpu.profile(false)?;
                    k.sort_by(|a, b| b.1.total_cmp(&a.1));
                    println!("   {}", k.iter().take(24).map(|(n, ms, c)| format!("{n} {ms:.2} ({c})")).collect::<Vec<_>>().join(", "));
                }
            }
        }
    }
    Ok(())
}

/// Full-width steps against single ones on real text (CORPUS): their rounding must not matter.
#[test]
fn qwen4_wide_verify_quality() -> anyhow::Result<()> {
    let (Ok(path), Ok(corpus)) = (std::env::var("QWEN4_GGUF"), std::env::var("CORPUS")) else { return Ok(()) };
    let tok = text::Tokenizer::from_gguf(&model::gguf::Gguf::open(&path)?)?;
    let toks = tok.encode(&std::fs::read_to_string(corpus)?, false);
    let mut gpu = load_bench(&path)?;
    let (at, n, v) = (8192, 512, gpu.vocab);
    gpu.prefill(&toks[..at])?;
    gpu.save()?;
    let want: Vec<Vec<f32>> = toks[at..at + n].iter().map(|&t| gpu.step(t)).collect::<Result<_, _>>()?;
    for w in [2, 3, 4, 5, engine::qwen4::NT] {
        gpu.restore()?;
        let (mut kls, mut top, mut nll) = (Vec::new(), 0, [0f64; 2]);
        for (c, chunk) in toks[at..at + n].chunks(w).enumerate() {
            for (i, got) in gpu.verify(chunk)?.chunks(v).enumerate() {
                let p = c * w + i;
                let best = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let lse = |l: &[f32]| { let m = l.iter().fold(f32::MIN, |a, &b| a.max(b)); m as f64 + l.iter().map(|&x| ((x - m) as f64).exp()).sum::<f64>().ln() };
                kls.push(kl(&want[p], got));
                top += (best(&want[p]) == best(got)) as usize;
                let y = toks[at + p + 1] as usize;
                nll[0] += lse(&want[p]) - want[p][y] as f64;
                nll[1] += lse(got) - got[y] as f64;
            }
        }
        println!("   off at {:?}", kls.iter().enumerate().filter(|(_, k)| **k > 1e-7).map(|(i, k)| format!("{i}:{k:.0e}")).take(40).collect::<Vec<_>>());
        kls.sort_by(f64::total_cmp);
        let mean = kls.iter().sum::<f64>() / n as f64;
        println!("width {w}: top-1 {top}/{n}, KL mean {mean:.2e} max {:.2e}, ppl {:.5} against {:.5}", kls[n - 1], (nll[1] / n as f64).exp(), (nll[0] / n as f64).exp());
        assert!(mean < 1e-3, "width {w} is off");
    }
    Ok(())
}

/// 262k of q4r KV, the n-gram table in RAM (no SSD reads in the timings).
fn load_bench(path: &str) -> anyhow::Result<engine::qwen4::Engine> {
    engine::NGRAM_RAM.store(true, std::sync::atomic::Ordering::Relaxed);
    engine::qwen4::Engine::load_with(path, 262_144, true, "q4r")
}
