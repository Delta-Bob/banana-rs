//! Muse Glimmer GPU tests. Set MUSE_GGUF to a Muse GGUF to run them.
//! `muse_gpu_matches_cpu` also needs MUSE_CPU=1 and optionally MUSE_DECODE=1 / MUSE_SPLIT=1 / MUSE_KV=f16|q8|q4r /
//! MUSE_LONG=<tokens> (e.g. 2500: past the 2048-position sliding-window ring).
//! `muse_vision_smoke` needs MUSE_MMPROJ and optionally MUSE_VISION_CPU=1.
//! `muse_sliding_window_wrap` needs MUSE_WRAP=1 (it prefills ~2100 tokens twice).
//! `muse_snapshot_restore` needs MUSE_SNAP=1 (it prefills ~6300 tokens).
//! `muse_recall` needs MUSE_RECALL=1 and MUSE_TEXT=<file> (pass phrases in a 1M-token haystack).
//! MUSE_KV_VRAM=<bytes> caps the KV cache's VRAM, so that sessions spill to system RAM as they do near 4 x 262k.

fn top(l: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = l.iter().copied().enumerate().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(k);
    v
}

/// How far int8 rounding may take the logits after tokens without meaning: a half-size cache also rounds more, and takes in
/// positions at other times when steps are of other sizes.
fn loose(r: f64) -> f64 {
    if std::env::var("MUSE_KV").is_ok_and(|k| k == "q2r") { 2.0 * r } else { r }
}

#[test]
fn muse_default_prefill_decode() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, 4096, None, &kv)?;
    let toks: Vec<u32> = std::env::var("MUSE_TOKENS")
        .ok()
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![200000, 9707, 11, 1879]);
    eprintln!("prefill {}", toks.len());
    let logits = e.prefill(&toks)?;
    eprintln!("top after prefill: {:?}", &top(&logits, 10)[..10]);
    let next = top(&logits, 1)[0].0 as u32;
    for i in 0..3 {
        let l = e.step(next)?;
        let n = top(&l, 1)[0].0 as u32;
        eprintln!("step {i}: next {n} top {:?}", &top(&l, 5));
        let _ = n;
    }
    Ok(())
}

#[test]
fn muse_gpu_matches_cpu() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    if std::env::var_os("MUSE_CPU").is_none() { return Ok(()); }
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q8".into());
    cpu_ref::ops::EMULATE_F16_MM.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut gpu = engine::muse::Engine::load_with(&path, 4096, None, &kv)?;
    let cpu = cpu_ref::muse::Model::new(model::muse::Weights::load(&path)?);
    let mut st = cpu.new_state();
    // MUSE_LONG=n: n synthetic tokens instead (n > 2048 crosses the local layers' KV ring wrap; the CPU
    // reference takes a while at that length)
    let toks: Vec<u32> = match std::env::var("MUSE_LONG") {
        Ok(n) => (0..n.parse::<usize>()?).map(|i| 100 + ((i * 37) % 10_000) as u32).collect(),
        Err(_) => vec![200000, 9707, 11, 1879],
    };
    let cl = cpu.forward(&mut st, &toks, &[toks.len() - 1]).pop().unwrap();
    let gl = if std::env::var_os("MUSE_DECODE").is_some() {
        let mut l = Vec::new();
        for &t in &toks {
            l = gpu.step(t)?;
        }
        l
    } else if std::env::var_os("MUSE_SPLIT").is_some() {
        let half = toks.len() / 2;
        gpu.prefill(&toks[..half])?;
        gpu.prefill(&toks[half..])?
    } else {
        gpu.prefill(&toks)?
    };
    let mut n = 0f64;
    let mut d = 0f64;
    for (a, b) in gl.iter().zip(&cl) {
        n += ((*a - *b) as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    let rel = (n / d.max(1e-30)).sqrt();
    eprintln!("logits rel {rel:.3e}; gpu top {:?}; cpu top {:?}", top(&gl, 5), top(&cl, 5));
    // the int8 GEMMs alone differ by 3 to 6e-2 (muse-gate judges the quality)
    let tol = if matches!(kv.as_str(), "q4r" | "q2r") { 2e-1 } else { 8e-2 };
    assert!(rel < tol, "logits relative error {rel:.3e} exceeds {tol} for {kv}");
    Ok(())
}


/// Of an image, twice the same frame, or a pair of a video's.
fn vision_ref(mmproj: &str, frames: [&[u8]; 2], w: usize, h: usize) -> anyhow::Result<Vec<f32>> {
    use model::ggml::to_f32;
    use model::gguf::Gguf;
    use rayon::prelude::*;
    const E: usize = 1536;
    const P: usize = 14;
    let g = Gguf::open(mmproj)?;
    let gw = w / P;
    let gh = h / P;
    let n = gw * gh;
    let f = |n: &str| to_f32(g.get(n).unwrap());

    // pixels [n][588] of each
    let pix = frames.map(|rgb| {
    let mut pix = vec![0f32; n * 3 * P * P];
    for i in 0..n {
        let (py, px) = (i / gw, i % gw);
        for c in 0..3 {
            for ky in 0..P {
                for kx in 0..P {
                    let v = rgb[((py * P + ky) * w + px * P + kx) * 3 + c] as f32 / 127.5 - 1.0;
                    pix[i * 588 + c * 196 + ky * 14 + kx] = v;
                }
            }
        }
    }
    pix
    });
    let w0 = f("v.patch_embd.weight");
    let w1 = f("v.patch_embd.weight.1");
    let mut x: Vec<Vec<f32>> = (0..n).map(|i| {
        let mut o = vec![0f32; E];
        for e in 0..E {
            o[e] = (0..588).map(|k| w0[e * 588 + k] * pix[0][i * 588 + k] + w1[e * 588 + k] * pix[1][i * 588 + k]).sum();
        }
        o
    }).collect();
    // position embeddings: table rows [1024][E] -> read as [side*side][E]
    let pos = f("v.position_embd.weight");
    let side = 32usize;
    let axis = |i: usize, size: usize| -> [(usize, f32); 2] {
        let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
        let fl = src.floor();
        let d = src - fl;
        let t0 = fl as isize;
        let t1 = t0 + 1;
        let in0 = (0..side as isize).contains(&t0);
        let in1 = (0..side as isize).contains(&t1);
        [(t0.clamp(0, side as isize - 1) as usize, if in0 { 1.0 - d } else { 0.0 }),
         (t1.clamp(0, side as isize - 1) as usize, if in1 { d } else { 0.0 })]
    };
    for i in 0..n {
        let (py, px) = (i / gw, i % gw);
        let yt = axis(py, gh);
        let xt = axis(px, gw);
        for e in 0..E {
            let mut v = 0f32;
            for &(ty, wy) in &yt {
                for &(tx, wx) in &xt {
                    v += wy * wx * pos[(ty * side + tx) * E + e];
                }
            }
            x[i][e] += v;
        }
    }
    let layernorm = |x: &mut Vec<Vec<f32>>, gamma: &[f32], beta: &[f32]| {
        for row in x.iter_mut() {
            let mean = row.iter().sum::<f32>() / E as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / E as f32;
            let rs = 1.0 / (var + 1e-5).sqrt();
            for e in 0..E { row[e] = (row[e] - mean) * rs * gamma[e] + beta[e]; }
        }
    };
    // y [out][in] * x [tokens][in] + bias -> [tokens][out]
    let lin = |wm: &[f32], bias: Option<&[f32]>, x: &[Vec<f32>], out: usize, inp: usize| -> Vec<Vec<f32>> {
        let mut y = vec![vec![0f32; out]; x.len()];
        let rows: Vec<Vec<f32>> = (0..out).into_par_iter().map(|r| {
            let wr = &wm[r * inp..(r + 1) * inp];
            let mut vals = vec![0f32; x.len()];
            for (t, xr) in x.iter().enumerate() {
                let mut s = 0f32;
                for c in 0..inp { s += wr[c] * xr[c]; }
                vals[t] = s + bias.map_or(0.0, |b| b[r]);
            }
            vals
        }).collect();
        for (r, vals) in rows.into_iter().enumerate() {
            for t in 0..x.len() { y[t][r] = vals[t]; }
        }
        y
    };
    let gelu = |v: f32| 0.5 * v * (1.0 + erf(v * std::f32::consts::FRAC_1_SQRT_2));
    let pre_w = f("v.pre_ln.weight"); let pre_b = f("v.pre_ln.bias");
    layernorm(&mut x, &pre_w, &pre_b);
    for l in 0..50 {
        let nm = |s: &str| format!("v.blk.{l}.{s}");
        let mut h = x.clone();
        layernorm(&mut h, &f(&nm("ln1.weight")), &f(&nm("ln1.bias")));
        let q = lin(&f(&nm("attn_q.weight")), Some(&f(&nm("attn_q.bias"))), &h, E, E);
        let k = lin(&f(&nm("attn_k.weight")), Some(&f(&nm("attn_k.bias"))), &h, E, E);
        let v = lin(&f(&nm("attn_v.weight")), Some(&f(&nm("attn_v.bias"))), &h, E, E);
        let mut q = q; let mut k = k;
        // rope on head-major [head][token][96]? operate per token/head using NORM pairs
        for t in 0..n {
            let (py, px) = (t / gw, t % gw);
            for head in 0..16 {
                for d in (0..96).step_by(2) {
                    let pp = d / 2;
                    let posv = if pp < 24 { (px + 1) as f32 } else { (py + 1) as f32 };
                    let fi = if pp < 24 { pp } else { pp - 24 } as f32;
                    let theta = posv * (-(10000f32.ln()) * fi / 24.0).exp();
                    let (cs, sn) = (theta.cos(), theta.sin());
                    let a = q[t][head * 96 + d]; let b = q[t][head * 96 + d + 1];
                    q[t][head * 96 + d] = a * cs - b * sn;
                    q[t][head * 96 + d + 1] = b * cs + a * sn;
                    let a = k[t][head * 96 + d]; let b = k[t][head * 96 + d + 1];
                    k[t][head * 96 + d] = a * cs - b * sn;
                    k[t][head * 96 + d + 1] = b * cs + a * sn;
                }
            }
        }
        let global = (l + 1) % 4 == 0 || l == 49;
        let scale = 1.0f32 / 96f32.sqrt();
        let mut att = vec![vec![0f32; E]; n];
        for t in 0..n {
            let (ty, tx) = (t / gw, t % gw);
            for head in 0..16 {
                let qi = &q[t][head * 96..(head + 1) * 96];
                let mut scores = Vec::new();
                let mut keys = Vec::new();
                for j in 0..n {
                    let (jy, jx) = (j / gw, j % gw);
                    if !global && (tx / 32 != jx / 32 || ty / 32 != jy / 32) { continue; }
                    let kj = &k[j][head * 96..(head + 1) * 96];
                    let s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores.push(s); keys.push(j);
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for (s_i, &j) in ex.iter().zip(&keys) {
                    let p = s_i / sum;
                    for d in 0..96 { att[t][head * 96 + d] += p * v[j][head * 96 + d]; }
                }
            }
        }
        let o = lin(&f(&nm("attn_out.weight")), Some(&f(&nm("attn_out.bias"))), &att, E, E);
        for t in 0..n { for e in 0..E { x[t][e] += o[t][e]; } }
        let mut h = x.clone();
        layernorm(&mut h, &f(&nm("ln2.weight")), &f(&nm("ln2.bias")));
        let mut up = lin(&f(&nm("ffn_up.weight")), Some(&f(&nm("ffn_up.bias"))), &h, 8960, E);
        for t in 0..n { for i in 0..8960 { up[t][i] = gelu(up[t][i]); } }
        let dn = lin(&f(&nm("ffn_down.weight")), Some(&f(&nm("ffn_down.bias"))), &up, E, 8960);
        for t in 0..n { for e in 0..E { x[t][e] += dn[t][e]; } }
    }
    let post_w = f("v.post_ln.weight"); let post_b = f("v.post_ln.bias");
    layernorm(&mut x, &post_w, &post_b);
    let nx = gw / 2; let ny = gh / 2; let n_out = nx * ny;
    let mut ps = vec![vec![0f32; E * 4]; n_out];
    for oy in 0..ny {
        for ox in 0..nx {
            let o = oy * nx + ox;
            for ry in 0..2 {
                for rx in 0..2 {
                    let t = (oy * 2 + ry) * gw + ox * 2 + rx;
                    let s = ry * 2 + rx;
                    for c in 0..E { ps[o][c * 4 + s] = x[t][c]; }
                }
            }
        }
    }
    let a = lin(&f("mm.0.weight"), None, &ps, 4096, 6144);
    let a: Vec<Vec<f32>> = a.into_iter().map(|r| r.into_iter().map(gelu).collect()).collect();
    let b = lin(&f("mm.1.weight"), None, &a, 4096, 4096);
    let b: Vec<Vec<f32>> = b.into_iter().map(|r| r.into_iter().map(gelu).collect()).collect();
    let mut c = lin(&f("mm.2.weight"), None, &b, 6656, 4096);
    for row in &mut c {
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let r = 1.0 / (ss / 6656.0 + 1e-5).sqrt();
        for v in row.iter_mut() { *v *= r; }
    }
    Ok(c.into_iter().flatten().collect())
}

// Abramowitz & Stegun erf approximation is close enough for the CPU reference here.
fn erf(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    s * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * (-ax * ax).exp())
}

/// Long-context smoke test across the 2048-position local KV ring wrap: the same 2100-token prompt prefilled
/// in engine chunks and in caller-supplied 512-token chunks must agree, and a following decode step must work.
#[test]
fn muse_sliding_window_wrap() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    if std::env::var_os("MUSE_WRAP").is_none() { return Ok(()); }
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, 4096, None, &kv)?;
    let n = 2100usize;
    let toks: Vec<u32> = (0..n).map(|i| 100 + ((i * 37) % 10_000) as u32).collect();
    let a = e.prefill(&toks)?;
    assert!(a.iter().all(|v| v.is_finite()), "non-finite logits after wrapped prefill");
    e.reset()?;
    let mut b = Vec::new();
    for part in toks.chunks(512) {
        b = e.prefill(part)?;
    }
    let mut num = 0f64;
    let mut den = 0f64;
    for (x, y) in a.iter().zip(&b) {
        num += ((*x - *y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    let rel = (num / den.max(1e-30)).sqrt();
    eprintln!("wrap logits rel {rel:.3e}");
    let tol = match kv.as_str() { "f16" => 5e-3, "q8" => 2e-2, _ => 2e-1 };
    assert!(rel < tol, "wrapped/chunked logits relative error {rel:.3e} exceeds {tol} for {kv}");
    let l = e.step(123)?;
    assert!(l.iter().all(|v| v.is_finite()), "non-finite logits after wrapped decode step");
    Ok(())
}

#[test]
fn muse_vision_smoke() -> anyhow::Result<()> {
    let (Ok(gguf), Ok(mmproj)) = (std::env::var("MUSE_GGUF"), std::env::var("MUSE_MMPROJ")) else { return Ok(()) };
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let t0 = std::time::Instant::now();
    let mut e = engine::muse::Engine::load_with(&gguf, 4096, None, &kv)?;
    let v = engine::muse::vision::Vision::load(&mmproj)?;
    eprintln!("loaded model + vision in {:.1} s", t0.elapsed().as_secs_f64());
    let (w, h, raw) = if let Ok(p) = std::env::var("MUSE_IMAGE_RAW") {
        let w: usize = std::env::var("MUSE_IMAGE_W")?.parse()?;
        let h: usize = std::env::var("MUSE_IMAGE_H")?.parse()?;
        (w, h, std::fs::read(p)?)
    } else {
        let (w, h) = (28usize, 28usize);
        let mut rgb = vec![0u8; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                rgb[i] = (x * 255 / w.max(1)) as u8;
                rgb[i + 1] = (y * 255 / h.max(1)) as u8;
                rgb[i + 2] = 128;
            }
        }
        (w, h, rgb)
    };
    let t1 = std::time::Instant::now();
    let (nx, ny, emb) = e.encode_image(&v, &raw, w, h)?;
    eprintln!("encoded {w}x{h} -> {nx}x{ny} ({} values) in {:.2} s", emb.len(), t1.elapsed().as_secs_f64());
    if let Ok(p) = std::env::var("MUSE_VISION_OUT") {
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, std::mem::size_of_val(emb.as_slice())) };
        std::fs::write(p, bytes)?;
    }
    if let Ok(p) = std::env::var("MUSE_VISION_IN") {
        std::fs::write(p, &raw)?;
    }
    eprintln!("first: {:?} last: {:?}", &emb[..6], &emb[emb.len()-6..]);
    assert!(emb.iter().all(|x| x.is_finite()), "non-finite vision embedding");
    if std::env::var_os("MUSE_VISION_CPU").is_some() {
        let t2 = std::time::Instant::now();
        let r = vision_ref(&mmproj, [&raw, &raw], w, h)?;
        let mut num = 0f64; let mut den = 0f64; let mut maxd = 0f32;
        for (a, b) in emb.iter().zip(&r) {
            num += ((*a - *b) as f64).powi(2); den += (*b as f64).powi(2);
            maxd = maxd.max((*a - *b).abs());
        }
        let rel = (num / den.max(1e-30)).sqrt();
        eprintln!("vision CPU ref in {:.1} s: rel {rel:.3e}, max abs {maxd:.3e}; gpu {:?} cpu {:?}",
            t2.elapsed().as_secs_f64(), &emb[..4], &r[..4]);
        assert!(rel < 2e-2, "vision embeddings relative error {rel:.3e} exceeds 2e-2");
    }
    Ok(())
}

/// Pairs of a video's frames: each is encoded as if it were alone, and as the CPU does (MUSE_VISION_CPU=1). 42 patches high, so
/// that it has more than one window.
#[test]
fn muse_video_pairs() -> anyhow::Result<()> {
    let (Ok(gguf), Ok(mmproj)) = (std::env::var("MUSE_GGUF"), std::env::var("MUSE_MMPROJ")) else { return Ok(()) };
    let mut e = engine::muse::Engine::load_with(&gguf, 4096, None, "q4r")?;
    let v = engine::muse::vision::Vision::load(&mmproj)?;
    let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>()).sqrt();
    let (w, h) = (112, 588);
    let frame = |k: usize| -> Vec<u8> {
        (0..h * w).flat_map(|i| { let (y, x) = (i / w, i % w); [(x * 2 + 20 * k) as u8, (y / 3) as u8, if (x / 16 + y / 16 + k) % 2 == 0 { 220 } else { 30 }] }).collect()
    };
    let frames: Vec<_> = (0..6).map(frame).collect();
    let pairs: Vec<[&[u8]; 2]> = frames.chunks(2).map(|f| [&f[0][..], &f[1][..]]).collect();
    let all = e.encode_pairs(&v, &pairs, w, h)?;
    assert!(all.len() == 3 * 4 * 21 * v.dim && all.iter().all(|x| x.is_finite()));
    for (i, (p, got)) in pairs.iter().zip(all.chunks(all.len() / 3)).enumerate() {
        let alone = rel(got, &e.encode_pairs(&v, &[*p], w, h)?);
        eprintln!("pair {i}: {alone:.1e} from alone");
        assert!(alone < 1e-3);
    }
    let same = rel(&e.encode_pairs(&v, &[[&frames[0], &frames[0]]], w, h)?, &e.encode_image(&v, &frames[0], w, h)?.2);
    let (one, two) = all.split_at(all.len() / 3);
    eprintln!("a frame twice: {same:.1e} from an image; pairs differ by {:.1e}", rel(one, two));
    assert!(same < 1e-2);
    if std::env::var_os("MUSE_VISION_CPU").is_some() {
        let ([a, b], one_image) = (pairs[0], e.encode_image(&v, &frames[0], w, h)?.2);
        let swapped = e.encode_pairs(&v, &[[b, a]], w, h)?;
        let (cpu, image) = std::thread::scope(|s| {
            let image = s.spawn(|| vision_ref(&mmproj, [a, a], w, h));
            (vision_ref(&mmproj, [a, b], w, h), image.join().unwrap())
        });
        let cpu = cpu?;
        eprintln!("from the CPU's: an image {:.1e}, a pair {:.1e}, the wrong way round {:.1e}", rel(&one_image, &image?), rel(one, &cpu), rel(&swapped, &cpu));
        // rounding: images and pairs of real videos come to 0.2 to 5%, frames in the wrong order to 73%
        assert!(rel(one, &cpu) < 6e-2 && rel(&swapped, &cpu) > 0.3);
    }
    // a video's usual size, as many as go at once
    let (w, h) = (588, 336);
    let big = vec![90u8; 3 * w * h];
    let n = engine::muse::vision::Vision::pairs_at_once(w, h);
    for _ in 0..2 {
        let t = std::time::Instant::now();
        e.encode_pairs(&v, &vec![[&big[..], &big[..]]; n], w, h)?;
        eprintln!("{n} pairs of {w}x{h} in {:.2} s", t.elapsed().as_secs_f64());
    }
    Ok(())
}

/// MUSE_BENCH=1 (or a comma list of positions): one 262k-context allocation (q4r unless MUSE_KV), prefilled up to
/// 8k, 131k and ~262k positions; after each, 32 timed greedy decode steps, and with MUSE_DFLASH=<drafter gguf> 32 rounds
/// of a draft and a 16-token verify. Muse is dense, so synthetic tokens time like text.
#[test]
fn muse_bench() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(marks) = std::env::var("MUSE_BENCH") else { return Ok(()) };
    let marks: Vec<usize> = if marks == "1" { vec![8_192, 131_072, 262_144 - 64] } else {
        marks.split(',').map(|m| m.parse()).collect::<Result<_, _>>()?
    };
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, 262_144, std::env::var_os("MUSE_DFLASH").as_ref().map(|p| p.as_ref()), &kv)?;
    let tok = |i: usize| 100 + ((i * 37) % 10_000) as u32;
    let mut pos = 0usize;
    for target in marks {
        let toks: Vec<u32> = (pos..target).map(tok).collect();
        let t = std::time::Instant::now();
        let mut l = e.prefill(&toks)?;
        let dt = t.elapsed().as_secs_f64();
        eprintln!("prefill {pos}..{target}: {:.1} s, {:.0} tok/s", dt, toks.len() as f64 / dt);
        pos = target;
        let t = std::time::Instant::now();
        for _ in 0..32 {
            l = e.step(l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32)?;
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("decode at {pos}: {:.1} tok/s ({:.1} ms/token)", 32.0 / dt, dt * 1e3 / 32.0);
        pos += 32;
        if e.has_drafter() {
            let mut t = [0.0; 2];
            for _ in 0..32 {
                let t0 = std::time::Instant::now();
                e.draft(100)?;
                t[0] += t0.elapsed().as_secs_f64() * 1e3 / 32.0;
                e.verify(&[100; 16])?;
                t[1] += t0.elapsed().as_secs_f64() * 1e3 / 32.0;
                e.rewind(16);
            }
            eprintln!("round at {pos}: draft {:.1} ms, verify {:.1} ms", t[0], t[1] - t[0]);
        }
    }
    Ok(())
}

/// MUSE_RECALL=1 (or a comma list of lengths) with MUSE_TEXT=<file>: three pass phrases at 10%, 50% and 90% of one
/// 1M-token haystack of that text (repeated if it is shorter), then a question about each, answered greedily: each answer must
/// hold its phrase. q4r unless MUSE_KV. A 1M prefill takes about 12 minutes on an RX 9070.
#[test]
fn muse_recall() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(lens) = std::env::var("MUSE_RECALL") else { return Ok(()) };
    let lens: Vec<usize> = if lens == "1" { vec![1 << 20] } else { lens.split(',').map(|m| m.parse()).collect::<Result<_, _>>()? };
    let file = std::env::var("MUSE_TEXT").map_err(|_| anyhow::anyhow!("MUSE_RECALL needs MUSE_TEXT=<a text file>"))?;
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let tok = text::Tokenizer::from_gguf(&model::gguf::Gguf::open(&path)?)?;
    let text = tok.encode(&std::fs::read_to_string(file)?, false);
    anyhow::ensure!(!text.is_empty(), "MUSE_TEXT is empty");
    let mut e = engine::muse::Engine::load_with(&path, *lens.iter().max().unwrap(), None, &kv)?;
    let facts = [("red door", "BLUE-OTTER-4127"), ("green gate", "AMBER-FALCON-9053"), ("grey vault", "COPPER-LYNX-2716")];
    let mut failed = Vec::new();
    for len in lens {
        let needles: Vec<Vec<u32>> = facts.iter().map(|(what, phrase)| tok.encode(&format!("\nThe pass phrase for the {what} is {phrase}.\n"), false)).collect();
        let asks: Vec<Vec<u32>> = facts.iter()
            .map(|(what, _)| tok.encode(&format!("\n\nQuestion: what is the pass phrase for the {what}, mentioned above? Answer: The pass phrase for the {what} is"), false))
            .collect();
        const ANSWER: usize = 12;
        let most_ask = asks.iter().map(Vec::len).max().unwrap();
        anyhow::ensure!(most_ask + ANSWER <= 64, "a question and its answer must fit in a rewind");
        let hay = len - needles.iter().map(Vec::len).sum::<usize>() - most_ask - ANSWER;
        let mut t: Vec<u32> = (0..hay).map(|i| text[i % text.len()]).collect();
        // the deepest first, so that the others' places stay where they were
        for (needle, depth) in needles.iter().zip([0.1, 0.5, 0.9]).rev() {
            let at = (hay as f64 * depth) as usize;
            t.splice(at..at, needle.iter().copied());
        }
        e.reset()?;
        let t0 = std::time::Instant::now();
        e.prefill(&t)?;
        eprintln!("prefill {}: {:.0} s", t.len(), t0.elapsed().as_secs_f64());
        for ((what, phrase), ask) in facts.iter().zip(&asks) {
            let mut l = e.prefill(ask)?;
            let mut out = Vec::new();
            for _ in 0..ANSWER {
                let n = top(&l, 1)[0].0 as u32;
                out.push(n);
                l = e.step(n)?;
            }
            e.rewind(ask.len() + ANSWER);
            let s = tok.decode(&out);
            let ok = s.contains(phrase);
            eprintln!("len {len}, the {what}: {} {s:?}", if ok { "PASS" } else { "FAIL" });
            if !ok {
                failed.push(format!("{len} {what}"));
            }
        }
    }
    anyhow::ensure!(failed.is_empty(), "recall failed: {}", failed.join(", "));
    Ok(())
}

/// MUSE_DEC_LONG=n: decode attention against prefill attention at a long position: prefill n tokens then step one,
/// vs prefill all n + 1; the last logits must agree. Then 16 tokens in one step against one by one, on a ring that
/// rejected drafts have written to.
#[test]
fn muse_decode_matches_prefill() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(n) = std::env::var("MUSE_DEC_LONG") else { return Ok(()) };
    let n: usize = n.parse()?;
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, n + 64, None, &kv)?;
    let toks: Vec<u32> = (0..=n).map(|i| 100 + ((i * 37) % 10_000) as u32).collect();
    let a = e.prefill(&toks)?;
    e.reset()?;
    e.prefill(&toks[..n])?;
    let b = e.step(toks[n])?;
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(&b) {
        num += ((*x - *y) as f64).powi(2);
        den += (*x as f64).powi(2);
    }
    let rel = (num / den.max(1e-30)).sqrt();
    eprintln!("decode vs prefill at {n}: rel {rel:.3e}; top {:?} vs {:?}", top(&a, 3), top(&b, 3));
    assert!(rel < 5e-2, "decode/prefill logits relative error {rel:.3e}");
    let more = &toks[1..17];
    let one: Vec<Vec<f32>> = more.iter().map(|&t| e.step(t)).collect::<Result<_, _>>()?;
    for _ in 0..3 {
        e.rewind(16);
        e.verify(&[7; 16])?;
    }
    e.rewind(16);
    e.verify(more)?;
    for (i, a) in one.iter().enumerate() {
        let (num, den) = e.row(i).iter().zip(a).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
        let rel = (num / den).sqrt();
        eprintln!("verify row {i}: rel {rel:.3e}");
        // only by rounding: a tile of 64 keys has one int8 scale, which keys that a token does not see take part in
        assert!(rel < loose(2e-1), "verify row {i} is off by {rel:.3e}");
    }
    Ok(())
}

/// MUSE_TREE=n: after n tokens, a step of 32 tokens must score like two of 16; a path through a draft tree must score like plain steps down it (closer than the same
/// tokens run as a chain do), also after `accept`, for the drafter too (MUSE_DFLASH). What is off the path must
/// change no more than the rounding.
#[test]
fn muse_tree_matches_steps() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(n) = std::env::var("MUSE_TREE") else { return Ok(()) };
    let n: usize = n.parse()?;
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, n + 64, std::env::var_os("MUSE_DFLASH").as_ref().map(|p| p.as_ref()), &kv)?;
    let tok = |i: usize| 100 + ((i * 37) % 10_000) as u32;
    e.prefill(&(0..n).map(tok).collect::<Vec<_>>())?;
    let rel = |a: &[f32], b: &[f32]| {
        let (num, den) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
        (num / den).sqrt()
    };
    // two paths whose tokens alternate, from a shared root; the odd one is accepted up to node 13
    let way: Vec<usize> = std::iter::once(0).chain((0..7).map(|i| 2 * i + 1)).collect();
    let parents: Vec<usize> = (0..16usize).map(|i| i.saturating_sub(2)).collect();
    let after = |e: &mut engine::muse::Engine| -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        let mut drafts = Vec::new();
        if e.has_drafter() {
            e.draft(100)?;
            drafts = (0..15).flat_map(|i| { let (ids, s) = e.draft_scores(0, i, 100); ids.into_iter().chain(s.map(f32::to_bits)) }).collect();
        }
        // (not any token: after some, like 5, rounding alone moves the logits by 40%, against the CPU's too)
        Ok((drafts, e.step(9281)?))
    };
    let wide: Vec<u32> = (0..32).map(|i| tok(n + 1000 + 91 * i)).collect();
    e.verify(&wide)?;
    let all: Vec<Vec<f32>> = (0..32).map(|i| e.row(i).to_vec()).collect();
    e.accept(20)?;
    assert_eq!(&e.tokens()[n..], &wide[..21]);
    let on = e.step(wide[21])?;
    e.rewind(22);
    for (c, half) in wide.chunks(16).enumerate() {
        e.verify(half)?;
        let off: Vec<f64> = (0..16).map(|i| rel(&all[16 * c + i], e.row(i))).collect();
        eprintln!("32 tokens to 16: {off:.3?}");
        assert!(off.iter().all(|&r| r < loose(0.15)));
        if c == 1 { assert!(rel(&on, e.row(5)) < loose(0.15)); }
    }
    e.rewind(32);
    let mut want: Vec<Vec<f32>> = way.iter().map(|&i| e.step(tok(n + 1000 + 91 * i))).collect::<Result<_, _>>()?;
    want.push(after(&mut e)?.1);
    e.rewind(way.len() + 1);
    let mut runs = Vec::new();
    for other in [1000, 5000] {
        let toks: Vec<u32> = (0..16).map(|i| tok(n + if way.contains(&i) { 1000 } else { other } + 91 * i)).collect();
        e.verify(&toks)?;
        let chain: Vec<f64> = way.iter().zip(&want).map(|(&i, w)| rel(e.row(i), w)).collect();
        e.rewind(16);
        e.verify_tree(&toks, &parents)?;
        let mut got: Vec<Vec<f32>> = way.iter().map(|&i| e.row(i).to_vec()).collect();
        e.accept(13)?;
        assert_eq!(&e.tokens()[n..], way.iter().map(|&i| toks[i]).collect::<Vec<_>>());
        let (drafts, last) = after(&mut e)?;
        got.push(last);
        e.rewind(way.len() + 1);
        let tree: Vec<f64> = got.iter().zip(&want).map(|(a, w)| rel(a, w)).collect();
        eprintln!("rel to steps: tree {tree:.3?}\n           as a chain {chain:.3?}");
        runs.push((got, drafts, tree, chain));
    }
    // only by rounding: attention quantizes a tile of 64 keys alike, whether or not a token sees them all
    let off: Vec<f64> = runs[0].0.iter().zip(&runs[1].0).map(|(a, b)| rel(a, b)).collect();
    eprintln!("off the path: {off:.3?}");
    assert!(off.iter().all(|&r| r < loose(0.15)), "logits depend on tokens off the path: {off:.3?}");
    for (i, (a, b)) in runs[0].1.chunks(32).zip(runs[1].1.chunks(32)).enumerate() {
        let same = a[..16].iter().filter(|id| b[..16].contains(id)).count();
        assert!(same >= 13, "drafts depend on tokens off the path: {same} of 16 at {i}");
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    // at long context the chain's error drowns in rounding
    assert!(n > 256 || mean(&runs[0].2) < mean(&runs[0].3) / 2.0);
    Ok(())
}

/// Prompt-cache snapshot: save after a 2100-token prefix, overwrite the whole local ring with other tokens (and a
/// decode step), restore, continue; the logits must equal a fresh prefix + continuation with the same chunking.
#[test]
fn muse_snapshot_restore() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    if std::env::var_os("MUSE_SNAP").is_none() { return Ok(()); }
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, 8192, std::env::var_os("MUSE_DFLASH").as_ref().map(|p| p.as_ref()), &kv)?;
    let seq = |n: usize, m: usize| -> Vec<u32> { (0..n).map(|i| 100 + ((i * m) % 10_000) as u32).collect() };
    let (prefix, other, cont) = (seq(2100, 37), seq(2100, 53), seq(64, 71));
    e.prefill(&prefix)?;
    e.save()?;
    e.prefill(&other)?;
    e.step(123)?;
    e.restore()?;
    assert_eq!(e.tokens(), &prefix[..]);
    // the drafter's cache is part of it
    let drafts = |e: &mut engine::muse::Engine| -> anyhow::Result<Vec<_>> {
        if !e.has_drafter() { return Ok(Vec::new()); }
        e.draft(100)?;
        Ok((0..15).map(|i| e.draft_scores(0, i, 100)).collect())
    };
    let a = e.prefill(&cont)?;
    let da = drafts(&mut e)?;
    e.reset()?;
    assert_eq!(e.saved(), None);
    e.prefill(&prefix)?;
    let b = e.prefill(&cont)?;
    assert!(da == drafts(&mut e)?, "restored drafts differ");
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!("snapshot restore max logit diff {diff:e}");
    assert!(diff == 0.0, "restored logits differ from a fresh prefill by {diff:e}");
    Ok(())
}

/// Prompt cache over several conversations (MUSE_SNAP=1): one that another replaced, one that branches off early, and
/// one cut back to a snapshot must all continue with the logits of a fresh prefill.
#[test]
fn muse_conversations() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    if std::env::var_os("MUSE_SNAP").is_none() { return Ok(()); }
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_with(&path, 32768, None, &kv)?;
    let seq = |n: usize, m: usize| -> Vec<u32> { (0..n).map(|i| 100 + ((i * m) % 10_000) as u32).collect() };
    let (system, a, b, more) = (seq(3000, 37), seq(6000, 53), seq(5000, 71), seq(64, 91));
    let a = [&system[..], &a, &more].concat();
    let b = [&system[..], &b, &more].concat();
    // the cuts keep the chunks, and so the rounding, the same
    let run = |e: &mut engine::muse::Engine, ids: &[u32], want: usize| -> anyhow::Result<Vec<f32>> {
        let from = e.resume(ids, &[], 0)?;
        assert_eq!(from, want);
        if from == 0 {
            e.prefill(&ids[..3000])?;
            e.save()?;
        }
        if from < ids.len() - 64 {
            e.prefill(&ids[from.max(3000)..ids.len() - 64])?;
            e.save()?;
        }
        e.prefill(&ids[ids.len() - 64..])
    };
    let la = run(&mut e, &a, 0)?;
    let lb = run(&mut e, &b, 3000)?;
    assert!(run(&mut e, &a, 9000)? == la, "a parked conversation differs");
    assert!(run(&mut e, &b, 8000)? == lb, "the branch differs");
    // tokens past the snapshot are dropped, and far back only the system prompt is left
    for t in 0..70 {
        e.step(t)?;
    }
    assert!(run(&mut e, &b, 8000)? == lb, "a cut back conversation differs");
    e.reset()?;
    assert!(run(&mut e, &a, 9000)? == la, "a parked conversation differs after a reset");
    // a parked conversation keeps all its snapshots
    e.reset()?;
    for c in a.chunks(1000) {
        e.prefill(c)?;
        e.save()?;
    }
    assert_eq!(e.resume(&[&system[..], &more].concat(), &[], 0)?, 3000);
    assert_eq!(e.reusable(&[&a[..7100], &more].concat(), &[]), 7000);
    // with all snapshots taken, parking must not drop the one gone back to
    e.reset()?;
    for c in a[..8000].chunks(500) {
        e.prefill(c)?;
        e.save()?;
    }
    e.prefill(&a[8000..])?;
    assert_eq!(e.resume(&[&a[..1200], &more].concat(), &[], 0)?, 1000);
    eprintln!("conversations: ok");
    Ok(())
}

/// MUSE_SESSIONS=n: four sessions with n + 0..4 tokens each must draft and verify together as they do alone, trees and
/// their accepted paths included: the logits are bit-identical.
#[test]
fn muse_sessions() -> anyhow::Result<()> {
    use engine::muse::{Part, Tree};
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(n) = std::env::var("MUSE_SESSIONS") else { return Ok(()) };
    let n: usize = n.parse()?;
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_sessions(&path, n + 1024, std::env::var_os("MUSE_DFLASH").as_ref().map(|p| p.as_ref()), &kv, 4, 4 * (n + 1024))?;
    let toks = |s: usize, n: usize| -> Vec<u32> { (0..n).map(|i| 100 + ((i * [37, 53, 71, 91][s] + s) % 10_000) as u32).collect() };
    for s in 0..4 {
        // the later ones make the first ones move
        assert!(s == 0 || e.add_session()?);
        e.select(s);
        e.prefill(&toks(s, n + s))?;
    }
    let parents = [0usize, 0, 0, 1, 1, 2, 3, 6];
    let steps: Vec<Vec<u32>> = (0..4).map(|s| toks(s, 40 + s)[32..32 + parents.len()].to_vec()).collect();
    let rows = |e: &mut engine::muse::Engine| -> Vec<Vec<f32>> { (0..parents.len()).map(|i| e.row(i).to_vec()).collect() };
    let mut worst = 0f64;
    let mut check = |a: &[Vec<f32>], b: &[Vec<f32>], what: &str| {
        for (a, b) in a.iter().zip(b) {
            let (num, den) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
            worst = worst.max((num / den).sqrt());
        }
        eprintln!("{what}: worst rel {worst:.2e}");
        assert!(worst == 0.0, "{what}");
    };
    // two rounds, so that the second reads what the first one's accepted paths left
    let mut alone = Vec::new();
    for s in 0..4 {
        e.select(s);
        for r in 0..2 {
            let scores = if e.has_drafter() { e.draft(steps[s][0])?; (0..15).map(|i| { let (id, x) = e.draft_scores(s, i, 5); let mut v: Vec<_> = id.into_iter().zip(x).collect(); v.sort_by_key(|v| v.0); v }).collect() } else { Vec::new() };
            e.verify_tree(&steps[s], &parents)?;
            alone.push((scores, rows(&mut e)));
            e.accept(if r == 0 { 7 } else { 5 })?;
        }
        e.rewind(e.tokens().len() - n - s);
    }
    for r in 0..2 {
        if e.has_drafter() {
            e.draft_all(&[0, 1, 2, 3].map(|s| (s, steps[s][0])))?;
        }
        let parts: Vec<Part> = (0..4).map(|session| Part { session, toks: &steps[session], parents: Tree::new(&parents) }).collect();
        e.verify_all(&parts)?;
        for s in 0..4 {
            e.select(s);
            let (scores, want) = &alone[2 * s + r];
            for (i, old) in scores.iter().enumerate() {
                let (id, x) = e.draft_scores(s, i, 5);
                let same = id.iter().zip(x).filter(|(id, x)| old.iter().any(|o| o.0 == **id && (o.1 - x).abs() < 2.0)).count();
                assert!(same >= 12, // more than 32 rows add up in another order, which grows along the block
                     "session {s} round {r}: drafts differ at {i}: {same} of 16");
            }
            let got = rows(&mut e);
            check(&got, want, &format!("session {s} round {r}"));
            e.accept(if r == 0 { 7 } else { 5 })?;
        }
    }
    // pieces of two prompts in the same step as two sessions' trees: all as if alone
    let near = |a: &[f32], b: &[f32], what: &str| {
        let (num, den) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
        let rel = (num / den).sqrt();
        eprintln!("{what}: rel {rel:.2e}");
        rel
    };
    let prompts = [toks(2, 700), toks(3, 170)];
    let mut want = Vec::new();
    for s in 0..4 {
        e.select(s);
        e.save()?;
        if s < 2 {
            e.verify_tree(&steps[s], &parents)?;
            want.push(rows(&mut e));
            e.accept(0)?;
        } else {
            e.prefill(&prompts[s - 2])?;
            want.push(vec![e.step(7)?]);
        }
        e.restore()?;
    }
    let part = |session: usize, toks, parents| Part { session, toks, parents };
    // more than 32 rows only add up in another order: how much that alone does
    let long: Vec<Vec<u32>> = (2..4).map(|s| toks(s, 32)).collect();
    let mut noise = 0f64;
    e.verify_all(&[part(2, &long[0][..], engine::muse::CHAIN), part(0, &steps[0][..], Tree::new(&parents)), part(1, &steps[1][..], Tree::new(&parents))])?;
    for s in 0..3 {
        e.select(s);
        if s < 2 {
            rows(&mut e).iter().zip(&want[s]).enumerate().for_each(|(i, (a, b))| noise = noise.max(near(a, b, &format!("order only, session {s} row {i}"))));
        }
        e.accept(0)?;
        e.restore()?;
    }
    e.verify_with(&[part(2, &prompts[0][..], engine::muse::CHAIN), part(3, &prompts[1][..], engine::muse::CHAIN)], &[0, 1].map(|s| part(s, &steps[s][..], Tree::new(&parents))))?;
    for s in 0..2 {
        e.select(s);
        rows(&mut e).iter().zip(&want[s]).enumerate().for_each(|(i, (a, b))| assert!(near(a, b, &format!("beside prompts, session {s} row {i}")) < 2.0 * noise));
        e.accept(0)?;
    }
    for s in 2..4 {
        e.select(s);
        assert!(near(&e.step(7)?, &want[s][0], &format!("after a shared step, prompt {s}")) < noise);
    }
    // sessions that share a prefix, some of it in the same memory: they score alike, and go on without disturbing the others
    for s in 1..4 {
        e.select(s);
        e.reset()?;
    }
    e.select(0);
    e.rewind(e.tokens().len() - n);
    let ids = [&toks(0, n)[..], &[7]].concat();
    for s in 1..4u32 {
        assert_eq!(e.resume(&ids, &[], (1 << s) - 1)?, n);
    }
    let mut last: Vec<Vec<Vec<f32>>> = Vec::new();
    for r in 0..2 {
        for order in [[0, 1, 2, 3], [3, 1, 0, 2]] {
            let parts: Vec<Part> = order.iter().map(|&session| Part { session, toks: &steps[(session + r) % 2], parents: Tree::new(&parents) }).collect();
            e.verify_all(&parts)?;
            let now: Vec<_> = (0..4).map(|s| { e.select(s); rows(&mut e) }).collect();
            check(&now[2], &now[0], &format!("fork 2, round {r}"));
            check(&now[3], &now[1], &format!("fork 3, round {r}"));
            if order[0] == 3 {
                (0..4).for_each(|s| check(&now[s], &last[s], &format!("fork {s} again")));
            }
            last = now;
            for s in 0..4 {
                e.select(s);
                let new = e.tokens().len() - parents.len();
                e.accept(5)?;
                if order[0] == 0 {
                    e.rewind(e.tokens().len() - new);
                } else {
                    // the next step scans its keys in any order, too
                    e.save()?;
                    e.restore()?;
                }
            }
        }
    }
    // one that goes back into the shared part and on from there gets memory of its own
    if n > 32768 {
        let ids = [&ids[..16384], &[9]].concat();
        let mut go = |s: usize| -> anyhow::Result<Vec<f32>> {
            assert_eq!(e.resume(&ids, &[], 15 - (1 << s))?, 16384);
            e.step(9)
        };
        let want = go(2)?;
        assert!(go(0)? == want, "back in a shared cache");
        let parts: Vec<Part> = [1, 3].iter().map(|&session| Part { session, toks: &steps[0], parents: Tree::new(&parents) }).collect();
        e.verify_all(&parts)?;
        let [a, b] = [1, 3].map(|s| { e.select(s); rows(&mut e) });
        check(&a, &b, "forks after that");
        e.select(1);
        e.accept(0)?;
        e.rewind(1);
        e.verify_tree(&steps[0], &parents)?;
        check(&rows(&mut e), &a, "a fork after that, alone");
    }
    Ok(())
}

/// MUSE_BATCH=positions: rounds of 1 to 4 sessions, each with that context, by drafted rows per session. Attention's time
/// depends on the text: MUSE_TEXT=<file> has real one.
#[test]
fn muse_batch_bench() -> anyhow::Result<()> {
    use engine::muse::{Part, Tree};
    let Ok(path) = std::env::var("MUSE_GGUF") else { return Ok(()) };
    let Ok(marks) = std::env::var("MUSE_BATCH") else { return Ok(()) };
    let kv = std::env::var("MUSE_KV").unwrap_or_else(|_| "q4r".into());
    let mut e = engine::muse::Engine::load_sessions(&path, 262_144, std::env::var_os("MUSE_DFLASH").as_ref().map(|p| p.as_ref()), &kv, 4, 4 * 262_144)?;
    while e.add_session()? {}
    assert_eq!(e.sessions(), 4);
    let text = match std::env::var("MUSE_TEXT") {
        Ok(f) => text::Tokenizer::from_gguf(&model::gguf::Gguf::open(&path)?)?.encode(&std::fs::read_to_string(f)?, false),
        Err(_) => (0..262_144).map(|i| 100 + ((i * 37) % 10_000) as u32).collect(),
    };
    let mut toks: Vec<u32> = Vec::new();
    for mark in marks.split(',').map(|m| m.parse::<usize>().unwrap()) {
        let from = toks.len();
        toks.extend(&text[from..mark]);
        for s in 1..4 {
            e.select(s);
            e.reset()?;
        }
        e.select(0);
        let t = std::time::Instant::now();
        e.prefill(&toks[from..])?;
        eprintln!("prefill {from}..{mark}: {:.0} tok/s", (mark - from) as f64 / t.elapsed().as_secs_f64());
        let ids = [&toks[..], &[5]].concat();
        for s in 1..4u32 {
            assert_eq!(e.resume(&ids, &[], (1 << s) - 1)?, mark);
        }
        eprintln!("4 x {mark}:");
        for sessions in 1..=4 {
            let mut line = format!("  {sessions} sessions:");
            for rows in [8usize, 12, 16, 24, 32].into_iter().filter(|r| r * sessions <= engine::muse::ROWS) {
                let parents: Vec<usize> = (0..rows).map(|i| i.saturating_sub(1 + i % 2)).collect();
                let step = &text[mark..mark + rows];
                let parts: Vec<Part> = (0..sessions).map(|session| Part { session, toks: step, parents: Tree::new(&parents) }).collect();
                let lasts: Vec<(usize, u32)> = (0..sessions).map(|s| (s, 100)).collect();
                let mut t = [0.0; 2];
                const N: usize = 12;
                for i in 0..N + 2 {
                    let t0 = std::time::Instant::now();
                    e.stage(&(0..sessions).collect::<Vec<_>>())?;
                    if e.has_drafter() { e.draft_all(&lasts)?; }
                    let t1 = std::time::Instant::now();
                    e.verify_all(&parts)?;
                    if i >= 2 {
                        t[0] += (t1 - t0).as_secs_f64() * 1e3 / N as f64;
                        t[1] += t1.elapsed().as_secs_f64() * 1e3 / N as f64;
                    }
                    for s in 0..sessions {
                        e.select(s);
                        e.accept(0)?;
                        e.rewind(1);
                    }
                }
                line += &format!("  {rows} rows: draft {:.1} + verify {:.1} ms", t[0], t[1]);
            }
            eprintln!("{line}");
        }
    }
    Ok(())
}
