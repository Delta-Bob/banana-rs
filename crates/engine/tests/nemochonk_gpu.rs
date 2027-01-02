//! NemoChonk against llama.cpp. Set NEMOCHONK_GGUF, and NEMOCHONK_REF to a text file with, for each prompt, a line of token ids, a line
//! of greedy continuation ids, and per continued token a line of its top `id:logprob`.

use std::time::Instant;

#[test]
fn nemochonk_matches_llama_cpp() -> anyhow::Result<()> {
    let (Ok(path), Ok(refs)) = (std::env::var("NEMOCHONK_GGUF"), std::env::var("NEMOCHONK_REF")) else { return Ok(()) };
    let kv = std::env::var("NEMOCHONK_KV").unwrap_or_else(|_| "f16".into());
    let ids = |l: &str| l.split_whitespace().map(|t| t.parse().unwrap()).collect::<Vec<u32>>();
    let refs = std::fs::read_to_string(refs)?;
    let mut lines = refs.lines();
    let tok = text::Tokenizer::from_gguf(&model::gguf::Gguf::open(&path)?)?;
    let t = Instant::now();
    let mut e = engine::nemochonk::Engine::load_with(path, 8192, &kv, std::env::var_os("NEMOCHONK_MTP").as_ref().map(|p| p.as_ref()))?;
    eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    while let Some(prompt) = lines.next() {
        let (prompt, next) = (ids(prompt), ids(lines.next().unwrap()));
        assert_eq!(tok.encode(&tok.decode(&prompt), true), prompt, "llama.cpp's tokens");
        e.reset()?;
        let t = Instant::now();
        let mut logits = e.prefill(&prompt)?;
        let prefill = prompt.len() as f64 / t.elapsed().as_secs_f64();
        let (mut same, mut kl) = (0, 0f64);
        let (t, w) = (Instant::now(), e.waits);
        for &tok in &next {
            let top: Vec<(usize, f64)> = lines.next().unwrap().split_whitespace().map(|x| {
                let (i, p) = x.split_once(':').unwrap();
                (i.parse().unwrap(), p.parse().unwrap())
            }).collect();
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            same += (logits[tok as usize] == max) as usize;
            let z = max as f64 + logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln();
            kl += top.iter().map(|&(i, p)| p.exp() * (p - (logits[i] as f64 - z))).sum::<f64>();
            logits = e.step(tok)?;
        }
        let (n, dt) = (next.len(), t.elapsed().as_secs_f64());
        kl /= n as f64;
        eprintln!("{} tokens: {same} of {n} greedy tokens agree, KL {kl:.4}; prefill {prefill:.0} tok/s, decode {:.1} tok/s, experts {:.1}% in VRAM", prompt.len(), n as f64 / dt, 100.0 * e.cache_hit_rate());
        eprintln!("  experts read from the file, copied back to RAM: {:?}", e.moves());
        eprintln!("  decode waits (ms a token): routes {:.2}, experts {:.2}", (e.waits[0] - w[0]) * 1e3 / n as f64, (e.waits[1] - w[1]) * 1e3 / n as f64);
        for (l, ms, _) in e.profile()? {
            eprintln!("  {ms:7.3} ms {l}");
        }
        if e.has_mtp() {
            let best = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
            let n = 96;
            e.reset()?;
            let mut plain = vec![best(&e.prefill(&prompt)?)];
            while plain.len() < n {
                plain.push(best(&e.step(plain[plain.len() - 1])?));
            }
            e.reset()?;
            let mut out = vec![best(&e.prefill(&prompt)?)];
            let (mut new, mut steps, mut took) = (1, 0, 0);
            let t = Instant::now();
            while out.len() < n {
                let (scores, ids) = e.draft(&out[out.len() - new..])?;
                let d = ids[best(scores) as usize];
                let l = e.verify_view(&[out[out.len() - 1], d])?;
                let v = l.len() / 2;
                let (a, b) = (best(&l[..v]), best(&l[v..]));
                steps += 1;
                out.push(a);
                new = 1;
                if a == d {
                    out.push(b);
                    (new, took) = (2, took + 1);
                } else {
                    e.rewind(1);
                }
            }
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!("  drafting: {took} of {steps} accepted, {:.1} tok/s; the first {same} of {n} tokens as without", (out.len() - 1) as f64 / t.elapsed().as_secs_f64());
            assert!(same == n, "drafting changes the output");
            assert!(took * 10 >= steps * 4, "bad drafts");
            // steps of three whose drafts are right, right up to the last, and wrong, each also after the others; and real second drafts
            e.reset()?;
            let mut out = vec![best(&e.prefill(&prompt)?)];
            let (mut new, mut seconds, mut right) = (1, 0, 0);
            for round in 0.. {
                let at = out.len();
                if at + 3 > plain.len() {
                    break;
                }
                let d = { let (l, ids) = e.draft(&out[at - new..])?; ids[best(l) as usize] };
                let d2 = { let (l, ids) = e.draft_next(d, new)?; ids[best(l) as usize] };
                if d == plain[at] {
                    (seconds, right) = (seconds + 1, right + (d2 == plain[at + 1]) as usize);
                }
                let wrong = |t: u32| if t == 1000 { 1001 } else { 1000 };
                let drafts = match [0, 1, 2, 0, 2, 1, 1, 2, 2][round % 9] {
                    0 => [plain[at], plain[at + 1]],
                    1 => [plain[at], wrong(plain[at + 1])],
                    _ => [wrong(plain[at]), plain[at + 1]],
                };
                let l = e.verify_view(&[out[at - 1], drafts[0], drafts[1]])?;
                let v = l.len() / 3;
                let chosen: Vec<u32> = l.chunks(v).map(best).collect();
                let took = drafts.iter().zip(&chosen).take_while(|(a, b)| a == b).count();
                out.extend(&chosen[..=took]);
                new = took + 1;
                if took < 2 {
                    e.rewind(2 - took);
                }
            }
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!("  steps of three: the first {same} of {} tokens as without; {right} of {seconds} second drafts right", out.len());
            assert!(same == out.len().min(n), "steps of three change the output");
            assert!(right * 10 >= seconds * 3, "bad second drafts");
            // steps of three whose drafts come from elsewhere: the block drafts after them as if it had drafted all along
            let mut all = [Vec::new(), Vec::new()];
            for (skips, all) in [false, true].into_iter().zip(&mut all) {
                e.reset()?;
                e.prefill(&prompt)?;
                let (mut at, mut new) = (1, 1);
                for round in 0.. {
                    if at + 3 > plain.len() {
                        break;
                    }
                    if round % 4 == 3 {
                        all.push(e.draft(&plain[at - new..at])?.0.iter().map(|l| l.to_bits()).collect::<Vec<_>>());
                    } else if skips {
                        e.skip_draft(&plain[at - new..at])?;
                    } else {
                        e.draft(&plain[at - new..at])?;
                    }
                    // (every other step takes back its last draft)
                    e.verify_view(&plain[at - 1..at + 2])?;
                    e.rewind(round % 2);
                    new = 3 - round % 2;
                    at += new;
                }
            }
            assert!(!all[0].is_empty() && all[0] == all[1], "skipped drafts change later ones");
        }
        assert!(kl < 0.05 && same * 10 >= n * 8, "NemoChonk differs from llama.cpp");
    }
    Ok(())
}

/// Set NEMOCHONK_MMPROJ, and NEMOCHONK_IMAGES to raw RGB files `name_WxH.rgb` (comma-separated), each with a `name.emb` that
/// llama.cpp wrote for it (MTMD_DEBUG_EMBEDDINGS=name.emb llama-mtmd-cli).
#[test]
fn nemochonk_vision_matches_llama_cpp() -> anyhow::Result<()> {
    use engine::nemochonk::vision::{Vision, tokens};
    let (Ok(path), Ok(mmproj), Ok(images)) = (std::env::var("NEMOCHONK_GGUF"), std::env::var("NEMOCHONK_MMPROJ"), std::env::var("NEMOCHONK_IMAGES")) else { return Ok(()) };
    let mut e = engine::nemochonk::Engine::load_with(path, 8192, "q4r", None)?;
    let v = Vision::load(mmproj)?;
    for file in images.split(',') {
        let (name, size) = file.trim_end_matches(".rgb").rsplit_once('_').unwrap();
        let (w, h) = size.split_once('x').unwrap();
        let (w, h, rgb) = (w.parse()?, h.parse()?, std::fs::read(file)?);
        let t = Instant::now();
        let got = e.encode_image(&v, &rgb, w, h)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let raw = std::fs::read(format!("{name}.emb"))?;
        let want: Vec<f32> = raw[8..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!((got.len(), got.len() / 3072), (want.len(), tokens(w, h)), "size");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum::<f64>();
        let mut cos: Vec<f64> = got.chunks(3072).zip(want.chunks(3072)).map(|(a, b)| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()).collect();
        cos.sort_by(f64::total_cmp);
        let mean = cos.iter().sum::<f64>() / cos.len() as f64;
        eprintln!("{w} x {h}: {} tokens in {ms:.0} ms; cosine with llama.cpp's: mean {mean:.5}, least {:.5}, 1st percentile {:.5}", cos.len(), cos[0], cos[cos.len() / 100]);
        assert!(mean > 0.99, "the image embeddings differ from llama.cpp's");
    }
    Ok(())
}
