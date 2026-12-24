//! The half-size KV cache (`--kv q2r`): the global layers keep the newest `HOT` positions as q4, in a ring, and older ones
//! at half its size (kv_half.glsl). What that takes was fitted to this model's keys, values and queries.

use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;
use vk::{Buffer, Context};

use crate::blocks::{HALF_PARAMS, HD};
use crate::pack::Packer;
use model::quant::{f16_to_f32, f32_to_f16};

/// At least this many of the newest positions stay q4.
pub const HOT: usize = 4096;
/// Positions move in batches of this many: a tile of the attention.
const TILE: usize = 64;
/// Per global layer: A of K's two heads and V's [HD][HD], G of K's as f16; mu of all four [HD], g0 of K's as f32.
static FIT: &[u8] = include_bytes!("half.bin");
const LAYER: usize = 6 * 2 * HD * HD + 6 * 4 * HD;

/// The first position that a session at `pos` keeps as q4.
pub fn cold(pos: usize) -> usize {
    pos.saturating_sub(HOT) / TILE * TILE
}

/// Slots of a ring that a chunk goes to while the positions before it are still there.
pub fn slots(chunk: usize) -> usize {
    (HOT + TILE + chunk).next_multiple_of(TILE)
}

/// The parameters of all `layers`, `4 * HALF_PARAMS` bytes each.
pub fn upload(ctx: &Arc<Context>, layers: usize) -> Result<Buffer> {
    assert!(FIT.len() == layers * LAYER);
    let words: Vec<f32> = FIT.par_chunks(LAYER).flat_map_iter(|l| {
        let (mats, vecs) = l.split_at(6 * 2 * HD * HD);
        let mat = |i: usize| -> Vec<f64> { mats[i * 2 * HD * HD..][..2 * HD * HD].chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect() };
        let vec = |i: usize| vecs[i * 4 * HD..][..4 * HD].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let mut out = Vec::with_capacity(HALF_PARAMS);
        for i in 0..4 {
            let (a, key) = (mat(i), i < 2);
            let (inv, g) = (invert(&a), if key { mat(4 + i) } else { vec![0.0; HD * HD] });
            out.extend(f16s(&if key { inv } else { transpose(&inv) }));
            out.extend(f16s(&transpose(&a)));
            out.extend(f16s(&g));
            out.extend(vec(i));
            if key { out.extend(vec(4 + i)) } else { out.extend([0.0; HD]) }
            out.push((0..HD).map(|k| g[k * HD + k]).sum::<f64>() as f32 / HD as f32);
            out.resize((i + 1) * HALF_PARAMS / 4, 0.0);
        }
        out
    }).collect();
    let mut pk = Packer::new();
    pk.f32s(&words);
    pk.upload(ctx)
}

/// Those of global layer `g`.
pub fn params(all: &Buffer, g: usize) -> u64 {
    all.addr + (g * 4 * HALF_PARAMS) as u64
}

/// As f16, two to a word.
fn f16s(m: &[f64]) -> impl Iterator<Item = f32> {
    m.chunks_exact(2).map(|v| f32::from_bits(f32_to_f16(v[0] as f32) as u32 | (f32_to_f16(v[1] as f32) as u32) << 16))
}

fn transpose(m: &[f64]) -> Vec<f64> {
    (0..HD * HD).map(|i| m[i % HD * HD + i / HD]).collect()
}

/// Gauss-Jordan elimination with row pivots.
fn invert(m: &[f64]) -> Vec<f64> {
    let n = 2 * HD;
    let mut a: Vec<f64> = (0..HD * n).map(|i| if i % n < HD { m[i / n * HD + i % n] } else { (i % n - HD == i / n) as u8 as f64 }).collect();
    for c in 0..HD {
        let p = (c..HD).max_by(|&x, &y| a[x * n + c].abs().total_cmp(&a[y * n + c].abs())).unwrap();
        (0..n).for_each(|k| a.swap(c * n + k, p * n + k));
        let d = a[c * n + c];
        let row: Vec<f64> = a[c * n..(c + 1) * n].iter().map(|v| v / d).collect();
        for r in 0..HD {
            let f = a[r * n + c];
            if r != c && f != 0.0 {
                a[r * n..(r + 1) * n].iter_mut().zip(&row).for_each(|(x, y)| *x -= f * y);
            }
        }
        a[c * n..(c + 1) * n].copy_from_slice(&row);
    }
    a.chunks_exact(n).flat_map(|r| r[HD..].to_vec()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::{Blocks, CHAIN, HALF_BYTES, HALF_ROW, KV_Q4, Keys, Step};
    use crate::muse::{HQ, NHEAD, NQKV, SHAPE};
    use vk::{Cmd, Mem};

    /// Decodes a record: 4 positions of z.
    fn decode(r: &[u32], levels: &[f32]) -> [[f64; HD]; 4] {
        let rate = [[3, 2], [2, 2], [2, 2], [2, 1]];
        let mut z = [[0.0; HD]; 4];
        for (b, rates) in rate.iter().enumerate() {
            for (h, &n) in rates.iter().enumerate() {
                let i = 2 * b + h;
                let scale = f16_to_f32((r[i / 2] >> (16 * (i % 2))) as u16) as f64;
                let mut state = 0;
                for d in (0..HD / 2).rev() {
                    let w = &r[4 + d / 8 * 4..][..4];
                    let field = match i { 0 => w[0], 7 => w[0] >> 24, 1 => w[2] >> 16, 2 => w[1], 3 => w[3], 4 => w[1] >> 16, 5 => w[3] >> 16, _ => w[2] };
                    let window = state << n | (field >> (d % 8 * n)) as usize & ((1 << n) - 1);
                    state = window & 31;
                    let y = 0.5 * scale * levels[(32 << n) - 64 + window] as f64;
                    let signs = [[1.0; 4], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]][b];
                    (0..4).for_each(|p| z[p][h * HD / 2 + d] += signs[p] * y);
                }
            }
        }
        z
    }

    /// Keys and values like the model's through the half-size cache, and attention to them against an f64 reference (no
    /// model needed).
    #[test]
    fn half_cache() -> Result<()> {
        let src = include_str!("../../../shaders/glsl/q4_kv.glsl");
        let table = src.split("KV_TCQ[448] = float[448](").nth(1).unwrap().split(')').next().unwrap();
        let levels: Vec<f32> = table.split(',').map(|v| v.trim().parse().unwrap()).collect();
        let ctx = Arc::new(Context::new(false)?);
        let b = Blocks::new(&ctx, SHAPE)?;
        let all = upload(&ctx, 13)?;
        let (layer, n, slots, t, splits) = (5, 256, 192, 4, 3);
        let vecs = |i: usize| -> Vec<f64> { FIT[layer * LAYER + 12 * HD * HD + i * 4 * HD..][..4 * HD].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect() };
        let inv: Vec<Vec<f64>> = (0..4).map(|i| invert(&FIT[layer * LAYER + i * 2 * HD * HD..][..2 * HD * HD].chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect::<Vec<_>>())).collect();
        let mu: Vec<Vec<f64>> = (0..4).map(vecs).collect();
        let back = |s: usize, z: &[f64]| -> Vec<f64> { (0..HD).map(|i| mu[s][i] + (0..HD).map(|k| z[k] * inv[s][k * HD + i]).sum::<f64>()).collect() };
        let mut seed = 1u64;
        let mut normal = || (0..12).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f64 / (1u64 << 24) as f64 }).sum::<f64>() - 6.0;

        // rows of q4, each like the one before; as the cache reads them
        let (stride, half) = (SHAPE.kv_stride(KV_Q4), SHAPE.half_stride());
        let (mut rows, mut want) = (vec![0u32; n * stride / 4], vec![vec![Vec::new(); n]; 4]);
        for s in 0..4 {
            let mut z = [0.0; HD];
            for p in 0..n {
                z.iter_mut().enumerate().for_each(|(k, z)| *z = 0.7 * *z + 0.7 * normal() * if k < HD / 2 { 1.0 } else { 0.6 });
                let x = back(s, &z);
                let row = &mut rows[p * stride / 4 + s * 18..][..18];
                for (c, v) in x.chunks_exact(32).enumerate() {
                    let (lo, hi) = (v.iter().cloned().fold(0.0, f64::min), v.iter().cloned().fold(f64::MIN, f64::max));
                    let h = ((f32_to_f16(((hi - lo) / 15.0) as f32) as u32 + 32) & 0x7FC0) << 1;
                    let step = f16_to_f32((h >> 1) as u16) as f64;
                    let e = (lo * -8.0 / step).round().clamp(0.0, 127.0);
                    row[c / 2] |= (h | e as u32) << (16 * (c % 2));
                    for (i, v) in v.iter().enumerate() {
                        let q = ((v + step * e / 8.0) / step).round().clamp(0.0, 15.0);
                        row[2 + 4 * c + i / 8] |= (q as u32) << (4 * (i % 8));
                        want[s][p].push(q * step - step * e / 8.0);
                    }
                }
            }
        }
        let q: Vec<f32> = (0..t * NQKV).map(|_| 1.2 * normal() as f32).collect();
        let at = |bytes: &[usize]| bytes.iter().map(|b| b.next_multiple_of(256)).sum::<usize>();
        let sizes = [q.len() * 4, slots * stride, n * half, splits * t * (HQ + 2 * NHEAD) * 4 + 256, 256 * HQ, 256 * HQ / 64, 100 * half, t * HALF_ROW * 4, t * stride, 4 * HD, SHAPE.mass(splits, n) as usize];
        let buf = Buffer::new(&ctx, at(&sizes) as u64, Mem::Readback)?;
        let [ring_at, cold_at, part_at, a_at, sc_at, staged_at, turned_at, new_at, one_at, mass_at] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|i| at(&sizes[..i]));
        buf.write(0, &q);
        buf.write(one_at, &[1f32; HD]);
        let cmd = Cmd::new(&ctx)?;
        // K, then all V
        let (values_at, row) = (cold_at + n * half / 2, half / 2);
        for (from, to) in [(0, 128), (128, n)] {
            (from..to).for_each(|p| buf.write(ring_at + p % slots * stride, &rows[p * stride / 4..][..stride / 4]));
            cmd.begin(false)?;
            b.halve((buf.addr + ring_at as u64, slots), (buf.addr + cold_at as u64, buf.addr + values_at as u64), params(&all, layer), from, to).record(&cmd);
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
        }
        let mut cache = vec![vec![Vec::new(); n]; 4];
        for s in 0..4 {
            let (mut e, mut v) = (0.0, 0.0);
            for p in (0..n).step_by(4) {
                let z = decode(&buf.read::<u32>([cold_at, values_at][s / 2] + p * row + s % 2 * HALF_BYTES, HALF_BYTES / 4), &levels);
                for (j, z) in z.iter().enumerate() {
                    cache[s][p + j] = back(s, z);
                    e += cache[s][p + j].iter().zip(&want[s][p + j]).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                    v += want[s][p + j].iter().zip(&mu[s]).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                }
            }
            eprintln!("{} head {}: error {:.3} of the variance", ["K", "V"][s / 2], s % 2, e / v);
            assert!(e / v < 0.08);
        }
        if let Ok(f) = std::env::var("HALF_DUMP") {
            let f64s = |v: &Vec<Vec<Vec<f64>>>| v.iter().flatten().flatten().flat_map(|x| (*x as f32).to_le_bytes()).collect::<Vec<u8>>();
            std::fs::write(f, [f64s(&want), f64s(&cache)].concat())?;
        }

        // K of positions 64 to 96 and on to 160 are elsewhere
        buf.write(staged_at, &buf.read::<u32>(cold_at + 64 * row, 96 * row / 4));
        buf.write(cold_at + 64 * row, &vec![0u32; 96 * row / 4]);
        let addr = |o: usize| buf.addr + o as u64;
        let keys = Keys::Half { at: addr(cold_at), from: 64, staged: [(addr(staged_at), 96), (addr(staged_at + 32 * row), 160)], values: addr(values_at) };
        let part = (addr(part_at), b.parts(addr(part_at), splits, t).0);
        let half = params(&all, layer);
        for steps in [&[Step::All][..], &[Step::Exact], &[Step::Scan(addr(mass_at)), Step::Pick(addr(mass_at), 0b11100100, n)]] {
            cmd.begin(false)?;
            buf.write(0, &q);
            b.rope_kv(addr(0), (addr(one_at), addr(one_at), 1e-6), b.joint(addr(new_at), KV_Q4), KV_Q4, None, 0, 0, t, CHAIN, Some((half, addr(turned_at)))).record(&cmd);
            for &step in steps {
                b.attend(addr(turned_at), &keys, KV_Q4, part, splits, step, n, t, CHAIN).record(&cmd);
            }
            b.merge(addr(0), part.0, splits, (addr(a_at), addr(sc_at)), t, 256, 256, (splits, half)).record(&cmd);
            cmd.host_barrier().end()?;
            cmd.submit_wait()?;
            let (a, sc) = (buf.read::<i8>(a_at, t * HQ), buf.read::<f32>(sc_at, 256 * HQ / 256));
            let (mut e, mut v) = (0.0, 0.0);
            for (ti, h) in (0..t).flat_map(|t| (0..NHEAD).map(move |h| (t, h))) {
                let row = &q[ti * NQKV..][..NQKV];
                let norm = (row[h * HD..][..HD].iter().map(|v| (v * v) as f64).sum::<f64>() / HD as f64).sqrt();
                let dots: Vec<f64> = (0..n).map(|p| cache[h / 16][p].iter().zip(&row[h * HD..]).map(|(a, b)| a * *b as f64).sum::<f64>() / (HD as f64).sqrt() / norm).collect();
                let m = dots.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = dots.iter().map(|d| (d - m).exp()).sum();
                for d in 0..HD {
                    let c = h * HD + d;
                    let x = (0..n).map(|p| (dots[p] - m).exp() / sum * cache[2 + h / 16][p][d]).sum::<f64>() / (1.0 + (-row[NQKV - HQ + c] as f64).exp());
                    e += (a[ti * HQ + c] as f64 * sc[c / 256 * 256 + ti] as f64 - x).powi(2);
                    v += x * x;
                }
            }
            eprintln!("attention: relative error {:.4}", (e / v).sqrt());
            assert!((e / v).sqrt() < 0.03);
        }
        Ok(())
    }
}
