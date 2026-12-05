//! ggml dequantization against gguf-py's numpy implementation (`ref/gguf_dequant_dump.py`).
//!
//! Needs `QWEN4_GGUF` (first part of the split GGUF) and `QWEN4_DEQ` (comma-separated dump files); skipped
//! otherwise.

use model::ggml::dequant_row;
use model::gguf::Gguf;

#[test]
fn dequant_matches_gguf_py() {
    let (Ok(path), Ok(dumps)) = (std::env::var("QWEN4_GGUF"), std::env::var("QWEN4_DEQ")) else {
        eprintln!("QWEN4_GGUF / QWEN4_DEQ not set, skipping");
        return;
    };
    let g = Gguf::open(path).unwrap();
    let mut n = 0;
    for dump in dumps.split(',') {
        let b = std::fs::read(dump).unwrap();
        let mut p = 0;
        while p < b.len() {
            let mut take = |k: usize| {
                p += k;
                &b[p - k..p]
            };
            let nl = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
            let name = String::from_utf8(take(nl).to_vec()).unwrap();
            let row = u64::from_le_bytes(take(8).try_into().unwrap()) as usize;
            let cols = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
            let want: Vec<f32> = take(cols * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let t = g.get(&name).unwrap();
            assert_eq!(t.cols(), cols, "{name}");
            let rb = t.ty.row_bytes(cols);
            let mut got = vec![0f32; cols];
            dequant_row(t.ty, &t.data[row * rb..(row + 1) * rb], &mut got);
            for (i, (a, w)) in got.iter().zip(&want).enumerate() {
                assert!(a.to_bits() == w.to_bits(), "{name} ({:?}) row {row} col {i}: {a} vs {w}", t.ty);
            }
            n += 1;
        }
    }
    assert!(n > 0);
    eprintln!("{n} rows bit-identical");
}
