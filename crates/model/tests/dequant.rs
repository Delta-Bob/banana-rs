//! M1 pass condition: expert dequantization is bit-identical to the Python reference dequantizer.
//! Needs the checkpoint and `ref/dumps/dequant.safetensors` (from `ref/dequant_dump.py`); skips otherwise.

use std::path::Path;

use model::{SafeTensors, Weights};

#[test]
fn experts_match_reference_bit_for_bit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dump_path = root.join("ref/dumps/dequant.safetensors");
    let Some(model_dir) = model::hf::inkling() else {
        eprintln!("skipping: Inkling 2 Mini not in the Hugging Face cache");
        return;
    };
    if !dump_path.exists() {
        eprintln!("skipping: reference dump or checkpoint missing");
        return;
    }
    let w = Weights::load(&model_dir).unwrap();
    let dump = SafeTensors::open(&dump_path).unwrap();
    let mut checked = 0;
    for name in dump.names().filter(|n| !n.ends_with(".rows")).map(str::to_owned).collect::<Vec<_>>() {
        let parts: Vec<&str> = name.split('.').collect();
        let (which, layer, e): (&str, usize, usize) = (parts[0], parts[1].parse().unwrap(), parts[2].parse().unwrap());
        let ex = &w.layers[layer].experts;
        let (rows, cols) = if which == "w13" { (2 * ex.inter, ex.hidden) } else { (ex.hidden, ex.inter) };
        let mut full = vec![0f32; rows * cols];
        if which == "w13" { ex.dequant_w13(e, &mut full) } else { ex.dequant_w2(e, &mut full) }
        let want = dump.get(&name).unwrap().to_f32();
        let idx = dump.get(&format!("{name}.rows")).unwrap().to_i64();
        for (i, &r) in idx.iter().enumerate() {
            let got = &full[r as usize * cols..(r as usize + 1) * cols];
            let exp = &want[i * cols..(i + 1) * cols];
            for (c, (a, b)) in got.iter().zip(exp).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} row {r} col {c}: {a} vs {b}");
            }
        }
        checked += idx.len() * cols;
    }
    assert!(checked > 0);
    eprintln!("{checked} weights bit-identical");
}
