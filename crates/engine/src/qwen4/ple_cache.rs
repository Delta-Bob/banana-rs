use std::sync::Mutex;

use model::{ggml, gguf::Tensor};

const ROW_BYTES: usize = 256;
const SHARDS: usize = 64;
const ROWS_PER_SHARD: usize = 8192;

#[derive(Clone)]
struct Entry {
    index: u32,
    data: [u8; ROW_BYTES],
}

/// Keep n-gram rows read during prefill available without retaining an entire file page per row.
pub(super) struct PleCache {
    shards: Vec<Mutex<Vec<Entry>>>,
    row_bytes: usize,
}

impl PleCache {
    pub(super) fn new(table: &Tensor) -> Option<Self> {
        let row_bytes = table.ty.row_bytes(table.cols());
        (row_bytes <= ROW_BYTES).then(|| Self {
            row_bytes,
            shards: (0..SHARDS)
                .map(|_| {
                    Mutex::new(vec![
                        Entry {
                            index: u32::MAX,
                            data: [0; ROW_BYTES]
                        };
                        ROWS_PER_SHARD
                    ])
                })
                .collect(),
        })
    }

    pub(super) fn row(&self, table: &Tensor, index: u32, out: &mut [f32]) {
        ggml::dequant_row(table.ty, &self.bytes(table, index)[..self.row_bytes], out);
    }

    pub(super) fn prefetch(&self, table: &Tensor, index: u32) {
        std::hint::black_box(self.bytes(table, index));
    }

    fn bytes(&self, table: &Tensor, index: u32) -> [u8; ROW_BYTES] {
        // Use high bits of a multiplicative hash to scatter nearby row ids.
        let hash = (index.wrapping_mul(0x9e37_79b9) >> 13) as usize;
        let shard = &self.shards[hash / ROWS_PER_SHARD];
        let slot = hash % ROWS_PER_SHARD;
        {
            let entries = shard.lock().unwrap();
            if entries[slot].index == index {
                return entries[slot].data;
            }
        }

        // The mmap read may fault. Leave the lock free while the kernel fetches the page.
        let start = index as usize * self.row_bytes;
        let mut data = [0; ROW_BYTES];
        data[..self.row_bytes].copy_from_slice(&table.data[start..start + self.row_bytes]);
        shard.lock().unwrap()[slot] = Entry { index, data };
        data
    }
}
