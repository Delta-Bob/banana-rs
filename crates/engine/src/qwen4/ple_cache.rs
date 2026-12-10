use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::Mutex;

use model::{ggml, gguf::{Gguf, Tensor}};

const ROW_BYTES: usize = 256;
const SHARDS: usize = 64;
const ROWS_PER_SHARD: usize = 8192;

#[derive(Clone)]
struct Entry {
    index: u32,
    data: [u8; ROW_BYTES],
}

/// 4 KiB-aligned buffer for O_DIRECT reads (a row of at most ROW_BYTES spans at most two pages).
#[repr(align(4096))]
struct Pages([u8; 8192]);

/// Keep n-gram rows read during prefill available without retaining an entire file page per row. Rows come
/// straight from the SSD (O_DIRECT), not through the page cache: the table is 10.7 GiB of random lookups, and
/// competing for the cache with the pinned experts made every lookup wait on memory reclaim.
pub(super) struct PleCache {
    shards: Vec<Mutex<Vec<Entry>>>,
    row_bytes: usize,
    /// the table's file, opened O_DIRECT, and the table's offset in it
    direct: Option<(File, u64)>,
}

impl PleCache {
    pub(super) fn new(gguf: &Gguf, table: &Tensor) -> Option<Self> {
        let row_bytes = table.ty.row_bytes(table.cols());
        let direct = gguf.locate(table.data).and_then(|(path, off)| {
            Some((std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()?, off))
        });
        (row_bytes <= ROW_BYTES).then(|| Self {
            row_bytes,
            direct,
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

        // The read waits on the SSD. Leave the lock free meanwhile.
        let start = index as usize * self.row_bytes;
        let mut data = [0; ROW_BYTES];
        let row = &mut data[..self.row_bytes];
        let read = self.direct.as_ref().is_some_and(|(f, off)| {
            let at = off + start as u64;
            let page = at / 4096 * 4096;
            let skip = (at - page) as usize;
            let len = (skip + row.len()).next_multiple_of(4096);
            let mut buf = Pages([0; 8192]);
            let ok = f.read_at(&mut buf.0[..len], page).is_ok_and(|n| n >= skip + row.len());
            if ok {
                row.copy_from_slice(&buf.0[skip..skip + row.len()]);
            }
            ok
        });
        if !read {
            row.copy_from_slice(&table.data[start..start + self.row_bytes]);
        }
        shard.lock().unwrap()[slot] = Entry { index, data };
        data
    }
}
