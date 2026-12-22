use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::Mutex;

use model::{ggml, gguf::{Gguf, Tensor}};

const ROW_BYTES: usize = 256;
const SHARDS: usize = 64;
const SETS_PER_SHARD: usize = 256;
const SET_BYTES: usize = 32 * ROW_BYTES;
const MAX_WAYS: usize = 128;

// Keep the same 128 MiB of row data, but pack a set using the actual row
// width. A 72-byte row fits 113 ways, avoiding conflict misses when a large
// prompt is read again. Even a 256-byte row fits 32 ways.
// Only the MRU list moves on a hit, never the row bytes.
#[derive(Clone)]
struct Entry {
    keys: [u32; MAX_WAYS],
    order: [u8; MAX_WAYS],
    data: [u8; SET_BYTES],
}

impl Entry {
    fn empty() -> Self {
        Self { keys: [u32::MAX; MAX_WAYS], order: std::array::from_fn(|i| i as u8), data: [0; SET_BYTES] }
    }

    fn lookup(&mut self, index: u32, ways: usize) -> Option<usize> {
        let pos = self.order[..ways].iter().position(|&slot| self.keys[slot as usize] == index)?;
        self.order[..=pos].rotate_right(1);
        Some(self.order[0] as usize)
    }

    fn read(&mut self, index: u32, width: usize, ways: usize) -> Option<[u8; ROW_BYTES]> {
        let start = self.lookup(index, ways)? * width;
        let mut row = [0; ROW_BYTES];
        row[..width].copy_from_slice(&self.data[start..start + width]);
        Some(row)
    }

    fn insert(&mut self, index: u32, row: &[u8], ways: usize) {
        // Another thread may have filled this row during the unlocked read.
        if self.lookup(index, ways).is_some() {
            return;
        }
        self.order[..ways].rotate_right(1);
        let slot = self.order[0] as usize;
        self.keys[slot] = index;
        let start = slot * row.len();
        self.data[start..start + row.len()].copy_from_slice(row);
    }
}

/// 4 KiB-aligned buffer for O_DIRECT reads (a row of at most ROW_BYTES spans at most two pages).
#[repr(align(4096))]
struct Pages([u8; 8192]);

/// Keep n-gram rows read during prefill available without retaining an entire file page per row. Rows come
/// straight from the SSD (O_DIRECT), not through the page cache: the table is 10.7 GiB of random lookups, and
/// competing for the cache with the pinned experts made every lookup wait on memory reclaim. Unless they are in the
/// page cache already: `fill` (NGRAM_RAM) puts the whole table there, not pinned, so that the kernel can evict it.
pub(super) struct PleCache {
    shards: Vec<Mutex<Vec<Entry>>>,
    row_bytes: usize,
    ways: usize,
    /// the table's file, opened buffered and O_DIRECT, and the table's offset in it
    file: Option<(File, File, u64)>,
}

/// Reads `buf` at `at` if the page cache holds all of it.
fn read_cached(f: &File, buf: &mut [u8], at: u64) -> bool {
    let v = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() };
    // SAFETY: one iovec over `buf`
    unsafe { libc::preadv2(f.as_raw_fd(), &v, 1, at as i64, libc::RWF_NOWAIT) == buf.len() as isize }
}

impl PleCache {
    pub(super) fn new(gguf: &Gguf, table: &Tensor) -> Option<Self> {
        let row_bytes = table.ty.row_bytes(table.cols());
        let file = gguf.locate(table.data).and_then(|(path, off)| {
            let direct = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()?;
            Some((File::open(path).ok()?, direct, off))
        });
        (1..=ROW_BYTES).contains(&row_bytes).then(|| Self {
            row_bytes,
            ways: (SET_BYTES / row_bytes).min(MAX_WAYS),
            file,
            shards: (0..SHARDS).map(|_| Mutex::new(vec![Entry::empty(); SETS_PER_SHARD])).collect(),
        })
    }

    /// Reads the table into the page cache, in the background; twice, as loading the model evicts some of it.
    pub(super) fn fill(&self, table: &Tensor) {
        let Some((Ok(f), off)) = self.file.as_ref().map(|(f, _, off)| (f.try_clone(), *off)) else { return };
        let end = off + table.data.len() as u64;
        std::thread::spawn(move || {
            let mut buf = vec![0; 8 << 20];
            for at in (off..end).step_by(buf.len()).chain((off..end).step_by(buf.len())) {
                if f.read_at(&mut buf, at).is_err() {
                    return;
                }
            }
        });
    }

    pub(super) fn row(&self, table: &Tensor, index: u32, out: &mut [f32]) {
        ggml::dequant_row(table.ty, &self.bytes(table, index)[..self.row_bytes], out);
    }

    pub(super) fn prefetch(&self, table: &Tensor, index: u32) {
        std::hint::black_box(self.bytes(table, index));
    }

    fn bytes(&self, table: &Tensor, index: u32) -> [u8; ROW_BYTES] {
        // Use high bits of a multiplicative hash to scatter nearby row ids.
        let bits = (SHARDS * SETS_PER_SHARD).trailing_zeros();
        let hash = (index.wrapping_mul(0x9e37_79b9) >> (32 - bits)) as usize;
        let shard = &self.shards[hash / SETS_PER_SHARD];
        let slot = hash % SETS_PER_SHARD;
        {
            let mut entries = shard.lock().unwrap();
            if let Some(data) = entries[slot].read(index, self.row_bytes, self.ways) {
                return data;
            }
        }

        // The read waits on the SSD. Leave the lock free meanwhile.
        let start = index as usize * self.row_bytes;
        let mut data = [0; ROW_BYTES];
        let row = &mut data[..self.row_bytes];
        let read = self.file.as_ref().is_some_and(|(cached, f, off)| {
            let at = off + start as u64;
            if read_cached(cached, row, at) {
                return true;
            }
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
        shard.lock().unwrap()[slot].insert(index, row, self.ways);
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_keep_the_most_recent_collision() {
        for width in [1, 64, 72, 96, 128, 160, 255, 256] {
            let ways = (SET_BYTES / width).min(MAX_WAYS);
            let mut set = Entry::empty();
            for id in 0..ways as u32 {
                set.insert(id, &vec![id as u8; width], ways);
            }
            assert!(set.read(0, width, ways).is_some());
            set.insert(0, &vec![0; width], ways);
            set.insert(201, &vec![201; width], ways);
            assert!(set.read(1, width, ways).is_none());
            for id in (0..ways as u32).filter(|&id| id != 1).chain([201]) {
                let row = set.read(id, width, ways).unwrap();
                assert_eq!(&row[..width], vec![id as u8; width]);
                assert!(row[width..].iter().all(|&v| v == 0));
            }
        }
    }
}
