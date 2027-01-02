//! Videos: ffmpeg decodes the frames that the model's processor (Hugging Face's `MuseGlimmerVideoProcessor` and
//! `Qwen3VLVideoProcessor`, with the settings of the models' configs) would sample. The encoders take them by pairs, each with
//! a time in the prompt.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use engine::muse::vision::{PAIR_TOKENS, target_size_within};
use image::RgbImage;
use image::imageops::FilterType;
use rayon::prelude::*;

/// Frames sampled in a second.
const FPS: f64 = 2.0;
/// Decoded videos to keep, in bytes: clients send all of a conversation again with every turn.
const KEPT: usize = 512 << 20;
/// Containers only: playlists and the like could make ffmpeg open other files.
const FORMATS: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,ogg,gif";

/// Whose processor's way with videos.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Muse,
    Qwen4,
}

/// The loaded model's, if it takes videos.
static KIND: Mutex<Option<Kind>> = Mutex::new(None);

/// From now on videos are for this model.
pub fn expect(kind: Option<Kind>) {
    *KIND.lock().unwrap() = kind;
}

impl Kind {
    /// The most frames.
    fn most(self) -> usize {
        match self { Self::Muse => 600, Self::Qwen4 => 768 }
    }

    /// Which of `total` frames it samples.
    fn sample(self, total: usize, fps: f64) -> Vec<usize> {
        let n = (total as f64 * FPS / fps) as usize;
        match self {
            Self::Muse => {
                let n = (n.min(self.most()).min(total) / 2 * 2).max(2).min(total);
                // torch.linspace(0, total - 1, n).long(): f32, from both ends
                let last = (total - 1) as f32;
                let step = if n > 1 { last / (n - 1) as f32 } else { 0.0 };
                (0..n).map(|i| if i < n / 2 || n == 1 { step * i as f32 } else { last - step * (n - 1 - i) as f32 } as usize).collect()
            }
            Self::Qwen4 => {
                let n = n.max(4).min(self.most()).min(total);
                let step = (total - 1) as f64 / (n - 1).max(1) as f64;
                (0..n).map(|i| (step * i as f64).round_ties_even() as usize).collect()
            }
        }
    }

    /// The size of `n` frames of w x h for the encoder.
    fn size(self, n: usize, w: usize, h: usize) -> (usize, usize) {
        match self {
            Self::Muse => target_size_within(w, h, PAIR_TOKENS),
            Self::Qwen4 => engine::qwen4::vision::frame_size(n, w, h),
        }
    }

    fn filter(self) -> FilterType {
        match self { Self::Muse => FilterType::Lanczos3, Self::Qwen4 => FilterType::CatmullRom }
    }

    /// The time of a pair of frames at these times.
    fn time(self, a: f64, b: f64) -> f64 {
        match self { Self::Muse => a, Self::Qwen4 => (a + b) / 2.0 }
    }
}

pub struct Video {
    pub key: u64,
    kind: Kind,
    /// Of the frames, as the encoder takes them.
    pub w: usize,
    pub h: usize,
    /// RGB, an even number.
    frames: Vec<Vec<u8>>,
    /// Of each pair, in seconds.
    pub times: Vec<f64>,
}

impl Video {
    pub fn pair(&self, i: usize) -> [&[u8]; 2] {
        [&self.frames[2 * i], &self.frames[2 * i + 1]]
    }

    fn bytes(&self) -> usize {
        self.frames.iter().map(Vec::len).sum()
    }
}

/// The most recent videos, the latest last.
static CACHE: Mutex<VecDeque<Arc<Video>>> = Mutex::new(VecDeque::new());

/// Decodes a video file for the loaded model, unless it is known.
pub fn load(file: &[u8]) -> Result<Arc<Video>> {
    let kind = *KIND.lock().unwrap();
    load_for(kind.context("the model takes no videos")?, file)
}

fn load_for(kind: Kind, file: &[u8]) -> Result<Arc<Video>> {
    let key = crate::chat::content_key(file);
    let known = || {
        let mut cache = CACHE.lock().unwrap();
        let v = cache.iter().position(|v| (v.key, v.kind) == (key, kind)).and_then(|i| cache.remove(i))?;
        cache.push_back(v.clone());
        Some(v)
    };
    if let Some(v) = known() {
        return Ok(v);
    }
    let v = Arc::new(decode(file, key, kind)?);
    let mut cache = CACHE.lock().unwrap();
    cache.retain(|o| (o.key, o.kind) != (key, kind));
    cache.push_back(v.clone());
    while cache.len() > 1 && cache.iter().map(|v| v.bytes()).sum::<usize>() > KEPT {
        cache.pop_front();
    }
    Ok(v)
}

/// A file that goes with this.
struct Temp(PathBuf);

impl Temp {
    fn new(data: &[u8]) -> Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!("banana-video-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let mut f = File::options().write(true).create_new(true).mode(0o600).open(&path)?;
        let t = Self(path);
        f.write_all(data)?;
        Ok(t)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `ffmpeg` or `ffprobe` reading the file alone.
fn tool(name: &str) -> Command {
    let mut c = Command::new(name);
    c.args(["-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS]).stdin(Stdio::null());
    c
}

fn missing(e: std::io::Error) -> anyhow::Error {
    if e.kind() == ErrorKind::NotFound { anyhow!("videos need ffmpeg and ffprobe, which are not installed") } else { e.into() }
}

/// Its frames, and how many a second.
fn probe(path: &Path) -> Result<(usize, f64)> {
    let out = tool("ffprobe")
        .args(["-select_streams", "V:0", "-count_packets", "-show_entries", "stream=avg_frame_rate,nb_read_packets", "-of", "json"])
        .arg(path).output().map_err(missing)?;
    ensure!(out.status.success(), "not a video that ffmpeg can read: {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("").trim());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let s = &v["streams"][0];
    let n = s["nb_read_packets"].as_str().and_then(|n| n.parse().ok()).filter(|&n| n > 0).context("no frames in the video")?;
    let fps = s["avg_frame_rate"].as_str().and_then(|r| r.split_once('/')).and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?));
    Ok((n, fps.filter(|f| f.is_finite() && *f > 0.0).unwrap_or(24.0)))
}

/// An ffmpeg expression that is true for these frames. A tree, as its parser gives up past 100 terms in a row.
fn any_of(at: &[usize]) -> String {
    match at {
        [i] => format!("eq(n\\,{i})"),
        _ => {
            let (a, b) = at.split_at(at.len() / 2);
            format!("({}+{})", any_of(a), any_of(b))
        }
    }
}

/// The next image of a PPM stream.
fn ppm(r: &mut impl BufRead) -> Result<Option<RgbImage>> {
    let mut line = || {
        let mut s = String::new();
        r.take(64).read_line(&mut s).map(|_| s)
    };
    let magic = line()?;
    if magic.is_empty() {
        return Ok(None);
    }
    let size = line()?;
    ensure!(magic == "P6\n" && line()? == "255\n", "unexpected output from ffmpeg");
    let (w, h) = size.trim().split_once(' ').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))).context("unexpected output from ffmpeg")?;
    let mut px = vec![0; 3 * w as usize * h as usize];
    r.read_exact(&mut px)?;
    Ok(RgbImage::from_raw(w, h, px))
}

fn decode(file: &[u8], key: u64, kind: Kind) -> Result<Video> {
    let file = Temp::new(file)?;
    let (total, fps) = probe(&file.0)?;
    let mut wanted = kind.sample(total, fps);
    let n = wanted.len();
    wanted.dedup();
    let select = any_of(&wanted);
    let mut child = tool("ffmpeg").arg("-nostdin").arg("-i").arg(&file.0)
        .args(["-map", "0:V:0", "-vf", &format!("select={select}"), "-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "ppm", "-"])
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(missing)?;
    let mut err = child.stderr.take().unwrap();
    let err = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = err.read_to_end(&mut s);
        s
    });
    let mut out = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
    let mut size = None;
    // a few at a time: they are large before they are resized
    let mut read = || -> Result<Vec<Vec<u8>>> {
        let mut frames = Vec::new();
        loop {
            let some = (0..16).map_while(|_| ppm(&mut out).transpose()).collect::<Result<Vec<_>>>()?;
            let Some(f) = some.first() else { return Ok(frames) };
            let (w, h) = *size.get_or_insert_with(|| kind.size(n, f.width() as usize, f.height() as usize));
            frames.par_extend(some.into_par_iter().map(|f| if (f.width() as usize, f.height() as usize) == (w, h) { f } else {
                image::imageops::resize(&f, w as u32, h as u32, kind.filter())
            }.into_raw()));
        }
    };
    let frames = read();
    if frames.is_err() {
        let _ = child.kill();
    }
    child.wait()?;
    let frames = frames?;
    let err = err.join().unwrap_or_default();
    // a damaged end leaves fewer
    let Some((w, h)) = size else { bail!("ffmpeg decoded no frame: {}", String::from_utf8_lossy(&err).lines().last().unwrap_or("").trim()) };
    Ok(pairs(key, kind, (w, h), &wanted[..frames.len().min(wanted.len())], frames, fps))
}

/// Of the frames at `at`.
fn pairs(key: u64, kind: Kind, (w, h): (usize, usize), at: &[usize], mut frames: Vec<Vec<u8>>, fps: f64) -> Video {
    if frames.len() % 2 == 1 {
        frames.push(frames.last().unwrap().clone());
    }
    let times = at.chunks(2).map(|p| kind.time(p[0] as f64 / fps, p[p.len() - 1] as f64 / fps)).collect();
    Video { key, kind, w, h, frames, times }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_two_frames_a_second_from_end_to_end() {
        let m = Kind::Muse;
        assert_eq!(m.sample(1, 30.0), [0]);
        assert_eq!(m.sample(3, 30.0), [0, 2]);
        assert_eq!(m.sample(90, 30.0), [0, 17, 35, 53, 71, 89]);
        // numpy.linspace(0, total - 1, n).round()
        let q = Kind::Qwen4;
        assert_eq!(q.sample(1, 30.0), [0]);
        assert_eq!(q.sample(3, 30.0), [0, 1, 2]);
        assert_eq!(q.sample(30, 30.0), [0, 10, 19, 29]);
        assert_eq!(q.sample(90, 30.0), [0, 18, 36, 53, 71, 89]);
        for (k, n) in [(m, 600), (q, 768)] {
            let long = k.sample(100_000, 25.0);
            assert_eq!((long.len(), long[0], long[n - 1]), (n, 0, 99_999));
        }
    }

    #[test]
    fn an_odd_last_frame_is_a_pair_of_its_own() {
        let of = |k| pairs(1, k, (28, 28), &[0, 15, 30], vec![vec![0], vec![1], vec![2]], 30.0);
        assert_eq!((of(Kind::Qwen4).times, of(Kind::Muse).times), (vec![0.25, 1.0], vec![0.0, 1.0]));
        let v = of(Kind::Muse);
        assert_eq!(v.pair(1), [&[2u8][..], &[2]]);
    }

    /// Needs ffmpeg.
    #[test]
    fn decodes_a_video_and_nothing_else() {
        let path = std::env::temp_dir().join(format!("banana-test-{}.mp4", std::process::id()));
        let made = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=3", "-pix_fmt", "yuv420p"]).arg(&path).status();
        if !made.is_ok_and(|s| s.success()) {
            return;
        }
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let load = |file: &[u8]| load_for(Kind::Muse, file);
        let v = load(&file).unwrap();
        assert_eq!((v.w, v.h, v.times.len(), v.bytes()), (588, 336, 3, 6 * 588 * 336 * 3));
        assert!(v.pair(0)[0] != v.pair(2)[1]);
        assert!(Arc::ptr_eq(&v, &load(&file).unwrap()));
        let q = load_for(Kind::Qwen4, &file).unwrap();
        assert_eq!((q.w, q.h, q.times.len()), (640, 352, 3));
        // as many frames as there can be
        let made = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=5:duration=320", "-c:v", "mpeg4", "-pix_fmt", "yuv420p"]).arg(&path).status().unwrap();
        assert!(made.success());
        let long = load(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((long.times.len(), long.times[0]), (300, 0.0));
        assert!(long.times[299] > 318.0);
        let list = format!("#EXTM3U\n#EXT-X-TARGETDURATION:9\n#EXTINF:9,\nfile://{}\n#EXT-X-ENDLIST\n", path.display());
        assert!(load(list.as_bytes()).is_err() && load(b"no video").is_err());
    }
}
