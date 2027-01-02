//! Chat templates, image placement and prompt cache selection.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};

use engine::muse::vision::Vision;

use super::{Arch, Engine, Gen, Media, Model, TOO_LONG};
use crate::video::Video;

/// NemoChonk's image placeholder.
pub(super) const IMG: &str = "[IMG]";
/// Stands for it in the messages' own text, until that is tokenized.
const IMG_TEXT: &str = "[IMG\u{e000}]";

pub(super) struct Prompt {
    pub ids: Vec<u32>,
    /// Images, and the pairs of a video's frames: first embedding slot and content key, in input order.
    pub images: Vec<(usize, u64)>,
    pub thinking: bool,
    /// What the encoder gets of them.
    imgs: Vec<Img>,
}

/// The tokens around a video's embedding slots, and the one that marks it and them.
pub(super) struct VideoTokens {
    pub pad: u32,
    pub start: u32,
    pub separator: u32,
    pub end: u32,
}

/// An image, or a pair of a video's frames, ready for the encoder.
struct Img {
    key: u64,
    /// In pixels, and in merged tokens.
    size: (usize, usize),
    grid: (usize, usize),
    px: Pixels,
}

enum Pixels {
    Rgb(Vec<u8>),
    Pair(Arc<Video>, usize),
}

impl Img {
    fn slots(&self) -> usize {
        self.grid.0 * self.grid.1
    }
}

pub fn content_key(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hs);
    hs.finish()
}

fn load_img(b: &[u8], arch: Arch) -> Result<Img> {
    let img = image::load_from_memory(b)?.to_rgb8();
    let (w, h) = arch.target_size(img.width() as usize, img.height() as usize);
    let img = if (img.width() as usize, img.height() as usize) == (w, h) {
        img
    } else {
        let filter = match arch {
            Arch::Qwen4 | Arch::NemoChonk => image::imageops::FilterType::CatmullRom,
            Arch::Muse => image::imageops::FilterType::Lanczos3,
        };
        image::imageops::resize(&img, w as u32, h as u32, filter)
    };
    Ok(Img { key: content_key(b), size: (w, h), grid: arch.grid(w, h), px: Pixels::Rgb(img.into_raw()) })
}

fn video_grid(v: &Video) -> (usize, usize) {
    (v.w / engine::muse::vision::CELL, v.h / engine::muse::vision::CELL)
}

/// What stands for an image or a video in the prompt.
enum Slots {
    Image(usize),
    /// Of each pair of frames: the tokens of its time, and how many slots it has.
    Video(Vec<(Vec<u32>, usize)>),
}

/// Replaces each placeholder with embedding slots: an image's optionally wrapped in delimiters, a video's in `video`'s and
/// the times. Also returns where the slots of each image and pair start.
fn expand(raw: &[u32], media: &[Slots], pad: u32, [before, after]: [Option<u32>; 2], video: Option<&VideoTokens>) -> Result<(Vec<u32>, Vec<usize>)> {
    let mut ids = Vec::with_capacity(raw.len());
    let mut starts = Vec::new();
    let mut left = media.iter();
    for &t in raw {
        let video = video.filter(|v| v.pad == t);
        if t != pad && video.is_none() {
            ids.push(t);
            continue;
        }
        match (left.next(), video) {
            (Some(&Slots::Image(n)), None) => {
                ids.extend(before);
                starts.push(ids.len());
                ids.extend(std::iter::repeat_n(pad, n));
                ids.extend(after);
            }
            (Some(Slots::Video(pairs)), Some(v)) => {
                for (i, (time, n)) in pairs.iter().enumerate() {
                    ids.push(if i == 0 { v.start } else { v.separator });
                    ids.extend(time);
                    starts.push(ids.len());
                    ids.extend(std::iter::repeat_n(v.pad, *n));
                }
                ids.push(v.end);
            }
            _ => bail!("the placeholders do not match the images and videos"),
        }
    }
    ensure!(left.next().is_none(), "fewer placeholders than images and videos");
    Ok((ids, starts))
}

impl Arch {
    fn target_size(self, w: usize, h: usize) -> (usize, usize) {
        match self {
            Arch::Qwen4 => engine::qwen4::vision::target_size(w, h),
            Arch::NemoChonk => (w, h), // its encoder resizes
            Arch::Muse => engine::muse::vision::target_size(w, h),
        }
    }
    /// The grid of tokens of an image of a `target_size`.
    fn grid(self, w: usize, h: usize) -> (usize, usize) {
        match self {
            Arch::Qwen4 => (w / 32, h / 32),
            Arch::Muse => (w / engine::muse::vision::CELL, h / engine::muse::vision::CELL),
            Arch::NemoChonk => (engine::nemochonk::vision::tokens(w, h), 1),
        }
    }
}

/// Maps API reasoning-effort names to the value the model's chat template accepts.
fn effort_name(arch: Arch, e: &str) -> Option<String> {
    let e = match e {
        "none" | "off" | "disabled" => "off",
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => return None,
    };
    // Qwen4's template only accepts off / low / high / xhigh; Muse also accepts medium. NemoChonk's: see `render`.
    Some(if e == "medium" && arch != Arch::Muse { "high" } else { e }.into())
}

impl Model {
    /// Maps API reasoning-effort names to the value the model's chat template accepts.
    pub(crate) fn effort_name(&self, e: &str) -> Option<String> {
        effort_name(self.e.arch(), e)
    }

    /// The prompt's tokens (an image or a video is one), and whether it leaves the model thinking.
    fn render(&self, g: &Gen, date: Option<&str>) -> Result<(Vec<u32>, bool)> {
        let mut ctx = json!({"messages": g.messages, "add_generation_prompt": true});
        if let Some(d) = date {
            ctx["current_date"] = d.into();
        }
        if !self.bos.is_empty() {
            ctx["bos_token"] = self.bos.as_str().into();
        }
        if let Some(effort) = &g.effort {
            // Muse's template only accepts low/medium/high/xhigh; "off" is approximated by the lightest level.
            let effort = match (self.e.arch(), effort.as_str()) {
                (Arch::Muse | Arch::NemoChonk, "off") => "low",
                (Arch::NemoChonk, "xhigh") => "max",
                _ => effort.as_str(),
            };
            ctx["reasoning_effort"] = effort.into();
        }
        if !g.tools.is_empty() {
            ctx["tools"] = Value::from(g.tools.clone());
        }
        // an [IMG] of the text is no image
        let json = if self.e.arch() == Arch::NemoChonk { ctx.to_string() } else { String::new() };
        if json.contains(IMG) {
            ctx = serde_json::from_str(&json.replace(IMG, IMG_TEXT))?;
        }
        let text = self.tpl.render(ctx)?;
        let thinking = match self.e.arch() {
            Arch::Qwen4 => text.ends_with("<think>"),
            Arch::Muse | Arch::NemoChonk => true,
        };
        let parts: Vec<_> = text.split(IMG_TEXT).map(|t| self.tok.encode(t, true)).collect();
        Ok((parts.join(&self.tok.encode(IMG, false)[..]), thinking))
    }

    /// An image's slots, by its size alone.
    fn img_slots(&self, b: &[u8]) -> Result<Slots> {
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(b)).with_guessed_format()?.into_dimensions()?;
        let (w, h) = self.e.arch().target_size(w as usize, h as usize);
        let (nx, ny) = self.e.arch().grid(w, h);
        Ok(Slots::Image(nx * ny))
    }

    fn video_slots(&self, v: &Video) -> Result<Slots> {
        ensure!(self.video.is_some(), "{} takes no videos", self.name);
        let (nx, ny) = video_grid(v);
        Ok(Slots::Video(v.times.iter().map(|t| (self.tok.encode(&format!("Time: {t:.1}s"), false), nx * ny)).collect()))
    }

    fn expand(&self, raw: &[u32], media: &[Slots]) -> Result<(Vec<u32>, Vec<usize>)> {
        expand(raw, media, self.pad, self.image_bounds, self.video.as_ref())
    }

    /// The prompt's token count (images by their size alone).
    pub fn count(&self, g: &Gen) -> Result<usize> {
        let media = g.media.iter().map(|m| match m { Media::Image(b) => self.img_slots(b), Media::Video(v) => self.video_slots(v) }).collect::<Result<Vec<_>>>()?;
        let (raw, _) = self.render(g, None)?;
        Ok(self.expand(&raw, &media)?.0.len())
    }

    fn prompt(&self, g: &Gen, imgs: &[Img], media: &[Slots], date: Option<&str>) -> Result<Prompt> {
        let (raw, thinking) = self.render(g, date)?;
        let (ids, starts) = self.expand(&raw, media)?;
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() < self.ctx, "{TOO_LONG}: {} tokens exceeds the available context size ({} tokens)", ids.len(), self.ctx);
        ensure!(self.e.has_vision() || imgs.is_empty(), "no vision encoder (mmproj) loaded");
        let images = starts.into_iter().zip(imgs).map(|(start, img)| (start, img.key)).collect();
        Ok(Prompt { ids, images, thinking, imgs: Vec::new() })
    }

    fn cached_prompt(&mut self, g: &Gen, imgs: &[Img], media: &[Slots]) -> Result<Prompt> {
        let Engine::Muse(e, _) = &self.e else { return self.prompt(g, imgs, media, None) };
        let today = text::strftime_now("%Y-%m-%d");
        if self.dates.last() != Some(&today) {
            self.dates.push(today);
            self.dates.drain(..self.dates.len().saturating_sub(3));
        }
        // Prefer today on ties, keeping an older date only if it reuses more tokens.
        let mut dates = self.dates.iter().rev();
        let mut best = self.prompt(g, imgs, media, dates.next().map(String::as_str))?;
        let mut reused = e.reusable(&best.ids, &best.images);
        for date in dates {
            let prompt = self.prompt(g, imgs, media, Some(date))?;
            let n = e.reusable(&prompt.ids, &prompt.images);
            if n > reused {
                best = prompt;
                reused = n;
            }
        }
        Ok(best)
    }

    pub(super) fn read_prompt(&mut self, g: &Gen) -> Result<Prompt> {
        let arch = self.e.arch();
        let (mut imgs, mut media) = (Vec::new(), Vec::new());
        for m in &g.media {
            match m {
                Media::Image(b) => {
                    imgs.push(load_img(b, arch)?);
                    media.push(Slots::Image(imgs.last().unwrap().slots()));
                }
                Media::Video(v) => {
                    media.push(self.video_slots(v)?);
                    let img = |i| Img { key: content_key(&[v.key, i as u64].map(u64::to_le_bytes).concat()), size: (v.w, v.h), grid: video_grid(v), px: Pixels::Pair(v.clone(), i) };
                    imgs.extend((0..v.times.len()).map(img));
                }
            }
        }
        let p = self.cached_prompt(g, &imgs, &media)?;
        Ok(Prompt { imgs, ..p })
    }

    /// Resumes the best matching conversation and encodes only images outside the cached prefix. Returns where the prompt goes
    /// on. Qwen4's and NemoChonk's: Muse's prompts get their images as they are read (`bring_images`).
    pub(super) fn place_prompt(&mut self, p: &Prompt) -> Result<usize> {
        let from = self.e.resume(&p.ids, &p.images, 0)?;
        for (img, &(start, key)) in p.imgs.iter().zip(&p.images).filter(|(_, at)| at.0 >= from) {
            let (Pixels::Rgb(rgb), (w, h)) = (&img.px, img.size) else { bail!("no vision encoder for this") };
            match &mut self.e {
                Engine::Qwen4(e, Some(v)) => {
                    let (nx, ny, emb) = e.encode_image(v, rgb, w, h)?;
                    ensure!((nx, ny) == img.grid, "image grid");
                    e.add_image(key, start, nx, ny, emb)?;
                }
                Engine::NemoChonk(e, Some(v)) => {
                    let emb = e.encode_image(v, rgb, w, h)?;
                    e.add_image(key, start, img.slots(), emb)?;
                }
                _ => bail!("no vision encoder for this"),
            }
        }
        Ok(from)
    }

    /// Encodes the images in the tokens `from..to` of a Muse prompt for the current session, unless it has them. Pairs of a
    /// video's frames go together with those after them, as many as the encoder takes at once.
    pub(super) fn bring_images(&mut self, p: &Prompt, from: usize, to: usize) -> Result<()> {
        let mut i = p.images.iter().zip(&p.imgs).take_while(|((start, _), img)| start + img.slots() <= from).count();
        while i < p.images.len() && p.images[i].0 < to {
            let Engine::Muse(e, Some(v)) = &mut self.e else { bail!("no vision encoder (mmproj) loaded") };
            let (img, start) = (&p.imgs[i], p.images[i].0);
            if e.has_image(start) {
                i += 1;
                continue;
            }
            let (w, h) = img.size;
            let emb = match &img.px {
                Pixels::Rgb(rgb) => e.encode_image(v, rgb, w, h)?.2,
                Pixels::Pair(..) => {
                    let pair = |x: &'_ Img| match &x.px { Pixels::Pair(v, k) if x.size == img.size => Some((v.clone(), *k)), _ => None };
                    let next: Vec<_> = p.imgs[i..].iter().map_while(pair).take(Vision::pairs_at_once(w, h)).collect();
                    e.encode_pairs(v, &next.iter().map(|(v, k)| v.pair(*k)).collect::<Vec<_>>(), w, h)?
                }
            };
            for emb in emb.chunks_exact(img.slots() * v.dim) {
                let (start, key) = p.images[i];
                e.add_image(key, start, img.grid.0, img.grid.1, emb.to_vec())?;
                i += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn image_slots_follow_delimiters_and_preserve_order() {
        use super::Slots::{Image, Video};
        let raw = [1, 0, 0, 2];
        let media = [Image(4), Image(1)];
        assert_eq!(super::expand(&raw, &media, 0, [None; 2], None).unwrap(), (vec![1, 0, 0, 0, 0, 0, 2], vec![1, 5]));
        assert_eq!(super::expand(&raw, &media, 0, [Some(8), Some(9)], None).unwrap(),
            (vec![1, 8, 0, 0, 0, 0, 9, 8, 0, 9, 2], vec![2, 8]));
        assert!(super::expand(&raw, &media[..1], 0, [None; 2], None).is_err());
        assert!(super::expand(&raw[..2], &media, 0, [None; 2], None).is_err());

        let tokens = super::VideoTokens { pad: 3, start: 5, separator: 6, end: 7 };
        let media = [Image(1), Video(vec![(vec![40], 2), (vec![41, 42], 2)])];
        assert_eq!(super::expand(&[1, 0, 3, 2], &media, 0, [Some(8), Some(9)], Some(&tokens)).unwrap(),
            (vec![1, 8, 0, 9, 5, 40, 3, 3, 6, 41, 42, 3, 3, 7, 2], vec![2, 6, 11]));
        assert!(super::expand(&[1, 3, 0, 2], &media, 0, [None; 2], Some(&tokens)).is_err());
    }

    #[test]
    fn effort_names_follow_each_chat_template() {
        use super::{Arch, effort_name};
        for (arch, input, want) in [
            (Arch::Qwen4, "medium", Some("high")),
            (Arch::Qwen4, "minimal", Some("low")),
            (Arch::Qwen4, "max", Some("xhigh")),
            (Arch::Qwen4, "off", Some("off")),
            (Arch::Muse, "medium", Some("medium")),
            (Arch::Muse, "low", Some("low")),
            (Arch::Muse, "xhigh", Some("xhigh")),
            (Arch::Muse, "none", Some("off")),
            (Arch::Muse, "bogus", None),
            (Arch::NemoChonk, "medium", Some("high")),
        ] {
            assert_eq!(effort_name(arch, input).as_deref(), want, "{arch:?} {input}");
        }
    }
}
