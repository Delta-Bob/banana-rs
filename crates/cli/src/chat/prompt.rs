//! Chat templates, image placement and prompt cache selection.

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use super::{Arch, Engine, Gen, Model, TOO_LONG};

/// NemoChonk's image placeholder.
pub(super) const IMG: &str = "[IMG]";
/// Stands for it in the messages' own text, until that is tokenized.
const IMG_TEXT: &str = "[IMG\u{e000}]";

impl Engine {
    fn add_image(&mut self, start: usize, img: &Img, (nx, ny): (usize, usize)) -> Result<()> {
        let (w, h, emb) = match self {
            Self::Qwen4(e, Some(v)) => e.encode_image(v, &img.rgb, img.w, img.h)?,
            Self::Muse(e, Some(v)) => e.encode_image(v, &img.rgb, img.w, img.h)?,
            Self::NemoChonk(e, Some(v)) => (nx, ny, e.encode_image(v, &img.rgb, img.w, img.h)?),
            _ => bail!("no vision encoder (mmproj) loaded"),
        };
        ensure!((w, h) == (nx, ny), "image grid");
        match self {
            Self::Qwen4(e, _) => e.add_image(img.key, start, nx, ny, emb),
            Self::Muse(e, _) => e.add_image(img.key, start, nx, ny, emb),
            Self::NemoChonk(e, _) => e.add_image(img.key, start, nx * ny, emb),
        }
    }
}

pub(super) struct Prompt {
    pub ids: Vec<u32>,
    pub images: Vec<(usize, u64)>, // first embedding slot and content key, in input order
    pub thinking: bool,
    /// What the encoder gets of them, and their grids.
    imgs: Vec<Img>,
    sizes: Vec<(usize, usize)>,
}

/// An image ready for the encoder: RGB at its `target_size`.
struct Img {
    key: u64,
    rgb: Vec<u8>,
    w: usize,
    h: usize,
}

fn image_key(bytes: &[u8]) -> u64 {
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
    Ok(Img { key: image_key(b), rgb: img.into_raw(), w, h })
}

/// Replace each image placeholder with its grid of embedding slots, optionally wrapped in delimiters.
fn expand(raw: &[u32], sizes: &[(usize, usize)], pad: u32, [before, after]: [Option<u32>; 2]) -> Result<(Vec<u32>, Vec<usize>)> {
    let mut ids = Vec::with_capacity(raw.len());
    let mut starts = Vec::with_capacity(sizes.len());
    for &t in raw {
        if t != pad {
            ids.push(t);
            continue;
        }
        let &(nx, ny) = sizes.get(starts.len()).ok_or_else(|| anyhow!("more image placeholders than images"))?;
        ids.extend(before);
        starts.push(ids.len());
        ids.extend(std::iter::repeat_n(pad, nx * ny));
        ids.extend(after);
    }
    ensure!(starts.len() == sizes.len(), "{} images but {} placeholders", sizes.len(), starts.len());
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

    /// The prompt's tokens (an image is one), and whether it leaves the model thinking.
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

    /// Size only (for token counts): (nx, ny) merged tokens.
    fn img_grid(&self, b: &[u8]) -> Result<(usize, usize)> {
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(b)).with_guessed_format()?.into_dimensions()?;
        let (w, h) = self.e.arch().target_size(w as usize, h as usize);
        Ok(self.e.arch().grid(w, h))
    }

    /// The prompt's token count (images by their size alone).
    pub fn count(&self, g: &Gen) -> Result<usize> {
        let sizes = g.images.iter().map(|b| self.img_grid(b)).collect::<Result<Vec<_>>>()?;
        let (raw, _) = self.render(g, None)?;
        Ok(expand(&raw, &sizes, self.pad, self.image_bounds)?.0.len())
    }

    fn prompt(&self, g: &Gen, imgs: &[Img], sizes: &[(usize, usize)], date: Option<&str>) -> Result<Prompt> {
        let (raw, thinking) = self.render(g, date)?;
        let (ids, starts) = expand(&raw, sizes, self.pad, self.image_bounds)?;
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() < self.ctx, "{TOO_LONG}: {} tokens exceeds the available context size ({} tokens)", ids.len(), self.ctx);
        ensure!(self.e.has_vision() || sizes.is_empty(), "no vision encoder (mmproj) loaded");
        let images = starts.into_iter().zip(imgs).map(|(start, img)| (start, img.key)).collect();
        Ok(Prompt { ids, images, thinking, imgs: Vec::new(), sizes: Vec::new() })
    }

    fn cached_prompt(&mut self, g: &Gen, imgs: &[Img], sizes: &[(usize, usize)]) -> Result<Prompt> {
        let Engine::Muse(e, _) = &self.e else { return self.prompt(g, imgs, sizes, None) };
        let today = text::strftime_now("%Y-%m-%d");
        if self.dates.last() != Some(&today) {
            self.dates.push(today);
            self.dates.drain(..self.dates.len().saturating_sub(3));
        }
        // Prefer today on ties, keeping an older date only if it reuses more tokens.
        let mut dates = self.dates.iter().rev();
        let mut best = self.prompt(g, imgs, sizes, dates.next().map(String::as_str))?;
        let mut reused = e.reusable(&best.ids, &best.images);
        for date in dates {
            let prompt = self.prompt(g, imgs, sizes, Some(date))?;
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
        let imgs = g.images.iter().map(|b| load_img(b, arch)).collect::<Result<Vec<_>>>()?;
        let sizes: Vec<_> = imgs.iter().map(|img| arch.grid(img.w, img.h)).collect();
        let p = self.cached_prompt(g, &imgs, &sizes)?;
        Ok(Prompt { imgs, sizes, ..p })
    }

    /// Resume the best matching conversation and encode only images outside the cached prefix. Returns where the prompt goes on.
    pub(super) fn place_prompt(&mut self, p: &Prompt, busy: u32) -> Result<usize> {
        let from = self.e.resume(&p.ids, &p.images, busy)?;
        for (i, &(start, _)) in p.images.iter().enumerate() {
            if start >= from {
                self.e.add_image(start, &p.imgs[i], p.sizes[i])?;
            }
        }
        Ok(from)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn image_slots_follow_delimiters_and_preserve_order() {
        let raw = [1, 0, 0, 2];
        let sizes = [(2, 2), (1, 1)];
        assert_eq!(super::expand(&raw, &sizes, 0, [None; 2]).unwrap(), (vec![1, 0, 0, 0, 0, 0, 2], vec![1, 5]));
        assert_eq!(super::expand(&raw, &sizes, 0, [Some(8), Some(9)]).unwrap(),
            (vec![1, 8, 0, 0, 0, 0, 9, 8, 0, 9, 2], vec![2, 8]));
        assert!(super::expand(&raw, &sizes[..1], 0, [None; 2]).is_err());
        assert!(super::expand(&raw[..2], &sizes, 0, [None; 2]).is_err());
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
        ] {
            assert_eq!(effort_name(arch, input).as_deref(), want, "{arch:?} {input}");
        }
    }
}
