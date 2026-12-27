//! What `serve` prints: a table with a line for each request when it is over, and in a terminal, below them, its heading and
//! what is going on now: a line per request and one for the whole. Without a terminal, only the latter, once a minute.

use std::collections::VecDeque;
use std::io::{IsTerminal, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::chat::Done;
#[cfg(test)]
use crate::chat::Finish;

/// What a request is at, and why it waits.
#[derive(Clone, Copy)]
pub enum Doing {
    Waiting(&'static str),
    /// Prompt tokens it has, of all; those after `from` it read in this time.
    Reading { from: usize, at: usize, of: usize, time: Duration },
    /// Tokens written, and in what time.
    Writing { context: usize, tokens: usize, time: Duration },
}

struct Log {
    /// The lines below the log, and when they were drawn.
    block: Vec<String>,
    drawn: Option<Instant>,
    /// Tokens that finished requests wrote, and all written at some moments of the last seconds.
    finished: usize,
    written: VecDeque<(Instant, usize)>,
}

static LOG: Mutex<Log> = Mutex::new(Log { block: Vec::new(), drawn: None, finished: 0, written: VecDeque::new() });

/// The speed of the whole is that of this long.
const WINDOW: Duration = Duration::from_secs(5);

/// MiB of VRAM it can do without: some tens are always elsewhere.
const SHORT: usize = 128;

fn terminal() -> bool {
    static IS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS.get_or_init(|| std::io::stderr().is_terminal())
}

/// `text` in an ANSI style, in a terminal that may have some.
fn style(code: u8, text: &str) -> String {
    if terminal() && std::env::var_os("NO_COLOR").is_none() { format!("\x1b[{code}m{text}\x1b[0m") } else { text.into() }
}

pub fn dim(text: &str) -> String {
    style(2, text)
}

pub fn red(text: &str) -> String {
    style(31, text)
}

pub fn yellow(text: &str) -> String {
    style(33, text)
}

/// 950, 62.0k, 104k, 1.05M
pub fn count(n: usize) -> String {
    match n {
        0..1000 => n.to_string(),
        1000..99_950 => format!("{:.1}k", n as f64 / 1e3),
        99_950..999_500 => format!("{:.0}k", n as f64 / 1e3),
        _ => format!("{:.2}M", n as f64 / 1e6),
    }
}

/// 8.1s, 2m05s
pub fn time(s: f64) -> String {
    if s < 59.95 { format!("{s:.1}s") } else { format!("{}m{:02}s", s.round() as u64 / 60, s.round() as u64 % 60) }
}

impl Log {
    /// Prints `lines` where the block was, and the block again.
    fn draw(&self, before: usize, lines: &str) {
        let up = if before > 0 { format!("\x1b[{before}A\x1b[J") } else { String::new() };
        // lines too long for the terminal are cut: the block must stay as many lines as it has
        let block = if self.block.is_empty() { String::new() } else { format!("\x1b[?7l{}\n\x1b[?7h", self.block.join("\n")) };
        let _ = std::io::stderr().write_all(format!("{up}{lines}{block}").as_bytes());
    }

    fn speed(&mut self, tokens: usize) -> f64 {
        let now = Instant::now();
        self.written.push_back((now, self.finished + tokens));
        while self.written.len() > 2 && now - self.written[1].0 > WINDOW {
            self.written.pop_front();
        }
        let first = self.written[0];
        (self.finished + tokens).saturating_sub(first.1) as f64 / (now - first.0).as_secs_f64().max(0.25)
    }
}

/// Prints a line, with the time.
pub fn line(text: &str) {
    let log = LOG.lock().unwrap();
    log.draw(log.block.len(), &format!("{}  {text}\n", dim(&text::strftime_now("%H:%M:%S"))));
}

/// Takes the block away, for others to print.
pub fn clear() {
    let mut log = LOG.lock().unwrap();
    let before = std::mem::take(&mut log.block).len();
    log.draw(before, "");
    log.drawn = None;
}

/// A request is over that wrote this many tokens.
pub fn finished(tokens: usize) {
    LOG.lock().unwrap().finished += tokens;
}

/// What there is to show.
pub struct Now {
    /// The requests, by their number.
    pub rows: Vec<(usize, Doing)>,
    /// What they wrote so far.
    pub written: usize,
    /// How many more wait.
    pub queued: usize,
    /// Tokens in the context, how many VRAM has room for, and of how many.
    pub context: (usize, usize, usize),
}

/// Shows `now` every now and then, or if it is `idle`.
pub fn status(idle: bool, now: impl FnOnce() -> Now) {
    let mut log = LOG.lock().unwrap();
    let every = Duration::from_millis(if terminal() { 250 } else { 60_000 });
    if !(idle && terminal()) && log.drawn.is_some_and(|t| t.elapsed() < every) || idle && !terminal() {
        return;
    }
    let first = log.drawn.replace(Instant::now()).is_none();
    let Now { rows, written, queued, context } = now();
    let speed = log.speed(written);
    let mut all = summary(&rows, queued, speed, context);
    let files = std::fs::read_dir("/proc/self/fdinfo").into_iter().flatten().flatten();
    let short = missing(files.filter_map(|f| std::fs::read_to_string(f.path()).ok())) >> 20;
    if short >= SHORT {
        all += &dim(&format!("  {short} MiB of VRAM moved to system RAM"));
    }
    if terminal() {
        let before = log.block.len();
        log.block = std::iter::once(dim(HEAD)).chain(rows.iter().map(|(id, d)| row(*id, d))).chain([all]).collect();
        log.draw(before, "");
    } else if !first {
        eprintln!("{}  {all}", text::strftime_now("%H:%M:%S"));
    }
}

/// The columns of `done` and `row`: of the prompt, `new` was not in the cache, and was read at the speed next to it.
const HEAD: &str = "time      req    state   context    new  tok/s  wrote  tok/s    total    wait    read   write";

/// VRAM that this process asked for and does not have: the driver moved it to system RAM. By the text of its fdinfo files.
fn missing(fdinfo: impl Iterator<Item = String>) -> usize {
    let kib = |s: &str, key| s.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix(" KiB")?.parse::<usize>().ok());
    // files of the same client say the same
    fdinfo.filter_map(|s| Some(kib(&s, "drm-total-vram:")?.saturating_sub(kib(&s, "drm-resident-vram:")?))).max().unwrap_or(0) << 10
}

/// Without a terminal, where it is not always in sight, the heading comes first.
pub fn begin() {
    if !terminal() {
        eprintln!("{HEAD}");
    }
}

/// A line about request `id`; `what` it is at or became of it, in up to 7 letters.
pub fn request(id: usize, what: &str, more: &str) -> String {
    // styles take no room
    let letters = what.split_once('m').filter(|_| what.starts_with('\x1b')).map_or(what.len(), |(_, s)| s.len() - 4);
    format!("{:<6} {what}{:pad$} {more}", format!("#{id}"), "", pad = 7usize.saturating_sub(letters))
}

/// The columns of a finished request that took `all` seconds.
pub fn done(d: &Done, all: f64) -> String {
    let (read, wrote) = (d.prompt_ms / 1e3, d.gen_ms / 1e3);
    // of a client that left before it wrote, that is not known
    let wait = if wrote > 0.0 { all - read - wrote } else { 0.0 };
    let [wait, read, write] = [wait, read, wrote].map(|s| if s < 0.1 { "-".into() } else { time(s) });
    let new = d.prompt - d.cached;
    format!("{:>7} {:>6} {:>6} {:>6} {:>6} {:>8} {wait:>7} {read:>7} {write:>7}",
        count(d.prompt + d.generated), count(new), speed(new, d.prompt_ms / 1e3), count(d.generated), speed(d.generated, wrote), time(all))
}

/// Tokens per second, if it took long enough to say.
fn speed(tokens: usize, s: f64) -> String {
    if s < 0.1 { "-".into() } else { format!("{:.0}", tokens as f64 / s) }
}

fn row(id: usize, doing: &Doing) -> String {
    let (what, more) = match *doing {
        Doing::Waiting(why) => (yellow("waiting"), why.into()),
        Doing::Reading { from, at, of, time } => ("reading".into(), format!("{:>7} {:>6} {:>6}  {}% read", count(of), count(of - from), speed(at - from, time.as_secs_f64()), 100 * at / of.max(1))),
        Doing::Writing { context, tokens, time } => ("writing".into(), format!("{:>7} {:>20} {:>6}", count(context), count(tokens), speed(tokens, time.as_secs_f64()))),
    };
    format!("{:10}{}", "", request(id, &what, &more))
}

fn summary(rows: &[(usize, Doing)], queued: usize, speed: f64, (used, vram, of): (usize, usize, usize)) -> String {
    let n = |f: fn(&Doing) -> bool| rows.iter().filter(|(_, d)| f(d)).count();
    let counts = [(n(|d| matches!(d, Doing::Writing { .. })), "writing"), (n(|d| matches!(d, Doing::Reading { .. })), "reading"), (n(|d| matches!(d, Doing::Waiting(_))) + queued, "waiting")];
    let what: Vec<String> = counts.iter().filter(|c| c.0 > 0).map(|(n, w)| format!("{n} {w}")).collect();
    let what = if what.is_empty() { "idle".into() } else { format!("{}, {speed:.0} tok/s", what.join(", ")) };
    let part = |n| 100 * n / of.max(1);
    let vram = if vram < of { format!(", past {}% in system RAM", part(vram)) } else { String::new() };
    format!("{what}, context pool {} of {} ({}% full{vram})", count(used), count(of), part(used))
}

#[test]
fn numbers_and_lines() {
    assert_eq!([0, 999, 1000, 62_040, 99_960, 104_200, 999_499, 999_500, 1_048_576].map(count), ["0", "999", "1.0k", "62.0k", "100k", "104k", "999k", "1.00M", "1.05M"]);
    assert_eq!([0.04, 59.94, 59.96, 125.4].map(time), ["0.0s", "59.9s", "1m00s", "2m05s"]);
    assert_eq!(request(4, "\x1b[33mcut\x1b[0m", "x"), "#4     \x1b[33mcut\x1b[0m     x");
    let tools = Done { finish: Finish::Tools, prompt: 104_210, cached: 103_880, generated: 612, prompt_ms: 400.0, gen_ms: 7286.0 };
    let long = Done { finish: Finish::Stop, prompt: 98_000, cached: 0, generated: 1204, prompt_ms: 64_100.0, gen_ms: 15_240.0 };
    let w = Doing::Writing { context: 104_200, tokens: 312, time: Duration::from_secs(4) };
    let lines = [
        HEAD.into(),
        format!("19:58:21  {}", request(12, "tools", &done(&tools, 7.7))),
        format!("19:59:40  {}", request(3, "done", &done(&long, 82.4))),
        row(7, &w),
        row(14, &Doing::Reading { from: 2_000, at: 62_000, of: 98_000, time: Duration::from_secs(40) }),
    ];
    assert_eq!(lines.join("\n"), "\
time      req    state   context    new  tok/s  wrote  tok/s    total    wait    read   write
19:58:21  #12    tools      105k    330    825    612     84     7.7s       -    0.4s    7.3s
19:59:40  #3     done      99.2k  98.0k   1529   1.2k     79    1m22s    3.1s   1m04s   15.2s
          #7     writing    104k                  312     78
          #14    reading   98.0k  96.0k   1500  63% read");
    assert_eq!(summary(&[(7, w)], 0, 78.0, (104_200, 262_144, 262_144)), "1 writing, 78 tok/s, context pool 104k of 262k (39% full)");
    assert_eq!(summary(&[(7, w), (8, w), (9, Doing::Waiting(""))], 2, 150.0, (166_000, 471_860, 2_097_152)), "2 writing, 3 waiting, 150 tok/s, context pool 166k of 2.10M (7% full, past 22% in system RAM)");
    let gpu = |total, here| format!("drm-driver:\tamdgpu\ndrm-total-vram:\t{total} KiB\ndrm-resident-vram:\t{here} KiB\n");
    assert_eq!(missing(["pos:\t0\n".into(), gpu(5000, 5000), gpu(5000, 4000)].into_iter()), 1000 << 10);
    assert_eq!(missing([String::new()].into_iter()), 0);
    assert_eq!(summary(&[], 0, 0.0, (5, 10, 10)), "idle, context pool 5 of 10 (50% full)");
}
