//! What `serve` prints: a line for each request when it is over, and in a terminal, below them, what is going on now: a line
//! per request and one for the whole. Without a terminal, only the latter, once a minute.

use std::collections::VecDeque;
use std::io::{IsTerminal, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// What a request is at, and why it waits.
#[derive(Clone, Copy)]
pub enum Doing {
    Waiting(&'static str),
    /// Prompt tokens it has, of all.
    Reading { at: usize, of: usize },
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

/// 8.1 s, 2 min 05 s
pub fn time(s: f64) -> String {
    if s < 59.95 { format!("{s:.1} s") } else { format!("{} min {:02} s", s.round() as u64 / 60, s.round() as u64 % 60) }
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
    /// Tokens in the context, of how many.
    pub context: (usize, usize),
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
    let all = summary(&rows, queued, speed, context);
    if terminal() {
        let before = log.block.len();
        log.block = rows.iter().map(|(id, d)| row(*id, d)).chain([all]).collect();
        log.draw(before, "");
    } else if !first {
        eprintln!("{}  {all}", text::strftime_now("%H:%M:%S"));
    }
}

fn row(id: usize, doing: &Doing) -> String {
    let id = format!("#{id}");
    match *doing {
        Doing::Waiting(why) => format!("  {id:<6} {} {why}", yellow("waiting")),
        Doing::Reading { at, of } => format!("  {id:<6} reading {:>6} of {} tokens, {}%", count(at), count(of), 100 * at / of.max(1)),
        Doing::Writing { context, tokens, time } => format!("  {id:<6} writing {:>6} tokens, {:>3.0} tok/s, context {}", count(tokens), tokens as f64 / time.as_secs_f64().max(0.25), count(context)),
    }
}

fn summary(rows: &[(usize, Doing)], queued: usize, speed: f64, (used, of): (usize, usize)) -> String {
    let n = |f: fn(&Doing) -> bool| rows.iter().filter(|(_, d)| f(d)).count();
    let counts = [(n(|d| matches!(d, Doing::Writing { .. })), "writing"), (n(|d| matches!(d, Doing::Reading { .. })), "reading"), (n(|d| matches!(d, Doing::Waiting(_))) + queued, "waiting")];
    let what: Vec<String> = counts.iter().filter(|c| c.0 > 0).map(|(n, w)| format!("{n} {w}")).collect();
    let what = if what.is_empty() { "idle".into() } else { format!("{} | {speed:.0} tok/s", what.join(", ")) };
    format!("  {what} | context {} of {}, {}%", count(used), count(of), 100 * used / of.max(1))
}

#[test]
fn numbers_and_lines() {
    assert_eq!([0, 999, 1000, 62_040, 99_960, 104_200, 999_499, 999_500, 1_048_576].map(count), ["0", "999", "1.0k", "62.0k", "100k", "104k", "999k", "1.00M", "1.05M"]);
    assert_eq!([0.04, 59.94, 59.96, 125.4].map(time), ["0.0 s", "59.9 s", "1 min 00 s", "2 min 05 s"]);
    let w = Doing::Writing { context: 104_200, tokens: 312, time: Duration::from_secs(4) };
    assert_eq!(row(7, &w), "  #7     writing    312 tokens,  78 tok/s, context 104k");
    assert_eq!(row(12, &Doing::Reading { at: 62_000, of: 98_000 }), "  #12    reading  62.0k of 98.0k tokens, 63%");
    assert_eq!(summary(&[(7, w)], 0, 78.0, (104_200, 262_144)), "  1 writing | 78 tok/s | context 104k of 262k, 39%");
    assert_eq!(summary(&[(7, w), (8, w), (9, Doing::Waiting(""))], 2, 150.0, (0, 1)), "  2 writing, 3 waiting | 150 tok/s | context 0 of 1, 0%");
    assert_eq!(summary(&[], 0, 0.0, (5, 10)), "  idle | context 5 of 10, 50%");
}
