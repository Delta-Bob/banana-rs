//! What `serve` prints: a table with a line for each request when it is over, and in a terminal, below them, its heading and
//! what is going on now: a line per request and one for the whole. Without a terminal, only the latter, once a minute.
//! `metrics` has the same for programs.

use std::collections::VecDeque;
use std::io::{IsTerminal, Write};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::chat::{Counts, Done, Finish};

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
    /// All written at some moments of the last seconds.
    written: VecDeque<(Instant, usize)>,
    /// The sums of the finished requests, how many there were, and how many failed.
    total: Counts,
    finished: usize,
    errors: usize,
    /// The last `KEPT` that ended, as `metrics` shows them.
    ended: VecDeque<Value>,
    /// What `metrics` answers, and when that was so.
    metrics: String,
    made: Option<Instant>,
}

static LOG: Mutex<Log> = Mutex::new(Log::new());

/// When the server started: `metrics` counts its times from here.
static START: LazyLock<(Instant, SystemTime)> = LazyLock::new(|| (Instant::now(), SystemTime::now()));

/// Requests that `metrics` still has after their end.
const KEPT: usize = 64;

/// How often what is going on is looked at.
const EVERY: Duration = Duration::from_millis(250);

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

fn since_start(t: Instant) -> u64 {
    t.saturating_duration_since(START.0).as_millis() as u64
}

/// How a request ended, as the log and `metrics` call it.
pub fn ended(f: &Finish) -> &'static str {
    match f {
        Finish::Stop | Finish::StopSeq(_) => "done",
        Finish::Tools => "tools",
        Finish::Length => "cut", // at its limit, or the context's
        Finish::Gone => "gone",
    }
}

/// A request in `metrics`.
fn entry(id: usize, state: &str, at: Instant, n: &Counts) -> Value {
    json!({"id": id, "state": state, "arrived_ms": since_start(at), "first_token_ms": n.first.map(since_start),
        "prompt": n.prompt, "cached": n.cached, "read": n.read, "generated": n.generated, "drafted": n.drafted, "accepted": n.accepted,
        "read_ms": n.prompt_ms.round() as u64, "write_ms": n.gen_ms.round() as u64})
}

impl Log {
    const fn new() -> Self {
        let total = Counts { prompt: 0, cached: 0, read: 0, generated: 0, drafted: 0, accepted: 0, prompt_ms: 0.0, gen_ms: 0.0, first: None };
        Self { block: Vec::new(), drawn: None, written: VecDeque::new(), total, finished: 0, errors: 0, ended: VecDeque::new(), metrics: String::new(), made: None }
    }

    /// A request is over: `last` is what `metrics` says of it from now on.
    fn end(&mut self, mut last: Value) {
        last["ended_ms"] = since_start(Instant::now()).into();
        self.ended.push_back(last);
        if self.ended.len() > KEPT {
            self.ended.pop_front();
        }
    }

    fn measure(&mut self, now: &Now) {
        let sum = |f: fn(&Counts) -> usize| f(&self.total) + now.rows.iter().map(|r| f(&r.n)).sum::<usize>();
        let active: Vec<Value> = now.rows.iter().map(|r| match r.doing {
            Doing::Waiting(why) => {
                let mut e = entry(r.id, "waiting", r.at, &r.n);
                e["why"] = why.into();
                e
            }
            Doing::Reading { .. } => entry(r.id, "reading", r.at, &r.n),
            Doing::Writing { .. } => entry(r.id, "writing", r.at, &r.n),
        }).collect();
        self.metrics = json!({
            "started": START.1.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64),
            "now_ms": since_start(Instant::now()),
            "model": now.model.as_ref().map(|m| &m.name),
            "context": now.model.as_ref().map(|m| json!({"used": m.context.0, "vram": m.context.1, "size": m.context.2, "max_len": m.max_len})),
            "queued": now.queued,
            "active": active,
            "ended": self.ended,
            "total": {"finished": self.finished, "errors": self.errors, "prompt": sum(|n| n.prompt), "cached": sum(|n| n.cached), "read": sum(|n| n.read),
                "generated": sum(|n| n.generated), "drafted": sum(|n| n.drafted), "accepted": sum(|n| n.accepted)},
        }).to_string();
    }

    /// Prints `lines` where the block was, and the block again.
    fn draw(&self, before: usize, lines: &str) {
        let up = if before > 0 { format!("\x1b[{before}A\x1b[J") } else { String::new() };
        // lines too long for the terminal are cut: the block must stay as many lines as it has
        let block = if self.block.is_empty() { String::new() } else { format!("\x1b[?7l{}\n\x1b[?7h", self.block.join("\n")) };
        let _ = std::io::stderr().write_all(format!("{up}{lines}{block}").as_bytes());
    }

    fn speed(&mut self, tokens: usize) -> f64 {
        let now = Instant::now();
        let all = self.total.generated + tokens;
        self.written.push_back((now, all));
        while self.written.len() > 2 && now - self.written[1].0 > WINDOW {
            self.written.pop_front();
        }
        let first = self.written[0];
        all.saturating_sub(first.1) as f64 / (now - first.0).as_secs_f64().max(0.25)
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
    (log.drawn, log.made) = (None, None);
}

/// Request `id`, which came `at`, is over.
pub fn finished(id: usize, at: Instant, d: &Done) {
    let mut log = LOG.lock().unwrap();
    let (t, n) = (&mut log.total, &d.n);
    for (t, n) in [(&mut t.prompt, n.prompt), (&mut t.cached, n.cached), (&mut t.read, n.read), (&mut t.generated, n.generated), (&mut t.drafted, n.drafted), (&mut t.accepted, n.accepted)] {
        *t += n;
    }
    log.finished += 1;
    log.end(entry(id, ended(&d.finish), at, n));
}

/// Request `id`, which came `at`, failed: prints why.
pub fn failed(id: usize, at: Instant, why: &str) {
    line(&request(id, &red("error"), why));
    let mut log = LOG.lock().unwrap();
    log.errors += 1;
    log.end(json!({"id": id, "state": "error", "arrived_ms": since_start(at)}));
}

/// What is going on, in JSON (README.md has the fields): at most `EVERY` and an engine's step old.
pub fn metrics() -> String {
    LOG.lock().unwrap().metrics.clone()
}

/// What there is to show.
pub struct Now {
    pub rows: Vec<Row>,
    /// How many more wait.
    pub queued: usize,
    /// None: none is loaded.
    pub model: Option<Model>,
}

/// A request: its number, when it came, and what it is at.
#[derive(Clone)]
pub struct Row {
    pub id: usize,
    pub at: Instant,
    pub doing: Doing,
    pub n: Counts,
}

#[derive(Clone)]
pub struct Model {
    pub name: String,
    /// The most tokens of a conversation.
    pub max_len: usize,
    /// Tokens in the context, how many VRAM has room for, and of how many.
    pub context: (usize, usize, usize),
}

/// Shows `now` every now and then, or if it is `idle`.
pub fn status(idle: bool, now: impl FnOnce() -> Now) {
    let mut log = LOG.lock().unwrap();
    if !idle && log.made.is_some_and(|t| t.elapsed() < EVERY) {
        return;
    }
    log.made = Some(Instant::now());
    let now = now();
    log.measure(&now);
    let Now { rows, queued, model: Some(Model { context, .. }) } = now else { return };
    if !terminal() && (idle || log.drawn.is_some_and(|t| t.elapsed().as_secs() < 60)) {
        return;
    }
    let first = log.drawn.replace(Instant::now()).is_none();
    let speed = log.speed(rows.iter().map(|r| r.n.generated).sum());
    let mut all = summary(&rows, queued, speed, context);
    let files = std::fs::read_dir("/proc/self/fdinfo").into_iter().flatten().flatten();
    let short = missing(files.filter_map(|f| std::fs::read_to_string(f.path()).ok())) >> 20;
    if short >= SHORT {
        all += &dim(&format!("  {short} MiB of VRAM moved to system RAM"));
    }
    if terminal() {
        let before = log.block.len();
        log.block = std::iter::once(dim(HEAD)).chain(rows.iter().map(|r| row(r.id, &r.doing))).chain([all]).collect();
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
    LazyLock::force(&START);
    LOG.lock().unwrap().measure(&Now { rows: Vec::new(), queued: 0, model: None });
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
pub fn done(Done { n: d, .. }: &Done, all: f64) -> String {
    let (read, wrote) = (d.prompt_ms / 1e3, d.gen_ms / 1e3);
    // of a client that left before it wrote, that is not known
    let wait = if wrote > 0.0 { all - read - wrote } else { 0.0 };
    let [wait, read, write] = [wait, read, wrote].map(|s| if s < 0.1 { "-".into() } else { time(s) });
    // (a prompt whose client left is not read to its end)
    let new = if d.generated == 0 { d.read } else { d.prompt - d.cached };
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

fn summary(rows: &[Row], queued: usize, speed: f64, (used, vram, of): (usize, usize, usize)) -> String {
    let n = |f: fn(&Doing) -> bool| rows.iter().filter(|r| f(&r.doing)).count();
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
    let tools = Done { finish: Finish::Tools, n: Counts { prompt: 104_210, cached: 103_880, generated: 612, prompt_ms: 400.0, gen_ms: 7286.0, ..Counts::default() } };
    let long = Done { finish: Finish::Stop, n: Counts { prompt: 98_000, generated: 1204, prompt_ms: 64_100.0, gen_ms: 15_240.0, ..Counts::default() } };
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
    let at = |id, doing| Row { id, at: Instant::now(), doing, n: Counts::default() };
    assert_eq!(summary(&[at(7, w)], 0, 78.0, (104_200, 262_144, 262_144)), "1 writing, 78 tok/s, context pool 104k of 262k (39% full)");
    assert_eq!(summary(&[at(7, w), at(8, w), at(9, Doing::Waiting(""))], 2, 150.0, (166_000, 471_860, 2_097_152)), "2 writing, 3 waiting, 150 tok/s, context pool 166k of 2.10M (7% full, past 22% in system RAM)");
    let gpu = |total, here| format!("drm-driver:\tamdgpu\ndrm-total-vram:\t{total} KiB\ndrm-resident-vram:\t{here} KiB\n");
    assert_eq!(missing(["pos:\t0\n".into(), gpu(5000, 5000), gpu(5000, 4000)].into_iter()), 1000 << 10);
    assert_eq!(missing([String::new()].into_iter()), 0);
    assert_eq!(summary(&[], 0, 0.0, (5, 10, 10)), "idle, context pool 5 of 10 (50% full)");
}

#[test]
fn metrics_add_up() {
    LazyLock::force(&START);
    let at = Instant::now();
    let n = Counts { prompt: 100, cached: 60, read: 40, generated: 10, drafted: 20, accepted: 8, prompt_ms: 20.4, gen_ms: 99.6, first: Some(at) };
    let mut log = Log::new();
    (log.total, log.finished) = (n, 1);
    (0..KEPT + 1).for_each(|id| log.end(entry(id, "done", at, &n)));
    let waiting = Row { id: 71, at, doing: Doing::Waiting("for room"), n: Counts { prompt: 5, ..Counts::default() } };
    let writing = Row { id: 70, at, doing: Doing::Writing { context: 110, tokens: 10, time: EVERY }, n };
    log.measure(&Now { rows: vec![writing, waiting], queued: 3, model: Some(Model { name: "m".into(), max_len: 50, context: (1, 2, 3) }) });
    let v: Value = serde_json::from_str(&log.metrics).unwrap();
    // those that are done and those that go on
    assert_eq!(v["total"], json!({"finished": 1, "errors": 0, "prompt": 205, "cached": 120, "read": 80, "generated": 20, "drafted": 40, "accepted": 16}));
    assert_eq!((&v["context"], &v["queued"]), (&json!({"used": 1, "vram": 2, "size": 3, "max_len": 50}), &json!(3)));
    let (a, b) = (&v["active"][0], &v["active"][1]);
    assert_eq!((&a["state"], &a["read_ms"], &a["write_ms"], &a["first_token_ms"]), (&json!("writing"), &json!(20), &json!(100), &a["arrived_ms"]));
    assert_eq!((&b["state"], &b["why"], &b["first_token_ms"]), (&json!("waiting"), &json!("for room"), &Value::Null));
    // the oldest went
    let ended = v["ended"].as_array().unwrap();
    assert_eq!((ended.len(), &ended[0]["id"]), (KEPT, &json!(1)));
    assert!(ended[0]["ended_ms"].is_u64());
    log.measure(&Now { rows: Vec::new(), queued: 0, model: None });
    assert!(serde_json::from_str::<Value>(&log.metrics).unwrap()["context"].is_null());
}
