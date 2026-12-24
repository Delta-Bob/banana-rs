//! What the server needs of HTTP/1.1: a thread per connection, which reads a request, hands it on, and reads the next one
//! when that has been answered.

use std::io::{BufRead, BufReader, BufWriter, Error, ErrorKind, Read, Result, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// Most bytes of a request's head.
const HEAD: u64 = 64 << 10;

pub struct Request {
    pub method: String,
    /// Without the query.
    pub path: String,
    pub body: Vec<u8>,
    /// Whether the connection stays open after the answer.
    keep: bool,
    out: Reply,
}

/// The way back to the client. The connection takes no other request before it is dropped.
struct Reply {
    w: BufWriter<TcpStream>,
    _open: mpsc::Sender<()>,
}

impl Write for Reply {
    fn write(&mut self, b: &[u8]) -> Result<usize> {
        self.w.write(b)
    }
    fn flush(&mut self) -> Result<()> {
        self.w.flush()
    }
}

impl Request {
    fn head(&mut self, status: u16, headers: &str) -> Result<()> {
        let reason = match status { 200 => "OK", 204 => "No Content", 404 => "Not Found", _ => "Bad Request" };
        let close = if self.keep { "" } else { "Connection: close\r\n" };
        write!(self.out, "HTTP/1.1 {status} {reason}\r\nAccess-Control-Allow-Origin: *\r\n{close}{headers}\r\n")
    }

    /// Answers with JSON, or with `headers` alone if there is none. That the client is gone is no error.
    pub fn respond(mut self, status: u16, headers: &str, json: Option<&str>) {
        let length = json.map_or(String::new(), |b| format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
        let body = json.filter(|_| self.method != "HEAD").unwrap_or("");
        let _ = self.head(status, &format!("{headers}{length}")).and_then(|_| self.out.write_all(body.as_bytes())).and_then(|_| self.out.flush());
    }

    /// Begins an answer of server-sent events, in chunks (`api::chunk`).
    pub fn stream(mut self) -> Result<Box<dyn Write + Send>> {
        self.head(200, "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n")?;
        self.out.flush()?;
        Ok(Box::new(self.out))
    }
}

/// Calls `handle` with each request, on the thread of its connection.
pub fn serve(listener: TcpListener, handle: impl Fn(Request) + Send + Sync + 'static) {
    let handle = Arc::new(handle);
    for c in listener.incoming() {
        let handle = handle.clone();
        let spawned = c.and_then(|c| std::thread::Builder::new().spawn(move || connection(c, &*handle)));
        if spawned.is_err() {
            std::thread::sleep(Duration::from_millis(100)); // too many open files, or threads
        }
    }
}

fn connection(c: TcpStream, handle: &impl Fn(Request)) -> Result<()> {
    c.set_nodelay(true)?;
    // one that does not read what it asked for must not hold up the others
    c.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut r = BufReader::new(c.try_clone()?);
    loop {
        let (open, answered) = mpsc::channel();
        let out = Reply { w: BufWriter::new(c.try_clone()?), _open: open };
        let mut req = Request { method: String::new(), path: String::new(), body: Vec::new(), keep: false, out };
        match read(&mut r, &mut req) {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(e) => {
                if e.kind() == ErrorKind::InvalidData {
                    req.respond(400, "", Some(r#"{"error":{"message":"not a valid HTTP request","type":"invalid_request_error"}}"#));
                    // closing with something unread could cost the client the answer
                    c.shutdown(std::net::Shutdown::Write)?;
                    c.set_read_timeout(Some(Duration::from_secs(1)))?;
                    std::io::copy(&mut r.take(1 << 20), &mut std::io::sink())?;
                }
                return Err(e);
            }
        }
        let keep = req.keep;
        handle(req);
        let _ = answered.recv(); // no message: `out` is gone
        if !keep {
            return Ok(());
        }
    }
}

fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, what)
}

/// Reads a request; false: the client has closed the connection.
fn read(r: &mut BufReader<TcpStream>, req: &mut Request) -> Result<bool> {
    let mut left = HEAD;
    let mut line = |r: &mut BufReader<TcpStream>| {
        let mut s = String::new();
        left -= r.take(left).read_line(&mut s)? as u64;
        if s.ends_with('\n') { Ok(s.trim_end().to_string()) } else if s.is_empty() && left > 0 { Err(ErrorKind::UnexpectedEof.into()) } else { Err(bad("head")) }
    };
    let first = loop {
        match line(r) {
            Ok(l) if l.is_empty() => {} // some send one after a body
            Ok(l) => break l,
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
    };
    let mut parts = first.split(' ');
    let (Some(method), Some(url), Some(version), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else { return Err(bad("request line")) };
    req.method = method.into();
    req.path = url.split('?').next().unwrap().trim_end_matches('/').into();
    req.keep = match version { "HTTP/1.1" => true, "HTTP/1.0" => false, _ => return Err(bad("version")) };
    let (mut length, mut chunked, mut expects) = (None, false, false);
    loop {
        let l = line(r)?;
        if l.is_empty() {
            break;
        }
        let (k, v) = l.split_once(':').ok_or_else(|| bad("header"))?;
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => length = Some(v.parse::<u64>().map_err(|_| bad("length"))?),
            "transfer-encoding" if v.eq_ignore_ascii_case("chunked") => chunked = true,
            "transfer-encoding" => return Err(bad("encoding")),
            "connection" if v.eq_ignore_ascii_case("close") => req.keep = false,
            "expect" => expects = v.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    if expects {
        req.out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        req.out.flush()?;
    }
    let mut body = |r: &mut BufReader<TcpStream>, n: u64| {
        if r.take(n).read_to_end(&mut req.body)? as u64 == n { Ok(()) } else { Err(Error::from(ErrorKind::UnexpectedEof)) }
    };
    if !chunked {
        body(r, length.unwrap_or(0))?;
        return Ok(true);
    }
    loop {
        let mut size = String::new();
        r.take(1024).read_line(&mut size)?;
        let n = u64::from_str_radix(size.split(';').next().unwrap().trim(), 16).map_err(|_| bad("chunk"))?;
        if n == 0 {
            break;
        }
        body(r, n)?;
        let mut end = [0; 2];
        r.read_exact(&mut end)?;
        if end != *b"\r\n" {
            return Err(bad("chunk"));
        }
    }
    while !line(r)?.is_empty() {} // trailers
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sends `text`, and returns all that comes back until the server closes the connection.
    fn ask(port: u16, text: &str) -> String {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        c.write_all(text.as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        s
    }

    #[test]
    fn requests() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || serve(listener, |req| {
            let body = format!("{} {} {}", req.method, req.path, String::from_utf8_lossy(&req.body));
            if req.path == "/stream" {
                let mut w = req.stream().unwrap();
                // it goes on after the handler
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(50));
                    crate::api::chunk(&mut w, body.as_bytes()).unwrap();
                    w.write_all(b"0\r\n\r\n").unwrap();
                });
            } else {
                req.respond(200, "", Some(&body));
            }
        }));
        let close = "Connection: close\r\n\r\n";
        // one after the other on a connection, sent at once: a length, chunks, a stream
        let s = ask(port, &format!("POST /a/?q=1 HTTP/1.1\r\ncontent-length: 5\r\n\r\nhello\r\nPOST /b HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\nPOST /stream HTTP/1.1\r\nContent-Length: 1\r\n\r\nzGET /c HTTP/1.1\r\n{close}"));
        let at: Vec<usize> = ["POST /a hello", "POST /b abcde", "POST /stream z\r\n0\r\n\r\n", "GET /c "].iter().map(|w| s.find(w).unwrap_or_else(|| panic!("no {w} in {s}"))).collect();
        assert!(at.is_sorted());
        assert!(ask(port, &format!("POST /e HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n{close}ok")).starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK"));
        assert!(ask(port, "GET /old HTTP/1.0\r\n\r\n").ends_with("GET /old "));
        assert!(ask(port, &format!("HEAD /h HTTP/1.1\r\n{close}")).ends_with("Content-Length: 8\r\n\r\n"));
        for wrong in ["nonsense\r\n\r\n", "GET / HTTP/1.1\r\nno colon\r\n\r\n", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nxyz\r\n", &format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(HEAD as usize))] {
            assert!(ask(port, wrong).starts_with("HTTP/1.1 400 "), "{:.40}", wrong);
        }
        // idle connections hold up none of many that come at the same time
        let idle: Vec<_> = (0..50).map(|_| TcpStream::connect(("127.0.0.1", port)).unwrap()).collect();
        let all: Vec<_> = (0..100).map(|i| std::thread::spawn(move || ask(port, &format!("GET /{i} HTTP/1.1\r\nConnection: close\r\n\r\n")).contains(&format!("GET /{i} ")))).collect();
        assert!(all.into_iter().all(|t| t.join().unwrap()));
        drop(idle);
    }
}
