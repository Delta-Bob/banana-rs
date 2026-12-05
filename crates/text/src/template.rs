//! The model's Jinja chat template, rendered with minijinja.
//!
//! The HF template uses two things minijinja lacks: Python-style `tojson(sort_keys=..., separators=...)` and
//! the `{% generation %}` block tag (training-only). `tojson` is replaced with a Python-compatible version
//! and the generation tags are stripped.

use std::path::Path;

use anyhow::Result;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde::Serialize;

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let src = std::fs::read_to_string(model_dir.as_ref().join("chat_template.jinja"))?;
        Self::from_source(&src)
    }

    pub fn from_source(src: &str) -> Result<Self> {
        let src = src
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "")
            .replace("{% generation %}", "")
            .replace("{% endgeneration %}", "");
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", tojson);
        // Python's dict.get(key[, default]), which Qwen's template uses
        env.set_unknown_method_callback(|_state, v, name, args| match (name, v.kind(), args) {
            ("get", ValueKind::Map, [k, rest @ ..]) if rest.len() <= 1 => {
                let x = v.get_item(k)?;
                Ok(if x.is_undefined() { rest.first().cloned().unwrap_or(Value::from(())) } else { x })
            }
            _ => Err(Error::new(ErrorKind::UnknownMethod, format!("{name} on {}", v.kind()))),
        });
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", src)?;
        Ok(Self { env })
    }

    /// Renders a conversation. `ctx` holds `messages`, and optionally `tools` and `reasoning_effort`.
    pub fn render<S: Serialize>(&self, ctx: S) -> Result<String> {
        Ok(self.env.get_template("chat")?.render(ctx)?)
    }
}

/// Python `json.dumps(x, ensure_ascii=False, sort_keys=..., separators=...)`, as HF's chat templates use.
fn tojson(v: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let seps: Option<Vec<String>> = kwargs.get("separators")?;
    let indent: Option<Value> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    if indent.is_some_and(|i| !i.is_none()) {
        return Err(Error::new(ErrorKind::InvalidOperation, "tojson(indent=...) is not supported"));
    }
    let (item, kv) = match seps.as_deref() {
        Some([a, b]) => (a.clone(), b.clone()),
        None => (", ".to_string(), ": ".to_string()),
        _ => return Err(Error::new(ErrorKind::InvalidOperation, "separators must be a pair")),
    };
    let mut out = String::new();
    dump(v, sort_keys, &item, &kv, &mut out)?;
    Ok(Value::from_safe_string(out))
}

fn dump(v: &Value, sort: bool, item: &str, kv: &str, out: &mut String) -> Result<(), Error> {
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if let Some(i) = v.as_i64() {
                out.push_str(&i.to_string());
            } else {
                out.push_str(&py_float(f64::try_from(v.clone())?));
            }
        }
        ValueKind::String => out.push_str(&serde_json::to_string(v.as_str().unwrap_or_default()).unwrap()),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                dump(&x, sort, item, kv, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if sort {
                keys.sort_by_key(|k| k.to_string());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                out.push_str(&serde_json::to_string(&k.to_string()).unwrap());
                out.push_str(kv);
                dump(&v.get_item(k)?, sort, item, kv, out)?;
            }
            out.push('}');
        }
        _ => return Err(Error::new(ErrorKind::InvalidOperation, format!("cannot serialize {v:?} to JSON"))),
    }
    Ok(())
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form outside 1e-4 <= |x| < 1e16.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{f:e}"); // e.g. 1e-5, 1.5e20
        let (m, e) = s.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let s = format!("{f}");
    if s.contains('.') { s } else { format!("{s}.0") }
}

#[cfg(test)]
mod tests {
    use super::py_float;

    #[test]
    fn python_float_repr() {
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(py_float(0.1), "0.1");
        assert_eq!(py_float(1e-5), "1e-05");
        assert_eq!(py_float(1.5e20), "1.5e+20");
        assert_eq!(py_float(-2.25), "-2.25");
    }
}
