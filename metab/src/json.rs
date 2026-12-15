//! A small JSON reader, enough for spectral library exports (GNPS and MoNA
//! JSON): a value parser and a splitter for top-level arrays read from a
//! stream, so that multi-gigabyte exports are parsed one record at a time.

use std::io::{self, BufRead};

/// A JSON value. Numbers are kept as their source text (see [`Value::num`]).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    /// Member `k` of an object.
    pub fn get(&self, k: &str) -> Option<&Value> {
        match self {
            Value::Obj(m) => m.iter().find(|(key, _)| key == k).map(|(_, v)| v),
            _ => None,
        }
    }

    /// String or number as text; `None` for other values.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Num(s) => Some(s),
            _ => None,
        }
    }

    /// Member `k` as text, or "" when missing or not a string or number.
    pub fn str_of(&self, k: &str) -> &str {
        self.get(k).and_then(Value::as_str).unwrap_or("")
    }

    pub fn as_array(&self) -> &[Value] {
        match self {
            Value::Arr(v) => v,
            _ => &[],
        }
    }

    /// Number, or a string holding a number.
    pub fn num(&self) -> Option<f64> {
        self.as_str().and_then(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite())
    }
}

fn err(msg: &str, pos: usize) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("JSON: {msg} at byte {pos}"))
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn lit(&mut self, s: &[u8], v: Value) -> io::Result<Value> {
        if self.b[self.i..].starts_with(s) {
            self.i += s.len();
            Ok(v)
        } else {
            Err(err("bad literal", self.i))
        }
    }

    fn hex4(&mut self) -> io::Result<u32> {
        let h = self.b.get(self.i..self.i + 4).ok_or_else(|| err("short \\u escape", self.i))?;
        let s = std::str::from_utf8(h).map_err(|_| err("bad \\u escape", self.i))?;
        let v = u32::from_str_radix(s, 16).map_err(|_| err("bad \\u escape", self.i))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> io::Result<String> {
        self.i += 1; // opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.b.get(self.i) else {
                return Err(err("unterminated string", self.i));
            };
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.b.get(self.i) else {
                        return Err(err("bad escape", self.i));
                    };
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp) && self.b[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(err("bad escape", self.i)),
                    }
                }
                _ => out.push(c),
            }
        }
        Ok(String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn value(&mut self, depth: usize) -> io::Result<Value> {
        if depth > 200 {
            return Err(err("nesting too deep", self.i));
        }
        self.ws();
        let Some(&c) = self.b.get(self.i) else {
            return Err(err("unexpected end", self.i));
        };
        match c {
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                self.ws();
                if self.b.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Value::Obj(m));
                }
                loop {
                    self.ws();
                    if self.b.get(self.i) != Some(&b'"') {
                        return Err(err("expected key", self.i));
                    }
                    let k = self.string()?;
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err(err("expected ':'", self.i));
                    }
                    self.i += 1;
                    let v = self.value(depth + 1)?;
                    m.push((k, v));
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Value::Obj(m));
                        }
                        _ => return Err(err("expected ',' or '}'", self.i)),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Value::Arr(v));
                }
                loop {
                    v.push(self.value(depth + 1)?);
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Value::Arr(v));
                        }
                        _ => return Err(err("expected ',' or ']'", self.i)),
                    }
                }
            }
            b'"' => Ok(Value::Str(self.string()?)),
            b't' => self.lit(b"true", Value::Bool(true)),
            b'f' => self.lit(b"false", Value::Bool(false)),
            b'n' => self.lit(b"null", Value::Null),
            b'-' | b'0'..=b'9' => {
                let s = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                Ok(Value::Num(String::from_utf8_lossy(&self.b[s..self.i]).into_owned()))
            }
            // Python's json writes NaN and Infinity; read them as null
            b'N' => self.lit(b"NaN", Value::Null),
            b'I' => self.lit(b"Infinity", Value::Null),
            _ => Err(err("unexpected character", self.i)),
        }
    }
}

/// Parse one JSON document.
pub fn parse(b: &[u8]) -> io::Result<Value> {
    let mut p = Parser { b, i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != b.len() {
        return Err(err("trailing data", p.i));
    }
    Ok(v)
}

/// Read a stream holding one top-level JSON array and call `f` with the
/// bytes of each element, without holding the whole array in memory.
pub fn for_each_array_element(mut r: impl BufRead, mut f: impl FnMut(&[u8])) -> io::Result<()> {
    let mut cur: Vec<u8> = Vec::new();
    let (mut depth, mut in_str, mut esc, mut started) = (0usize, false, false, false);
    let mut pos = 0usize;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        let n = buf.len();
        for &c in buf {
            pos += 1;
            if !started {
                match c {
                    b'[' => started = true,
                    b' ' | b'\t' | b'\n' | b'\r' => {}
                    0xEF | 0xBB | 0xBF => {} // UTF-8 byte order mark
                    _ => return Err(err("expected a top-level array", pos)),
                }
                continue;
            }
            if in_str {
                cur.push(c);
                if esc {
                    esc = false;
                } else if c == b'\\' {
                    esc = true;
                } else if c == b'"' {
                    in_str = false;
                }
                continue;
            }
            match c {
                b'"' => {
                    in_str = true;
                    cur.push(c);
                }
                b'{' | b'[' => {
                    depth += 1;
                    cur.push(c);
                }
                b'}' | b']' if depth > 0 => {
                    depth -= 1;
                    cur.push(c);
                }
                b']' => {
                    // end of the top-level array
                    if cur.iter().any(|c| !c.is_ascii_whitespace()) {
                        f(&cur);
                    }
                    return Ok(());
                }
                b',' if depth == 0 => {
                    f(&cur);
                    cur.clear();
                }
                b' ' | b'\t' | b'\n' | b'\r' if depth == 0 => {}
                _ => cur.push(c),
            }
        }
        r.consume(n);
    }
    if started {
        Err(err("unterminated top-level array", pos))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        let v = parse(br#" {"a": [1, -2.5e3, true, null], "b": "x\"y\\z\u00e9\ud83d\ude00", "c": {}} "#).unwrap();
        assert_eq!(v.get("a").unwrap().as_array().len(), 4);
        assert_eq!(v.get("a").unwrap().as_array()[1].num(), Some(-2500.0));
        assert_eq!(v.str_of("b"), "x\"y\\z\u{e9}\u{1F600}");
        assert_eq!(v.get("c"), Some(&Value::Obj(vec![])));
        assert_eq!(v.str_of("missing"), "");
        assert!(parse(b"{\"a\": 1,}").is_err());
        assert!(parse(b"[1] 2").is_err());
    }

    #[test]
    fn array_stream() {
        let text = b"[\n{\"s\": \"a,]}\"}, {\"t\": [1, {\"u\": 2}]},\n 3 ]";
        let mut out = Vec::new();
        // a tiny buffer exercises elements split across reads
        for_each_array_element(std::io::BufReader::with_capacity(3, &text[..]), |b| out.push(parse(b).unwrap())).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].str_of("s"), "a,]}");
        assert_eq!(out[2].num(), Some(3.0));
        let mut n = 0;
        for_each_array_element(&b"[]"[..], |_| n += 1).unwrap();
        assert_eq!(n, 0);
    }
}
