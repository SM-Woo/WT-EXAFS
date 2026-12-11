//! Defensive readers for Larix `.larix` sessions and Athena `.prj` projects (1:1 parity with
//! `wtexafs.io.larix`). Neither reader performs background removal: groups holding only mu(E)
//! are reported with actionable guidance to extract chi(k) in Larix/Athena first.

use crate::ascii::assess_axis_quality;
use crate::util::{base_name, fnum, py_float, py_list_repr, splitlines};
use crate::{IoError, IoResult};
use base64::Engine as _;
use flate2::read::GzDecoder;
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use wtexafs_core::Spectrum;

pub const MU_ONLY_GUIDANCE: &str = "contains only mu(E) (no chi(k)). wtexafs does not perform \
background removal (AUTOBK): open the file in Larix/Athena, run background subtraction to obtain \
chi(k), then save the session/project again or export chi(k) as .chi/.xdi.";
const LABEL_KEYS: [&str; 5] = ["label", "__name__", "groupname", "filename", "name"];

/// Group listing entry (superset of `ProjectGroupInfo` in `app/frontend/src/types.ts`).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProjectGroupInfo {
    pub group_id: String,
    pub label: String,
    pub has_k: bool,
    pub has_chi: bool,
    pub has_mu: bool,
    pub arrays: Vec<String>,
}

fn read_maybe_gzip(data: &[u8]) -> IoResult<Vec<u8>> {
    if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
        let mut out = Vec::new();
        GzDecoder::new(data).read_to_end(&mut out).map_err(|e| {
            IoError::Value(format!("Could not decompress gzip project file: {e}"))
        })?;
        Ok(out)
    } else {
        Ok(data.to_vec())
    }
}

// --------------------------------------------------------------------------- dynamic values

/// Ordered dynamic value mirroring the Python objects produced by `json.loads` + decoding.
#[derive(Debug, Clone)]
enum LVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<LVal>),
    Dict(Vec<(String, LVal)>),
    Complex(f64, f64),
    /// numpy array: flattened data (real part), shape, dtype kind (`b i u f c U`).
    Arr { data: Vec<f64>, shape: Vec<usize>, kind: char },
}

impl LVal {
    fn get(&self, key: &str) -> Option<&LVal> {
        match self {
            LVal::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            LVal::Str(s) => Some(s),
            _ => None,
        }
    }

    fn to_json(&self) -> Value {
        match self {
            LVal::Null => Value::Null,
            LVal::Bool(b) => json!(b),
            LVal::Int(i) => json!(i),
            LVal::Float(f) => fnum(*f),
            LVal::Str(s) => json!(s),
            LVal::List(l) => Value::Array(l.iter().map(LVal::to_json).collect()),
            LVal::Dict(d) => {
                Value::Object(d.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
            }
            LVal::Complex(a, b) => json!([fnum(*a), fnum(*b)]),
            LVal::Arr { data, shape, .. } => {
                if data.len() <= 64 {
                    Value::Array(data.iter().map(|v| fnum(*v)).collect())
                } else {
                    json!(format!("<ndarray shape={shape:?}>"))
                }
            }
        }
    }
}

fn dict_set(d: &mut Vec<(String, LVal)>, k: String, v: LVal) {
    if let Some(slot) = d.iter_mut().find(|(kk, _)| *kk == k) {
        slot.1 = v;
    } else {
        d.push((k, v));
    }
}

/// Minimal JSON parser (Python `json.loads` semantics): ordered objects, exact float parsing
/// (`str::parse::<f64>` is correctly rounded), `NaN`/`Infinity` literals, and `object_hook`
/// (`npjson_hook`) applied to every object bottom-up.
struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        Err(format!("{msg} at char {}", self.i))
    }

    fn lit(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<LVal, String> {
        self.ws();
        let Some(&c) = self.s.get(self.i) else { return self.err("Expecting value") };
        match c {
            b'{' => {
                self.i += 1;
                let mut d = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        if self.s.get(self.i) != Some(&b'"') {
                            return self.err("Expecting property name");
                        }
                        let k = self.string()?;
                        self.ws();
                        if self.s.get(self.i) != Some(&b':') {
                            return self.err("Expecting ':'");
                        }
                        self.i += 1;
                        let v = self.value()?;
                        dict_set(&mut d, k, v);
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => return self.err("Expecting ',' or '}'"),
                        }
                    }
                }
                npjson_hook(LVal::Dict(d))
            }
            b'[' => {
                self.i += 1;
                let mut l = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(LVal::List(l));
                }
                loop {
                    l.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(LVal::List(l));
                        }
                        _ => return self.err("Expecting ',' or ']'"),
                    }
                }
            }
            b'"' => self.string().map(LVal::Str),
            _ if self.lit("true") => Ok(LVal::Bool(true)),
            _ if self.lit("false") => Ok(LVal::Bool(false)),
            _ if self.lit("null") => Ok(LVal::Null),
            _ if self.lit("NaN") => Ok(LVal::Float(f64::NAN)),
            _ if self.lit("Infinity") => Ok(LVal::Float(f64::INFINITY)),
            _ if self.lit("-Infinity") => Ok(LVal::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    fn number(&mut self) -> Result<LVal, String> {
        let start = self.i;
        while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
            self.i += 1;
        }
        let t = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
        if t.is_empty() {
            return self.err("Expecting value");
        }
        if !t.contains(['.', 'e', 'E']) {
            if let Ok(v) = t.parse::<i64>() {
                return Ok(LVal::Int(v));
            }
        }
        t.parse::<f64>().map(LVal::Float).or_else(|_| self.err("Invalid number"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).and_then(|b| std::str::from_utf8(b).ok());
        let v = h.and_then(|h| u32::from_str_radix(h, 16).ok());
        self.i += 4;
        v.ok_or_else(|| format!("Invalid \\uXXXX escape at char {}", self.i))
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.s.get(self.i) else { return self.err("Unterminated string") };
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|e| e.to_string()),
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else { return self.err("Unterminated string") };
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xd800..0xdc00).contains(&cp) && self.s[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                cp = 0x10000 + ((cp - 0xd800) << 10) + (lo.wrapping_sub(0xdc00) & 0x3ff);
                            }
                            char::from_u32(cp).unwrap_or('\u{fffd}')
                        }
                        _ => return self.err("Invalid escape"),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => out.push(c),
            }
        }
    }
}

fn json_loads(text: &str) -> Result<LVal, String> {
    let mut p = JsonParser { s: text.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        return p.err("Extra data");
    }
    Ok(v)
}

/// numpy dtype spec -> (kind, itemsize, little_endian).
fn parse_dtype(s: &str) -> Option<(char, usize, bool)> {
    let s = s.trim();
    let named = match s {
        "float64" | "float" | "f8" | "double" => Some(('f', 8)),
        "float32" | "f4" | "single" => Some(('f', 4)),
        "int64" | "int" | "i8" => Some(('i', 8)),
        "int32" | "i4" => Some(('i', 4)),
        "int16" | "i2" => Some(('i', 2)),
        "int8" | "i1" => Some(('i', 1)),
        "uint64" | "u8" => Some(('u', 8)),
        "uint32" | "u4" => Some(('u', 4)),
        "uint16" | "u2" => Some(('u', 2)),
        "uint8" | "u1" => Some(('u', 1)),
        "complex128" | "complex" | "c16" => Some(('c', 16)),
        "complex64" | "c8" => Some(('c', 8)),
        "bool" | "b1" | "?" => Some(('b', 1)),
        _ => None,
    };
    if let Some((k, n)) = named {
        return Some((k, n, true));
    }
    let mut chars = s.chars();
    let order = chars.next()?;
    let little = match order {
        '<' | '=' | '|' => true,
        '>' => false,
        _ => return None,
    };
    let rest: String = chars.collect();
    let (k, n) = parse_dtype(&rest).map(|(k, n, _)| (k, n))?;
    Some((k, n, little))
}

fn arr_from_bytes(raw: &[u8], dtype: &str) -> Result<(Vec<f64>, char), String> {
    let (kind, size, little) = parse_dtype(dtype).ok_or_else(|| format!("unsupported dtype {dtype:?}"))?;
    let step = size;
    if raw.len() % step != 0 {
        return Err("buffer size must be a multiple of element size".into());
    }
    let mut out = Vec::with_capacity(raw.len() / step);
    for chunk in raw.chunks_exact(step) {
        let mut b = chunk.to_vec();
        if !little {
            b.reverse();
        }
        let v = match (kind, size) {
            ('f', 8) => f64::from_le_bytes(b[..8].try_into().unwrap()),
            ('f', 4) => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            ('c', 16) => {
                let mut re = chunk[..8].to_vec();
                if !little {
                    re.reverse();
                }
                f64::from_le_bytes(re[..8].try_into().unwrap())
            }
            ('c', 8) => {
                let mut re = chunk[..4].to_vec();
                if !little {
                    re.reverse();
                }
                f32::from_le_bytes(re[..4].try_into().unwrap()) as f64
            }
            ('i', n) => {
                let mut buf = [0u8; 8];
                buf[..n].copy_from_slice(&b[..n]);
                if b[n - 1] & 0x80 != 0 {
                    buf[n..].fill(0xff);
                }
                i64::from_le_bytes(buf) as f64
            }
            ('u', n) | ('b', n) => {
                let mut buf = [0u8; 8];
                buf[..n].copy_from_slice(&b[..n]);
                u64::from_le_bytes(buf) as f64
            }
            _ => return Err(format!("unsupported dtype {dtype:?}")),
        };
        out.push(v);
    }
    Ok((out, kind))
}

fn shape_of(v: &LVal) -> Option<Vec<usize>> {
    match v {
        LVal::List(l) => {
            let mut out = Vec::new();
            for x in l {
                match x {
                    LVal::Int(i) if *i >= 0 => out.push(*i as usize),
                    LVal::Float(f) if *f >= 0.0 && f.fract() == 0.0 => out.push(*f as usize),
                    _ => return None,
                }
            }
            Some(out)
        }
        LVal::Int(i) if *i >= 0 => Some(vec![*i as usize]),
        _ => None,
    }
}

fn b64(s: &str) -> Result<Vec<u8>, String> {
    base64::engine::general_purpose::STANDARD.decode(s.trim()).map_err(|e| e.to_string())
}

fn decode_b64ndarray(d: &LVal) -> Result<LVal, String> {
    let dtype = d.get("dtype").and_then(LVal::as_str).ok_or("b64ndarray without dtype")?;
    let raw = b64(d.get("value").and_then(LVal::as_str).ok_or("b64ndarray without value")?)?;
    let (data, kind) = arr_from_bytes(&raw, dtype)?;
    let shape = match d.get("shape").and_then(shape_of) {
        Some(s) => {
            if s.iter().product::<usize>() != data.len() {
                return Err("cannot reshape b64ndarray".into());
            }
            s
        }
        None => vec![data.len()],
    };
    Ok(LVal::Arr { data, shape, kind })
}

/// Flatten a nested list; returns (values, shape, kind) like `np.asarray(val)`.
fn flatten(v: &LVal) -> (Vec<f64>, Vec<usize>, char) {
    fn rec(v: &LVal, depth: usize, shape: &mut Vec<usize>, out: &mut Vec<f64>, kind: &mut char) {
        match v {
            LVal::List(l) => {
                if shape.len() <= depth {
                    shape.push(l.len());
                }
                for x in l {
                    rec(x, depth + 1, shape, out, kind);
                }
            }
            LVal::Bool(b) => out.push(f64::from(u8::from(*b))),
            LVal::Int(i) => {
                if *kind == 'b' {
                    *kind = 'i';
                }
                out.push(*i as f64)
            }
            LVal::Float(f) => {
                if matches!(*kind, 'b' | 'i') {
                    *kind = 'f';
                }
                out.push(*f)
            }
            LVal::Complex(a, _) => {
                *kind = 'c';
                out.push(*a)
            }
            _ => {
                *kind = 'U';
                out.push(f64::NAN)
            }
        }
    }
    let mut shape = Vec::new();
    let mut out = Vec::new();
    let mut kind = 'b';
    rec(v, 0, &mut shape, &mut out, &mut kind);
    if !matches!(v, LVal::List(_)) {
        shape.clear();
    }
    (out, shape, kind)
}

fn decode_array(obj: &LVal) -> Result<LVal, String> {
    let dtype = obj
        .get("__dtype__")
        .or_else(|| obj.get("dtype"))
        .and_then(LVal::as_str)
        .unwrap_or("float64")
        .to_string();
    let (dkind, _, _) = parse_dtype(&dtype).ok_or_else(|| format!("unsupported dtype {dtype:?}"))?;
    let shape = obj.get("__shape__").or_else(|| obj.get("shape")).and_then(shape_of);
    let val = obj
        .get("value")
        .or_else(|| obj.get("__b64__"))
        .or_else(|| obj.get("data"))
        .cloned()
        .unwrap_or(LVal::Null);
    let (data, mut ashape, kind) = match &val {
        LVal::Str(s) => {
            let (d, k) = arr_from_bytes(&b64(s)?, &dtype)?;
            let n = d.len();
            (d, vec![n], k)
        }
        LVal::List(l)
            if dkind == 'c' && l.len() == 2 && matches!(l[0], LVal::List(_)) =>
        {
            let (re, _, _) = flatten(&l[0]);
            let n = re.len();
            (re, vec![n], 'c')
        }
        other => {
            let (d, s, k) = flatten(other);
            let k = if obj.get("imag").is_some() && k != 'U' { 'c' } else { k };
            // `astype(dtype)` for numeric arrays.
            let k = if "biufc".contains(k) { dkind } else { k };
            (d, s, k)
        }
    };
    if let Some(s) = shape {
        if s.iter().product::<usize>() == data.len() {
            ashape = s;
        }
    }
    Ok(LVal::Arr { data, shape: ashape, kind })
}

fn npjson_hook(d: LVal) -> Result<LVal, String> {
    match d.get("_type_").and_then(LVal::as_str) {
        Some("b64ndarray") => decode_b64ndarray(&d),
        Some("complex") => match d.get("value") {
            Some(LVal::List(l)) if l.len() == 2 => {
                let f = |v: &LVal| match v {
                    LVal::Int(i) => *i as f64,
                    LVal::Float(x) => *x,
                    _ => f64::NAN,
                };
                Ok(LVal::Complex(f(&l[0]), f(&l[1])))
            }
            _ => Ok(d),
        },
        Some("tuple") | Some("namedtuple") => match d.get("value") {
            Some(LVal::List(l)) => Ok(LVal::List(l.clone())),
            Some(LVal::Dict(m)) => Ok(LVal::List(m.iter().map(|(k, _)| LVal::Str(k.clone())).collect())),
            Some(_) | None => Ok(d),
        },
        _ => Ok(d),
    }
}

/// Decode Larch JSON encodings (`__class__` / `_type_` / `b64ndarray`) recursively.
fn decode(obj: &LVal) -> Result<LVal, String> {
    let d = match obj {
        LVal::List(l) => return l.iter().map(decode).collect::<Result<_, _>>().map(LVal::List),
        LVal::Dict(d) => d,
        other => return Ok(other.clone()),
    };
    if obj.get("_type_").and_then(LVal::as_str) == Some("b64ndarray") {
        return decode_b64ndarray(obj);
    }
    let cls = match obj.get("__class__") {
        Some(LVal::Str(s)) => s.clone(),
        _ => String::new(),
    };
    if cls == "b64ndarray" {
        if let Some(raw) = obj.get("__value__") {
            return match raw {
                LVal::Str(s) => json_loads(s),
                other => decode(other),
            };
        }
    }
    let lc = cls.to_lowercase();
    if lc == "array" || lc == "ndarray" {
        return decode_array(obj);
    }
    if matches!(cls.as_str(), "List" | "Tuple" | "NamedTuple") {
        if let Some(LVal::List(v)) = obj.get("value") {
            return v.iter().map(decode).collect::<Result<_, _>>().map(LVal::List);
        }
    }
    let mut out: Vec<(String, LVal)> = Vec::new();
    if cls == "Dict" || cls == "dict" {
        if let (Some(LVal::Dict(inner)), 2) = (obj.get("value"), d.len()) {
            for (k, v) in inner {
                dict_set(&mut out, k.clone(), decode(v)?);
            }
            return Ok(LVal::Dict(out));
        }
        for (k, v) in d.iter().filter(|(k, _)| k != "__class__") {
            dict_set(&mut out, k.clone(), decode(v)?);
        }
        return Ok(LVal::Dict(out));
    }
    if let (Some(LVal::Dict(inner)), false) = (obj.get("value"), cls.is_empty()) {
        for (k, v) in inner {
            dict_set(&mut out, k.clone(), decode(v)?);
        }
    }
    for (k, v) in d {
        if k != "value" || cls.is_empty() {
            dict_set(&mut out, k.clone(), decode(v)?);
        }
    }
    Ok(LVal::Dict(out))
}

/// Parse real Larch `##LARIX:` sectioned session text into decoded symbols (ordered).
fn parse_larix_session_text(text: &str) -> Vec<(String, LVal)> {
    let lines = splitlines(text);
    let mut symbols: Vec<(String, LVal)> = Vec::new();
    let mut section = "_unknown_".to_string();
    let mut symname: Option<String> = None;
    for line in lines.iter().skip(1) {
        if line.starts_with("##<") {
            let mut sec = line.replace("##<", "").replace('>', "").trim().to_lowercase();
            if let Some((a, _)) = sec.split_once(':') {
                sec = a.trim().to_string();
            }
            section = if sec.starts_with('/') { "_unknown_".into() } else { sec };
            symname = None;
        } else if section == "symbols" {
            if line.starts_with("<:") && line.ends_with(":>") && line.len() >= 4 {
                symname = Some(line[2..line.len() - 2].to_string());
            } else if let (Some(name), false) = (&symname, line.trim().is_empty()) {
                if let Ok(v) = json_loads(line).and_then(|v| decode(&v)) {
                    dict_set(&mut symbols, name.clone(), v);
                }
            }
        }
    }
    // Attach display labels from _xasgroups (maps label -> symname).
    let pairs: Vec<(String, String)> = match symbols.iter().find(|(k, _)| k == "_xasgroups") {
        Some((_, LVal::Dict(x))) => x
            .iter()
            .filter_map(|(lab, g)| g.as_str().map(|g| (lab.clone(), g.to_string())))
            .collect(),
        _ => vec![],
    };
    for (lab, gname) in pairs {
        if let Some((_, LVal::Dict(g))) = symbols.iter_mut().find(|(k, _)| *k == gname) {
            if !g.iter().any(|(k, _)| k == "label") {
                g.push(("label".into(), LVal::Str(lab)));
            }
        }
    }
    symbols
}

fn numeric_1d(v: &LVal) -> Option<Vec<f64>> {
    match v {
        LVal::Arr { data, shape, kind } if shape.len() == 1 && data.len() > 1 && "iuf".contains(*kind) => {
            Some(data.clone())
        }
        LVal::List(l) if l.len() > 1 => l
            .iter()
            .map(|x| match x {
                LVal::Int(i) => Some(*i as f64),
                LVal::Float(f) => Some(*f),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn array_keys(g: &[(String, LVal)]) -> BTreeSet<String> {
    g.iter().filter(|(_, v)| numeric_1d(v).is_some()).map(|(k, _)| k.clone()).collect()
}

fn is_xas_group(g: &[(String, LVal)]) -> bool {
    let a = array_keys(g);
    (a.contains("k") && a.contains("chi")) || a.contains("energy")
}

type Group = (String, Vec<(String, LVal)>);

fn walk_groups(obj: &LVal, path: &str, found: &mut Vec<Group>) {
    match obj {
        LVal::Dict(d) => {
            if is_xas_group(d) {
                found.push((if path.is_empty() { "root".into() } else { path.into() }, d.clone()));
                return; // do not double-count nested sub-groups inside an XAS group
            }
            for (k, v) in d {
                if matches!(v, LVal::Dict(_) | LVal::List(_)) {
                    let p = if path.is_empty() { k.clone() } else { format!("{path}/{k}") };
                    walk_groups(v, &p, found);
                }
            }
        }
        LVal::List(l) => {
            for (i, v) in l.iter().enumerate() {
                walk_groups(v, &format!("{path}[{i}]"), found);
            }
        }
        _ => {}
    }
}

fn larix_groups(data: &[u8]) -> IoResult<Vec<Group>> {
    let raw = read_maybe_gzip(data)?;
    let text = String::from_utf8_lossy(&raw);
    if text.trim_start().starts_with("##LARIX:") {
        let symbols = parse_larix_session_text(&text);
        let mut found: Vec<Group> = Vec::new();
        if let Some((_, LVal::Dict(x))) = symbols.iter().find(|(k, _)| k == "_xasgroups") {
            for (_, g) in x {
                let Some(gname) = g.as_str() else { continue };
                if let Some((_, LVal::Dict(gd))) = symbols.iter().find(|(k, _)| k == gname) {
                    if is_xas_group(gd) && !found.iter().any(|(n, _)| n == gname) {
                        found.push((gname.to_string(), gd.clone()));
                    }
                }
            }
        }
        for (name, val) in &symbols {
            if name.starts_with('_') || found.iter().any(|(n, _)| n == name) {
                continue;
            }
            if let LVal::Dict(d) = val {
                if is_xas_group(d) {
                    found.push((name.clone(), d.clone()));
                }
            }
        }
        return Ok(found);
    }
    let doc = match json_loads(&text) {
        Ok(d) => d,
        Err(_) => {
            // Some sessions store one JSON document per line.
            let mut docs = Vec::new();
            for ln in splitlines(&text).iter().filter(|l| !l.trim().is_empty()) {
                docs.push(json_loads(ln).map_err(|e| {
                    IoError::Value(format!("Could not parse Larix session JSON: {e}"))
                })?);
            }
            LVal::List(docs)
        }
    };
    let decoded = decode(&doc).map_err(IoError::Value)?;
    let mut found = Vec::new();
    walk_groups(&decoded, "", &mut found);
    Ok(found)
}

fn label(g: &[(String, LVal)], gid: &str) -> String {
    for key in LABEL_KEYS {
        if let Some((_, LVal::Str(s))) = g.iter().find(|(k, _)| k == key) {
            if !s.is_empty() {
                return s.clone();
            }
        }
    }
    gid.to_string()
}

fn summary(gid: &str, g: &[(String, LVal)]) -> ProjectGroupInfo {
    let arrays = array_keys(g);
    ProjectGroupInfo {
        group_id: gid.to_string(),
        label: label(g, gid),
        has_k: arrays.contains("k"),
        has_chi: arrays.contains("chi") && arrays.contains("k"),
        has_mu: arrays.contains("mu"),
        arrays: arrays.into_iter().collect(),
    }
}

/// List groups in a `.larix` session (id, label, has_k/has_chi/has_mu, available arrays).
pub fn list_larix_groups_bytes(_filename: &str, data: &[u8]) -> IoResult<Vec<ProjectGroupInfo>> {
    Ok(larix_groups(data)?.iter().map(|(gid, g)| summary(gid, g)).collect())
}

fn select(groups: Vec<Group>, group_ids: Option<&[String]>, fname: &str) -> IoResult<Vec<Group>> {
    let Some(want) = group_ids else { return Ok(groups) };
    let mut by_id: HashMap<&str, &Group> = HashMap::new();
    let mut by_label: HashMap<String, &Group> = HashMap::new();
    for g in &groups {
        by_id.insert(&g.0, g);
        by_label.insert(label(&g.1, &g.0), g);
    }
    let mut out = Vec::new();
    for w in want {
        if let Some(g) = by_id.get(w.as_str()) {
            out.push((w.clone(), g.1.clone()));
        } else if let Some(g) = by_label.get(w) {
            out.push((*g).clone());
        } else {
            let ids: Vec<&str> = groups.iter().map(|g| g.0.as_str()).collect();
            return Err(IoError::Key(format!(
                "Group '{w}' not found in {fname}; available: {}",
                py_list_repr(&ids)
            )));
        }
    }
    Ok(out)
}

/// Load chi(k) from Larix groups (`w_in = 0`: stored FT kweight is NOT applied to chi).
///
/// With `group_ids = None` mu-only groups are skipped (errors if none has chi). Explicitly
/// requested mu-only groups error with extraction guidance.
pub fn load_larix_spectra_bytes(
    filename: &str,
    data: &[u8],
    group_ids: Option<&[String]>,
) -> IoResult<Vec<Spectrum>> {
    let fname = base_name(filename);
    let groups = select(larix_groups(data)?, group_ids, fname)?;
    let digest = crate::sha256_hex(data);
    let mut out = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for (gid, g) in &groups {
        let find = |key: &str| g.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        let k = find("k").and_then(numeric_1d);
        let chi = find("chi").and_then(numeric_1d);
        let lab = label(g, gid);
        let (Some(k), Some(chi)) = (k, chi) else {
            if group_ids.is_some() {
                return Err(IoError::Value(format!("Larix group '{lab}' {MU_ONLY_GUIDANCE}")));
            }
            skipped.push(lab);
            continue;
        };
        if k.len() != chi.len() {
            return Err(IoError::Value(format!(
                "Group '{lab}': k ({}) and chi ({}) lengths differ.",
                k.len(),
                chi.len()
            )));
        }
        let e0 = match find("e0") {
            Some(LVal::Int(i)) => Some(*i as f64),
            Some(LVal::Float(f)) => Some(*f),
            _ => None,
        };
        let mut md = Map::new();
        md.insert("format".into(), json!("larix"));
        md.insert("w_in_source".into(), json!("larch_chi_unweighted"));
        md.insert(
            "stored_kweight_setting".into(),
            find("kweight").map(LVal::to_json).unwrap_or(Value::Null),
        );
        md.insert(
            "note".into(),
            json!("Stored FT kweight is a display/FT setting, not applied to chi."),
        );
        let quality = assess_axis_quality(&k);
        out.push(Spectrum {
            k,
            y: chi,
            w_in: 0.0,
            name: lab,
            source_path: Some(fname.to_string()),
            source_hash: Some(digest.clone()),
            group_id: Some(gid.clone()),
            column_name: Some("chi".into()),
            e0,
            axis_quality: Some(quality),
            metadata: Value::Object(md),
        });
    }
    if out.is_empty() {
        return Err(IoError::Value(format!(
            "No group in {fname} has chi(k); groups {} {MU_ONLY_GUIDANCE}",
            py_list_repr(&skipped)
        )));
    }
    if !skipped.is_empty() {
        for s in &mut out {
            s.metadata["skipped_mu_only_groups"] = json!(skipped);
        }
    }
    Ok(out)
}

// --------------------------------------------------------------------------- Athena .prj

#[derive(Clone)]
struct PrjRecord {
    gid: String,
    args: Vec<(String, String)>,
    arrays: Vec<(String, Vec<f64>)>,
}

impl PrjRecord {
    fn arg(&self, key: &str) -> Option<&str> {
        self.args.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    fn arr(&self, key: &str) -> Option<&Vec<f64>> {
        self.arrays.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn label(&self) -> String {
        self.arg("label").unwrap_or(&self.gid).to_string()
    }
    fn chi(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let is_chi = self.arg("is_chi").map(str::trim) == Some("1");
        let dt_chi = self.arg("datatype").map(|s| s.trim().to_lowercase()).as_deref() == Some("chi");
        if is_chi || dt_chi {
            if let (Some(x), Some(y)) = (self.arr("x"), self.arr("y")) {
                return Some((x.clone(), y.clone()));
            }
        }
        if let (Some(k), Some(c)) = (self.arr("k"), self.arr("chi")) {
            return Some((k.clone(), c.clone()));
        }
        None
    }
}

fn perl_list(body: &str) -> Vec<String> {
    static R: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = R.get_or_init(|| {
        Regex::new(r#"'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"|([^,\s()]+)"#).unwrap()
    });
    re.captures_iter(body)
        .map(|c| {
            (1..=3)
                .filter_map(|i| c.get(i).map(|m| m.as_str()))
                .find(|s| !s.is_empty())
                .unwrap_or("")
                .to_string()
        })
        .collect()
}

fn prj_records(data: &[u8]) -> IoResult<Vec<PrjRecord>> {
    let raw = read_maybe_gzip(data)?;
    let text = String::from_utf8_lossy(&raw);
    let split_re = Regex::new(r"(?m)^\s*\$old_group\s*=\s*").unwrap();
    let gid_re = Regex::new(r#"^['"]?([^'";]*)['"]?\s*;"#).unwrap();
    let arr_re = Regex::new(r"(?ms)^\s*@(\w+)\s*=\s*\((.*?)\)\s*;").unwrap();
    let mut records = Vec::new();
    for chunk in split_re.split(&text).skip(1) {
        let gid = gid_re
            .captures(chunk)
            .map(|m| m[1].to_string())
            .unwrap_or_else(|| format!("group{}", records.len()));
        let mut rec = PrjRecord { gid, args: vec![], arrays: vec![] };
        for am in arr_re.captures_iter(chunk) {
            let name = am[1].to_string();
            let vals = perl_list(&am[2]);
            if name == "args" {
                for pair in vals.chunks_exact(2) {
                    if let Some(slot) = rec.args.iter_mut().find(|(k, _)| *k == pair[0]) {
                        slot.1 = pair[1].clone();
                    } else {
                        rec.args.push((pair[0].clone(), pair[1].clone()));
                    }
                }
            } else if let Some(nums) = vals.iter().map(|v| py_float(v)).collect::<Option<Vec<f64>>>() {
                rec.arrays.retain(|(k, _)| *k != name);
                rec.arrays.push((name, nums));
            }
        }
        records.push(rec);
    }
    Ok(records)
}

pub fn list_athena_prj_groups_bytes(_filename: &str, data: &[u8]) -> IoResult<Vec<ProjectGroupInfo>> {
    Ok(prj_records(data)?
        .iter()
        .map(|rec| {
            let kc = rec.chi();
            let mut arrays: Vec<String> = rec.arrays.iter().map(|(k, _)| k.clone()).collect();
            arrays.sort();
            ProjectGroupInfo {
                group_id: rec.gid.clone(),
                label: rec.label(),
                has_k: kc.is_some(),
                has_chi: kc.is_some(),
                has_mu: kc.is_none() && rec.arr("x").is_some(),
                arrays,
            }
        })
        .collect())
}

/// Load chi(k) groups from an Athena project; mu(E)-only groups follow the larix rules.
pub fn load_athena_prj_spectra_bytes(
    filename: &str,
    data: &[u8],
    group_ids: Option<&[String]>,
) -> IoResult<Vec<Spectrum>> {
    let fname = base_name(filename);
    let mut records = prj_records(data)?;
    if let Some(want) = group_ids {
        let mut idx: HashMap<String, usize> = HashMap::new();
        for (i, r) in records.iter().enumerate() {
            idx.insert(r.gid.clone(), i);
        }
        for (i, r) in records.iter().enumerate() {
            idx.insert(r.label(), i);
        }
        let missing: Vec<&String> = want.iter().filter(|g| !idx.contains_key(*g)).collect();
        if !missing.is_empty() {
            return Err(IoError::Key(format!(
                "Groups {} not found in {fname}.",
                py_list_repr(&missing)
            )));
        }
        records = want.iter().map(|g| records[idx[g]].clone()).collect();
    }
    let digest = crate::sha256_hex(data);
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    for rec in &records {
        let lab = rec.label();
        let Some((k, chi)) = rec.chi() else {
            if group_ids.is_some() {
                return Err(IoError::Value(format!("Athena group '{lab}' {MU_ONLY_GUIDANCE}")));
            }
            skipped.push(lab);
            continue;
        };
        if k.len() != chi.len() {
            return Err(IoError::Value(format!("Group '{lab}': k and chi lengths differ.")));
        }
        let args: Map<String, Value> =
            rec.args.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        let quality = assess_axis_quality(&k);
        out.push(Spectrum {
            k,
            y: chi,
            w_in: 0.0,
            name: lab,
            source_path: Some(fname.to_string()),
            source_hash: Some(digest.clone()),
            group_id: Some(rec.gid.clone()),
            column_name: Some("chi".into()),
            e0: None,
            axis_quality: Some(quality),
            metadata: json!({"format": "athena_prj", "w_in_source": "athena_chi_unweighted",
                             "args": args}),
        });
    }
    if out.is_empty() {
        return Err(IoError::Value(format!(
            "No group in {fname} has chi(k); groups {} {MU_ONLY_GUIDANCE}",
            py_list_repr(&skipped)
        )));
    }
    Ok(out)
}
