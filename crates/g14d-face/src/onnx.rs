//! Minimal ONNX reader: enough protobuf to get nodes and float initializers. No dependencies.

use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct Attr {
    pub i: Option<i64>,
    pub f: Option<f32>,
    pub ints: Vec<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct Node {
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}

#[derive(Debug, Clone, Default)]
pub struct Tensor {
    pub dims: Vec<i64>,
    pub data: Vec<f32>,
}

#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub inits: HashMap<String, Tensor>,
}

impl Node {
    pub fn int(&self, k: &str, default: i64) -> i64 {
        self.attrs.get(k).and_then(|a| a.i).unwrap_or(default)
    }
    pub fn ints(&self, k: &str) -> Vec<i64> {
        self.attrs
            .get(k)
            .map(|a| a.ints.clone())
            .unwrap_or_default()
    }
    pub fn float(&self, k: &str, default: f32) -> f32 {
        self.attrs.get(k).and_then(|a| a.f).unwrap_or(default)
    }
}

enum Val<'a> {
    Var(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
    let (mut r, mut s) = (0u64, 0);
    loop {
        let c = *b.get(*i).ok_or("truncated varint")?;
        *i += 1;
        r |= ((c & 0x7f) as u64) << s;
        if c < 0x80 {
            return Ok(r);
        }
        s += 7;
        if s > 63 {
            return Err("varint too long".into());
        }
    }
}

fn fields(b: &[u8]) -> Result<Vec<(u64, Val<'_>)>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let k = varint(b, &mut i)?;
        let (f, t) = (k >> 3, k & 7);
        let v = match t {
            0 => Val::Var(varint(b, &mut i)?),
            1 => {
                i += 8;
                continue;
            }
            2 => {
                let l = varint(b, &mut i)? as usize;
                let s = b.get(i..i + l).ok_or("truncated bytes")?;
                i += l;
                Val::Bytes(s)
            }
            5 => {
                let s = b.get(i..i + 4).ok_or("truncated fixed32")?;
                i += 4;
                Val::Fixed32([s[0], s[1], s[2], s[3]])
            }
            _ => return Err(format!("wire type {t}")),
        };
        out.push((f, v));
    }
    Ok(out)
}

fn packed_ints(b: &[u8]) -> Result<Vec<i64>, String> {
    let mut i = 0;
    let mut v = Vec::new();
    while i < b.len() {
        v.push(varint(b, &mut i)? as i64);
    }
    Ok(v)
}

fn string(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn attr(b: &[u8]) -> Result<(String, Attr), String> {
    let (mut name, mut a) = (String::new(), Attr::default());
    for (f, v) in fields(b)? {
        match (f, v) {
            (1, Val::Bytes(s)) => name = string(s),
            (2, Val::Fixed32(x)) => a.f = Some(f32::from_le_bytes(x)),
            (3, Val::Var(x)) => a.i = Some(x as i64),
            (8, Val::Var(x)) => a.ints.push(x as i64),
            (8, Val::Bytes(s)) => a.ints.extend(packed_ints(s)?),
            _ => {}
        }
    }
    Ok((name, a))
}

fn node(b: &[u8]) -> Result<Node, String> {
    let mut n = Node::default();
    for (f, v) in fields(b)? {
        match (f, v) {
            (1, Val::Bytes(s)) => n.inputs.push(string(s)),
            (2, Val::Bytes(s)) => n.outputs.push(string(s)),
            (4, Val::Bytes(s)) => n.op = string(s),
            (5, Val::Bytes(s)) => {
                let (k, a) = attr(s)?;
                n.attrs.insert(k, a);
            }
            _ => {}
        }
    }
    Ok(n)
}

fn tensor(b: &[u8]) -> Result<(String, Tensor), String> {
    let (mut name, mut t, mut dt, mut raw, mut fl) =
        (String::new(), Tensor::default(), 0u64, None, Vec::new());
    for (f, v) in fields(b)? {
        match (f, v) {
            (1, Val::Var(x)) => t.dims.push(x as i64),
            (1, Val::Bytes(s)) => t.dims.extend(packed_ints(s)?),
            (2, Val::Var(x)) => dt = x,
            (8, Val::Bytes(s)) => name = string(s),
            (9, Val::Bytes(s)) => raw = Some(s),
            (4, Val::Bytes(s)) => fl.extend(
                s.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            ),
            (4, Val::Fixed32(x)) => fl.push(f32::from_le_bytes(x)),
            _ => {}
        }
    }
    if dt == 1 {
        t.data = match raw {
            Some(r) => r
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            None => fl,
        };
    }
    Ok((name, t))
}

pub fn load(bytes: &[u8]) -> Result<Graph, String> {
    let mut g = Graph::default();
    let graph = fields(bytes)?
        .into_iter()
        .find_map(|(f, v)| match (f, v) {
            (7, Val::Bytes(s)) => Some(s),
            _ => None,
        })
        .ok_or("no graph")?;
    for (f, v) in fields(graph)? {
        match (f, v) {
            (1, Val::Bytes(s)) => g.nodes.push(node(s)?),
            (5, Val::Bytes(s)) => {
                let (k, t) = tensor(s)?;
                g.inits.insert(k, t);
            }
            _ => {}
        }
    }
    Ok(g)
}
