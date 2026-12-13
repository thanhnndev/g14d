//! Just enough of the ONNX protobuf format to read float tensors (initializers and Constant nodes) by name.
//! No dependencies; the model files are trusted inputs fetched by `bench/mic/fetch-models.sh` (sha256-pinned).
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

pub(crate) fn varint(b: &[u8], i: &mut usize) -> u64 {
    let (mut v, mut s) = (0u64, 0);
    loop {
        let c = b[*i];
        *i += 1;
        v |= ((c & 0x7f) as u64) << s;
        s += 7;
        if c < 0x80 {
            return v;
        }
    }
}

pub(crate) enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

pub(crate) fn fields(b: &[u8]) -> Vec<(u32, Val<'_>)> {
    let (mut i, mut out) = (0, Vec::new());
    while i < b.len() {
        let k = varint(b, &mut i);
        let (f, w) = ((k >> 3) as u32, k & 7);
        let v = match w {
            0 => Val::Int(varint(b, &mut i)),
            1 => {
                i += 8;
                Val::Bytes(&b[i - 8..i])
            }
            5 => {
                i += 4;
                Val::Bytes(&b[i - 4..i])
            }
            2 => {
                let n = varint(b, &mut i) as usize;
                i += n;
                Val::Bytes(&b[i - n..i])
            }
            _ => panic!("onnx: wire type {w}"),
        };
        out.push((f, v));
    }
    out
}

fn tensor(b: &[u8]) -> (String, Option<Tensor>) {
    let (mut dims, mut name, mut dtype) = (Vec::new(), String::new(), 0);
    let (mut raw, mut floats): (Option<&[u8]>, Vec<f32>) = (None, Vec::new());
    for (f, v) in fields(b) {
        match (f, v) {
            (1, Val::Int(d)) => dims.push(d as usize),
            (1, Val::Bytes(p)) => {
                let mut i = 0;
                while i < p.len() {
                    dims.push(varint(p, &mut i) as usize);
                }
            }
            (2, Val::Int(d)) => dtype = d,
            (4, Val::Bytes(p)) => {
                floats = p
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            }
            (8, Val::Bytes(p)) => name = String::from_utf8_lossy(p).into_owned(),
            (9, Val::Bytes(p)) => raw = Some(p),
            _ => {}
        }
    }
    if dtype != 1 {
        return (name, None); // not float32 (shape constants etc.)
    }
    let data = match raw {
        Some(p) => p
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        None => floats,
    };
    (name, Some(Tensor { dims, data }))
}

/// All float tensors of a model: initializers and the outputs of Constant nodes.
pub fn float_tensors(model: &[u8]) -> HashMap<String, Tensor> {
    let mut out = HashMap::new();
    for (f, v) in fields(model) {
        let (7, Val::Bytes(graph)) = (f, v) else {
            continue;
        };
        for (gf, gv) in fields(graph) {
            match (gf, gv) {
                (5, Val::Bytes(t)) => {
                    if let (n, Some(t)) = tensor(t) {
                        out.insert(n, t);
                    }
                }
                (1, Val::Bytes(node)) => {
                    let (mut op, mut outs, mut val) = (String::new(), Vec::new(), None);
                    for (nf, nv) in fields(node) {
                        match (nf, nv) {
                            (2, Val::Bytes(p)) => {
                                outs.push(String::from_utf8_lossy(p).into_owned())
                            }
                            (4, Val::Bytes(p)) => op = String::from_utf8_lossy(p).into_owned(),
                            (5, Val::Bytes(a)) => {
                                for (af, av) in fields(a) {
                                    if let (5, Val::Bytes(t)) = (af, av) {
                                        val = tensor(t).1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let ("Constant", Some(o), Some(t)) = (op.as_str(), outs.first(), val) {
                        out.insert(o.clone(), t);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// A graph node with its attributes summarised as text (for dumping / mapping a model by hand).
#[derive(Clone, Debug)]
pub struct Node {
    pub op: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, String)>,
}

fn attr(b: &[u8]) -> (String, String) {
    let (mut name, mut parts) = (String::new(), Vec::new());
    for (f, v) in fields(b) {
        match (f, v) {
            (1, Val::Bytes(p)) => name = String::from_utf8_lossy(p).into_owned(),
            (2, Val::Bytes(p)) => parts.push(format!("{}", f32::from_le_bytes(p.try_into().unwrap()))),
            (3, Val::Int(i)) => parts.push(format!("{}", i as i64)),
            (4, Val::Bytes(p)) => parts.push(String::from_utf8_lossy(p).into_owned()),
            (5, Val::Bytes(t)) => parts.push(format!("tensor{:?}", int_tensor(t).1)),
            (7, Val::Bytes(p)) => parts.push(format!(
                "{:?}",
                p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>()
            )),
            (8, Val::Int(i)) => parts.push(format!("{}", i as i64)),
            (8, Val::Bytes(p)) => {
                let mut i = 0;
                let mut v = Vec::new();
                while i < p.len() {
                    v.push(varint(p, &mut i) as i64);
                }
                parts.push(format!("{v:?}"));
            }
            _ => {}
        }
    }
    (name, parts.join(","))
}

/// int64 / int32 tensors (shape constants), any dtype other than float shown as its integers.
fn int_tensor(b: &[u8]) -> (String, Vec<i64>) {
    let (mut name, mut dtype, mut v) = (String::new(), 0, Vec::new());
    let mut raw: Option<&[u8]> = None;
    for (f, val) in fields(b) {
        match (f, val) {
            (2, Val::Int(d)) => dtype = d,
            (7, Val::Int(i)) => v.push(i as i64),
            (7, Val::Bytes(p)) => {
                let mut i = 0;
                while i < p.len() {
                    v.push(varint(p, &mut i) as i64);
                }
            }
            (5, Val::Int(i)) => v.push(i as i64),
            (8, Val::Bytes(p)) => name = String::from_utf8_lossy(p).into_owned(),
            (9, Val::Bytes(p)) => raw = Some(p),
            _ => {}
        }
    }
    if let Some(p) = raw {
        v = match dtype {
            7 => p.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            6 => p.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
            _ => Vec::new(),
        };
    }
    (name, v)
}

pub fn nodes(model: &[u8]) -> (Vec<Node>, HashMap<String, Vec<i64>>) {
    let (mut out, mut ints) = (Vec::new(), HashMap::new());
    for (f, v) in fields(model) {
        let (7, Val::Bytes(graph)) = (f, v) else { continue };
        for (gf, gv) in fields(graph) {
            match (gf, gv) {
                (5, Val::Bytes(t)) => {
                    let (n, v) = int_tensor(t);
                    if !v.is_empty() {
                        ints.insert(n, v);
                    }
                }
                (1, Val::Bytes(node)) => {
                    let mut n = Node { op: String::new(), name: String::new(), inputs: vec![], outputs: vec![], attrs: vec![] };
                    for (nf, nv) in fields(node) {
                        let Val::Bytes(p) = nv else { continue };
                        let s = || String::from_utf8_lossy(p).into_owned();
                        match nf {
                            1 => n.inputs.push(s()),
                            2 => n.outputs.push(s()),
                            3 => n.name = s(),
                            4 => n.op = s(),
                            5 => n.attrs.push(attr(p)),
                            _ => {}
                        }
                    }
                    out.push(n);
                }
                _ => {}
            }
        }
    }
    (out, ints)
}
