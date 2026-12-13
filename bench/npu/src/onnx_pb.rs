//! Just enough of the ONNX protobuf format to read float tensors (initializers and Constant nodes) by name.
//! No dependencies; the model files are trusted inputs fetched by `bench/mic/fetch-models.sh` (sha256-pinned).
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

fn varint(b: &[u8], i: &mut usize) -> u64 {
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

enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

fn fields(b: &[u8]) -> Vec<(u32, Val<'_>)> {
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
