//! Just enough of the ONNX protobuf format to take a model's weights out by name: initializers, `Constant` nodes,
//! which node consumes what, and the model's metadata. No dependencies, no graph execution. Malformed input gives an
//! error, never a panic.
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum V {
    F(Vec<usize>, Vec<f32>),
    I(Vec<usize>, Vec<i64>),
}

impl V {
    pub fn dims(&self) -> &[usize] {
        match self {
            V::F(d, _) | V::I(d, _) => d,
        }
    }
    /// The float data; empty for an integer tensor.
    pub fn f(&self) -> &[f32] {
        match self {
            V::F(_, v) => v,
            V::I(..) => &[],
        }
    }
}

pub type Result<T> = std::result::Result<T, String>;

fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
    let (mut v, mut s) = (0u64, 0);
    loop {
        let c = *b.get(*i).ok_or("onnx: truncated varint")?;
        *i += 1;
        if s >= 64 {
            return Err("onnx: varint too long".into());
        }
        v |= ((c & 0x7f) as u64) << s;
        s += 7;
        if c < 0x80 {
            return Ok(v);
        }
    }
}

enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

fn fields(b: &[u8]) -> Result<Vec<(u32, Val<'_>)>> {
    let (mut i, mut out) = (0, Vec::new());
    let take = |i: &mut usize, n: usize| -> Result<&[u8]> {
        let r = b.get(*i..*i + n).ok_or("onnx: truncated field")?;
        *i += n;
        Ok(r)
    };
    while i < b.len() {
        let k = varint(b, &mut i)?;
        let (f, w) = ((k >> 3) as u32, k & 7);
        let v = match w {
            0 => Val::Int(varint(b, &mut i)?),
            1 => Val::Bytes(take(&mut i, 8)?),
            5 => Val::Bytes(take(&mut i, 4)?),
            2 => {
                let n = varint(b, &mut i)? as usize;
                Val::Bytes(take(&mut i, n)?)
            }
            _ => return Err(format!("onnx: wire type {w}")),
        };
        out.push((f, v));
    }
    Ok(out)
}

fn packed(p: &[u8]) -> Result<Vec<u64>> {
    let (mut i, mut v) = (0, vec![]);
    while i < p.len() {
        v.push(varint(p, &mut i)?);
    }
    Ok(v)
}

fn text(p: &[u8]) -> String {
    String::from_utf8_lossy(p).into_owned()
}

fn tensor(b: &[u8]) -> Result<(String, V)> {
    let (mut dims, mut name, mut dtype) = (Vec::new(), String::new(), 0u64);
    let (mut raw, mut fl, mut il): (Option<&[u8]>, Vec<f32>, Vec<i64>) = (None, vec![], vec![]);
    for (f, v) in fields(b)? {
        match (f, v) {
            (1, Val::Int(d)) => dims.push(d as usize),
            (1, Val::Bytes(p)) => dims.extend(packed(p)?.into_iter().map(|d| d as usize)),
            (2, Val::Int(d)) => dtype = d,
            (4, Val::Bytes(p)) => {
                fl = p
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            (5, Val::Int(i)) | (7, Val::Int(i)) => il.push(i as i64),
            (5, Val::Bytes(p)) | (7, Val::Bytes(p)) => {
                il.extend(packed(p)?.into_iter().map(|i| i as i64))
            }
            (8, Val::Bytes(p)) => name = text(p),
            (9, Val::Bytes(p)) => raw = Some(p),
            _ => {}
        }
    }
    let le4 = |c: &[u8]| [c[0], c[1], c[2], c[3]];
    let v = match dtype {
        1 => V::F(
            dims,
            raw.map_or(fl, |p| {
                p.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(le4(c)))
                    .collect()
            }),
        ),
        7 => V::I(
            dims,
            raw.map_or(il.clone(), |p| {
                p.chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
                    .collect()
            }),
        ),
        6 => V::I(
            dims,
            raw.map_or(il, |p| {
                p.chunks_exact(4)
                    .map(|c| i32::from_le_bytes(le4(c)) as i64)
                    .collect()
            }),
        ),
        9 => V::I(
            dims,
            raw.map_or(il, |p| p.iter().map(|c| *c as i64).collect()),
        ),
        d => V::I(vec![0], vec![d as i64]), // a type nothing here reads
    };
    Ok((name, v))
}

#[derive(Clone, Debug)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    value: Option<V>, // a Constant node's `value`
}

#[derive(Clone)]
pub struct Graph {
    nodes: Vec<Node>,
    init: HashMap<String, V>,
    meta: HashMap<String, String>,
}

impl Graph {
    pub fn load(model: &[u8]) -> Result<Graph> {
        let mut g = Graph {
            nodes: vec![],
            init: HashMap::new(),
            meta: HashMap::new(),
        };
        for (f, v) in fields(model)? {
            let Val::Bytes(p) = v else { continue };
            match f {
                7 => {
                    for (gf, gv) in fields(p)? {
                        let Val::Bytes(p) = gv else { continue };
                        match gf {
                            1 => {
                                let mut n = Node {
                                    op: String::new(),
                                    inputs: vec![],
                                    outputs: vec![],
                                    value: None,
                                };
                                for (nf, nv) in fields(p)? {
                                    let Val::Bytes(q) = nv else { continue };
                                    match nf {
                                        1 => n.inputs.push(text(q)),
                                        2 => n.outputs.push(text(q)),
                                        4 => n.op = text(q),
                                        5 => {
                                            // attribute: name 1, tensor 5
                                            let (mut an, mut at) = (String::new(), None);
                                            for (af, av) in fields(q)? {
                                                match (af, av) {
                                                    (1, Val::Bytes(x)) => an = text(x),
                                                    (5, Val::Bytes(t)) => at = Some(tensor(t)?.1),
                                                    _ => {}
                                                }
                                            }
                                            if an == "value" {
                                                n.value = at;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                g.nodes.push(n);
                            }
                            5 => {
                                let (n, t) = tensor(p)?;
                                g.init.insert(n, t);
                            }
                            _ => {}
                        }
                    }
                }
                14 => {
                    // metadata_props: key 1, value 2
                    let (mut k, mut v) = (String::new(), String::new());
                    for (mf, mv) in fields(p)? {
                        match (mf, mv) {
                            (1, Val::Bytes(x)) => k = text(x),
                            (2, Val::Bytes(x)) => v = text(x),
                            _ => {}
                        }
                    }
                    g.meta.insert(k, v);
                }
                _ => {}
            }
        }
        Ok(g)
    }

    pub fn initializer(&self, name: &str) -> Option<&V> {
        self.init.get(name)
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(|s| s.as_str())
    }

    /// The constant (initializer or Constant node) feeding input `idx` of the node that produces `output`
    /// (`/model/` prefix and `_output_0` suffix may be left out).
    pub fn param(&self, output: &str, idx: usize) -> Result<&V> {
        let full = if output.starts_with('/') {
            output.to_string()
        } else {
            format!("/model/{output}_output_0")
        };
        let n = self
            .nodes
            .iter()
            .find(|n| n.outputs.first() == Some(&full))
            .ok_or_else(|| format!("onnx: no node {full}"))?;
        let name = n
            .inputs
            .get(idx)
            .ok_or_else(|| format!("onnx: {full} has no input {idx}"))?;
        self.init
            .get(name)
            .or_else(|| {
                self.nodes
                    .iter()
                    .find(|m| m.op == "Constant" && m.outputs.first() == Some(name))
                    .and_then(|m| m.value.as_ref())
            })
            .ok_or_else(|| format!("onnx: {full}: input {idx} ({name}) is not a constant"))
    }

    /// A copy with every float initializer of rank >= 2 (the weight matrices / kernels) rounded to bf16.
    pub fn weights_bf16(&self) -> Graph {
        let mut g = self.clone();
        for v in g.init.values_mut() {
            if let V::F(d, x) = v
                && d.len() >= 2
            {
                x.iter_mut().for_each(|a| *a = bf16_round(*a));
            }
        }
        g
    }
}

/// Round to bfloat16 (nearest even) and back.
pub fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}
