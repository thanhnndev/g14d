//! A small ONNX interpreter (f32 + i64, the ops DPDFNet's streaming graph uses), in plain Rust.
//! It is the reference the NPU port is checked against: it runs the exported graph as it is, node by node, and can hand
//! out any intermediate tensor by name. Not fast; not a runtime for shipping.
use crate::onnx_pb::{Val, fields, varint};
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
    pub fn f(&self) -> &[f32] {
        match self {
            V::F(_, v) => v,
            V::I(..) => panic!("expected float tensor"),
        }
    }
    fn ints(&self) -> Vec<i64> {
        match self {
            V::I(_, v) => v.clone(),
            V::F(_, v) => v.iter().map(|x| *x as i64).collect(),
        }
    }
}

#[derive(Clone, Debug)]
enum A {
    F(f32),
    I(i64),
    S(String),
    Is(Vec<i64>),
    T(V),
}

#[derive(Clone, Debug)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, A>,
}

fn tensor(b: &[u8]) -> (String, V) {
    let (mut dims, mut name, mut dtype) = (Vec::new(), String::new(), 0u64);
    let (mut raw, mut fl, mut il): (Option<&[u8]>, Vec<f32>, Vec<i64>) = (None, vec![], vec![]);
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
            (4, Val::Bytes(p)) => fl = p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            (5, Val::Int(i)) | (7, Val::Int(i)) => il.push(i as i64),
            (5, Val::Bytes(p)) | (7, Val::Bytes(p)) => {
                let mut i = 0;
                while i < p.len() {
                    il.push(varint(p, &mut i) as i64);
                }
            }
            (8, Val::Bytes(p)) => name = String::from_utf8_lossy(p).into_owned(),
            (9, Val::Bytes(p)) => raw = Some(p),
            _ => {}
        }
    }
    let v = match dtype {
        1 => V::F(dims, raw.map_or(fl, |p| p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())),
        7 => V::I(dims, raw.map_or(il.clone(), |p| p.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())),
        6 => V::I(dims, raw.map_or(il, |p| p.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect())),
        9 => V::I(dims, raw.map_or(il, |p| p.iter().map(|c| *c as i64).collect())),
        d => panic!("onnx_run: tensor {name} dtype {d}"),
    };
    (name, v)
}

fn attr(b: &[u8]) -> (String, A) {
    let (mut name, mut a, mut ints) = (String::new(), None, Vec::new());
    for (f, v) in fields(b) {
        match (f, v) {
            (1, Val::Bytes(p)) => name = String::from_utf8_lossy(p).into_owned(),
            (2, Val::Bytes(p)) => a = Some(A::F(f32::from_le_bytes(p.try_into().unwrap()))),
            (3, Val::Int(i)) => a = Some(A::I(i as i64)),
            (4, Val::Bytes(p)) => a = Some(A::S(String::from_utf8_lossy(p).into_owned())),
            (5, Val::Bytes(t)) => a = Some(A::T(tensor(t).1)),
            (8, Val::Int(i)) => ints.push(i as i64),
            (8, Val::Bytes(p)) => {
                let mut i = 0;
                while i < p.len() {
                    ints.push(varint(p, &mut i) as i64);
                }
            }
            _ => {}
        }
    }
    (name, a.unwrap_or(A::Is(ints)))
}

#[derive(Clone)]
pub struct Graph {
    nodes: Vec<Node>,
    init: HashMap<String, V>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

fn value_info_name(b: &[u8]) -> String {
    for (f, v) in fields(b) {
        if let (1, Val::Bytes(p)) = (f, v) {
            return String::from_utf8_lossy(p).into_owned();
        }
    }
    String::new()
}

impl Graph {
    pub fn load(model: &[u8]) -> Graph {
        let mut g = Graph { nodes: vec![], init: HashMap::new(), inputs: vec![], outputs: vec![] };
        for (f, v) in fields(model) {
            let (7, Val::Bytes(graph)) = (f, v) else { continue };
            for (gf, gv) in fields(graph) {
                let Val::Bytes(p) = gv else { continue };
                match gf {
                    1 => {
                        let mut n = Node { op: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new() };
                        for (nf, nv) in fields(p) {
                            let Val::Bytes(q) = nv else { continue };
                            let s = || String::from_utf8_lossy(q).into_owned();
                            match nf {
                                1 => n.inputs.push(s()),
                                2 => n.outputs.push(s()),
                                4 => n.op = s(),
                                5 => {
                                    let (k, a) = attr(q);
                                    n.attrs.insert(k, a);
                                }
                                _ => {}
                            }
                        }
                        g.nodes.push(n);
                    }
                    5 => {
                        let (n, t) = tensor(p);
                        g.init.insert(n, t);
                    }
                    11 => g.inputs.push(value_info_name(p)),
                    12 => g.outputs.push(value_info_name(p)),
                    _ => {}
                }
            }
        }
        g.inputs.retain(|n| !g.init.contains_key(n));
        g
    }

    pub fn initializer(&self, name: &str) -> Option<&V> {
        self.init.get(name)
    }

    /// Run with the given graph inputs; returns every tensor produced (graph outputs and intermediates).
    pub fn run(&self, feeds: &[(&str, V)]) -> HashMap<String, V> {
        let mut env: HashMap<String, V> = HashMap::new();
        for (k, v) in feeds {
            env.insert(k.to_string(), v.clone());
        }
        for n in &self.nodes {
            let get = |i: usize| -> Option<&V> {
                let name = n.inputs.get(i)?;
                if name.is_empty() {
                    return None;
                }
                Some(env.get(name).or_else(|| self.init.get(name)).unwrap_or_else(|| panic!("{}: missing input {name}", n.op)))
            };
            let outs = eval(n, &get);
            for (name, v) in n.outputs.iter().zip(outs) {
                env.insert(name.clone(), v);
            }
        }
        env
    }
}

fn ai(n: &Node, k: &str, d: i64) -> i64 {
    match n.attrs.get(k) {
        Some(A::I(i)) => *i,
        _ => d,
    }
}
fn ais(n: &Node, k: &str) -> Option<Vec<i64>> {
    match n.attrs.get(k) {
        Some(A::Is(v)) => Some(v.clone()),
        _ => None,
    }
}
fn af(n: &Node, k: &str, d: f32) -> f32 {
    match n.attrs.get(k) {
        Some(A::F(f)) => *f,
        _ => d,
    }
}

fn strides(d: &[usize]) -> Vec<usize> {
    let mut s = vec![1; d.len()];
    for i in (0..d.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * d[i + 1];
    }
    s
}
fn norm_axis(a: i64, r: usize) -> usize {
    if a < 0 { (a + r as i64) as usize } else { a as usize }
}

fn broadcast(a: &V, b: &V, f: impl Fn(f32, f32) -> f32) -> V {
    let (da, db) = (a.dims(), b.dims());
    let r = da.len().max(db.len());
    let pa: Vec<usize> = std::iter::repeat_n(1, r - da.len()).chain(da.iter().copied()).collect();
    let pb: Vec<usize> = std::iter::repeat_n(1, r - db.len()).chain(db.iter().copied()).collect();
    let d: Vec<usize> = (0..r).map(|i| pa[i].max(pb[i])).collect();
    let (sa, sb, so) = (strides(&pa), strides(&pb), strides(&d));
    let n: usize = d.iter().product();
    let (va, vb) = (a.f(), b.f());
    let mut o = vec![0.0; n];
    for (idx, ov) in o.iter_mut().enumerate() {
        let (mut ia, mut ib, mut rem) = (0, 0, idx);
        for k in 0..r {
            let c = rem / so[k];
            rem %= so[k];
            if pa[k] > 1 {
                ia += c * sa[k];
            }
            if pb[k] > 1 {
                ib += c * sb[k];
            }
        }
        *ov = f(va[ia], vb[ib]);
    }
    V::F(d, o)
}

fn transpose(x: &V, perm: &[usize]) -> V {
    let d = x.dims();
    let nd: Vec<usize> = perm.iter().map(|&p| d[p]).collect();
    let (si, so) = (strides(d), strides(&nd));
    let n: usize = d.iter().product();
    let mut map = vec![0usize; n];
    for (oi, m) in map.iter_mut().enumerate() {
        let mut rem = oi;
        let mut ii = 0;
        for k in 0..nd.len() {
            let c = rem / so[k];
            rem %= so[k];
            ii += c * si[perm[k]];
        }
        *m = ii;
    }
    match x {
        V::F(_, v) => V::F(nd, map.iter().map(|&i| v[i]).collect()),
        V::I(_, v) => V::I(nd, map.iter().map(|&i| v[i]).collect()),
    }
}

/// Generic gather along one axis by a list of source indices (used by Slice, Gather, Split, Concat).
fn take(x: &V, axis: usize, idx: &[usize]) -> V {
    let d = x.dims();
    let outer: usize = d[..axis].iter().product();
    let inner: usize = d[axis + 1..].iter().product();
    let mut nd = d.to_vec();
    nd[axis] = idx.len();
    macro_rules! go {
        ($v:expr) => {{
            let mut o = Vec::with_capacity(outer * idx.len() * inner);
            for a in 0..outer {
                for &i in idx {
                    let s = (a * d[axis] + i) * inner;
                    o.extend_from_slice(&$v[s..s + inner]);
                }
            }
            o
        }};
    }
    match x {
        V::F(_, v) => V::F(nd, go!(v)),
        V::I(_, v) => V::I(nd, go!(v)),
    }
}

fn concat(xs: &[&V], axis: usize) -> V {
    let d0 = xs[0].dims();
    let outer: usize = d0[..axis].iter().product();
    let mut nd = d0.to_vec();
    nd[axis] = xs.iter().map(|x| x.dims()[axis]).sum();
    let isf = matches!(xs[0], V::F(..));
    let (mut of, mut oi) = (Vec::new(), Vec::new());
    for a in 0..outer {
        for x in xs {
            let d = x.dims();
            let len: usize = d[axis..].iter().product();
            match x {
                V::F(_, v) => of.extend_from_slice(&v[a * len..(a + 1) * len]),
                V::I(_, v) => oi.extend_from_slice(&v[a * len..(a + 1) * len]),
            }
        }
    }
    if isf { V::F(nd, of) } else { V::I(nd, oi) }
}

fn reshape(x: &V, shape: &[i64]) -> V {
    let d = x.dims();
    let n: usize = d.iter().product();
    let mut nd: Vec<usize> = shape.iter().enumerate().map(|(i, &s)| if s == 0 { d[i] } else if s < 0 { 0 } else { s as usize }).collect();
    if let Some(p) = shape.iter().position(|&s| s < 0) {
        let k: usize = nd.iter().enumerate().filter(|(i, _)| *i != p).map(|(_, v)| *v).product();
        nd[p] = n / k;
    }
    match x {
        V::F(_, v) => V::F(nd, v.clone()),
        V::I(_, v) => V::I(nd, v.clone()),
    }
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn eval<'a>(n: &Node, get: &dyn Fn(usize) -> Option<&'a V>) -> Vec<V> {
    let x = || get(0).unwrap();
    let unary = |f: &dyn Fn(f32) -> f32| V::F(x().dims().to_vec(), x().f().iter().map(|v| f(*v)).collect());
    match n.op.as_str() {
        "Constant" => match n.attrs.get("value") {
            Some(A::T(t)) => vec![t.clone()],
            a => panic!("Constant {a:?}"),
        },
        "Add" => vec![broadcast(x(), get(1).unwrap(), |a, b| a + b)],
        "Sub" => vec![broadcast(x(), get(1).unwrap(), |a, b| a - b)],
        "Mul" => vec![broadcast(x(), get(1).unwrap(), |a, b| a * b)],
        "Div" => vec![broadcast(x(), get(1).unwrap(), |a, b| a / b)],
        "Pow" => vec![broadcast(x(), get(1).unwrap(), |a, b| if b == 2.0 { a * a } else { a.powf(b) })],
        "Relu" => vec![unary(&|v| v.max(0.0))],
        "Sigmoid" => vec![unary(&sig)],
        "Tanh" => vec![unary(&|v| v.tanh())],
        "Sqrt" => vec![unary(&|v| v.sqrt())],
        "Log" => vec![unary(&|v| v.ln())],
        "Reshape" => vec![reshape(x(), &get(1).unwrap().ints())],
        "Flatten" => {
            let d = x().dims();
            let a = norm_axis(ai(n, "axis", 1), d.len());
            let o: usize = d[..a].iter().product();
            vec![reshape(x(), &[o as i64, -1])]
        }
        "Unsqueeze" | "Squeeze" => {
            let d = x().dims().to_vec();
            let axes = get(1).map(|a| a.ints()).or_else(|| ais(n, "axes")).unwrap_or_default();
            let nd: Vec<usize> = if n.op == "Unsqueeze" {
                let r = d.len() + axes.len();
                let ax: Vec<usize> = axes.iter().map(|&a| norm_axis(a, r)).collect();
                let mut it = d.iter();
                (0..r).map(|i| if ax.contains(&i) { 1 } else { *it.next().unwrap() }).collect()
            } else {
                let ax: Vec<usize> = axes.iter().map(|&a| norm_axis(a, d.len())).collect();
                d.iter().enumerate().filter(|(i, v)| if ax.is_empty() { **v != 1 } else { !ax.contains(i) }).map(|(_, v)| *v).collect()
            };
            let s: Vec<i64> = nd.iter().map(|v| *v as i64).collect();
            vec![reshape(x(), &s)]
        }
        "Transpose" => {
            let perm: Vec<usize> = ais(n, "perm").unwrap().iter().map(|v| *v as usize).collect();
            vec![transpose(x(), &perm)]
        }
        "Slice" => {
            let d = x().dims().to_vec();
            let (st, en) = (get(1).unwrap().ints(), get(2).unwrap().ints());
            let axes = get(3).map(|a| a.ints()).unwrap_or_else(|| (0..st.len() as i64).collect());
            let steps = get(4).map(|a| a.ints()).unwrap_or_else(|| vec![1; st.len()]);
            let mut v = x().clone();
            for k in 0..st.len() {
                let a = norm_axis(axes[k], d.len());
                let dim = d[a] as i64;
                let cl = |p: i64, lo: i64, hi: i64| (if p < 0 { p + dim } else { p }).clamp(lo, hi);
                let step = steps[k];
                let idx: Vec<usize> = if step > 0 {
                    let (s, e) = (cl(st[k], 0, dim), cl(en[k], 0, dim));
                    (s..e).step_by(step as usize).map(|i| i as usize).collect()
                } else {
                    let (s, e) = (cl(st[k], -1, dim - 1), cl(en[k], -1, dim - 1));
                    let mut o = vec![];
                    let mut i = s;
                    while i > e {
                        o.push(i as usize);
                        i += step;
                    }
                    o
                };
                v = take(&v, a, &idx);
            }
            vec![v]
        }
        "Gather" => {
            let d = x().dims().to_vec();
            let a = norm_axis(ai(n, "axis", 0), d.len());
            let iv = get(1).unwrap();
            let idx: Vec<usize> = iv.ints().iter().map(|&i| norm_axis(i, d[a])).collect();
            let t = take(x(), a, &idx);
            // output shape: d[..a] ++ indices.shape ++ d[a+1..]
            let mut nd: Vec<i64> = d[..a].iter().map(|v| *v as i64).collect();
            nd.extend(iv.dims().iter().map(|v| *v as i64));
            nd.extend(d[a + 1..].iter().map(|v| *v as i64));
            vec![reshape(&t, &nd)]
        }
        "Concat" => {
            let xs: Vec<&V> = (0..n.inputs.len()).filter_map(get).collect();
            let a = norm_axis(ai(n, "axis", 0), xs[0].dims().len());
            vec![concat(&xs, a)]
        }
        "Split" => {
            let d = x().dims().to_vec();
            let a = norm_axis(ai(n, "axis", 0), d.len());
            let sizes = get(1).map(|s| s.ints()).or_else(|| ais(n, "split")).unwrap_or_else(|| {
                let k = n.outputs.len();
                vec![(d[a] / k) as i64; k]
            });
            let mut off = 0;
            sizes
                .iter()
                .map(|&s| {
                    let idx: Vec<usize> = (off..off + s as usize).collect();
                    off += s as usize;
                    take(x(), a, &idx)
                })
                .collect()
        }
        "ReduceSum" => {
            let d = x().dims().to_vec();
            let axes: Vec<usize> = get(1).map(|a| a.ints()).or_else(|| ais(n, "axes")).unwrap().iter().map(|&a| norm_axis(a, d.len())).collect();
            assert_eq!(axes.len(), 1);
            let a = axes[0];
            let outer: usize = d[..a].iter().product();
            let inner: usize = d[a + 1..].iter().product();
            let v = x().f();
            let mut o = vec![0.0; outer * inner];
            for p in 0..outer {
                for k in 0..d[a] {
                    for q in 0..inner {
                        o[p * inner + q] += v[(p * d[a] + k) * inner + q];
                    }
                }
            }
            let mut nd = d.clone();
            if ai(n, "keepdims", 1) == 1 {
                nd[a] = 1;
            } else {
                nd.remove(a);
            }
            vec![V::F(nd, o)]
        }
        "Pad" => {
            let d = x().dims().to_vec();
            let p = get(1).unwrap().ints();
            let r = d.len();
            assert!(matches!(n.attrs.get("mode"), Some(A::S(m)) if m == "reflect"));
            let mut v = x().clone();
            for a in 0..r {
                let (b, e) = (p[a] as usize, p[a + r] as usize);
                if b == 0 && e == 0 {
                    continue;
                }
                let len = d[a];
                let idx: Vec<usize> = (0..b).map(|i| b - i).chain(0..len).chain((0..e).map(|i| len - 2 - i)).collect();
                v = take(&v, a, &idx);
            }
            vec![v]
        }
        "LayerNormalization" => {
            let d = x().dims().to_vec();
            let h = *d.last().unwrap();
            let (w, b) = (get(1).unwrap().f(), get(2).map(|b| b.f().to_vec()).unwrap_or_else(|| vec![0.0; h]));
            let eps = af(n, "epsilon", 1e-5);
            let mut o = x().f().to_vec();
            for row in o.chunks_mut(h) {
                let m = row.iter().sum::<f32>() / h as f32;
                let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / h as f32;
                let s = 1.0 / (var + eps).sqrt();
                for (i, v) in row.iter_mut().enumerate() {
                    *v = (*v - m) * s * w[i] + b[i];
                }
            }
            vec![V::F(d, o)]
        }
        "Gemm" => {
            let (a, b) = (x(), get(1).unwrap());
            let (ta, tb) = (ai(n, "transA", 0) == 1, ai(n, "transB", 0) == 1);
            let (alpha, beta) = (af(n, "alpha", 1.0), af(n, "beta", 1.0));
            let (da, db) = (a.dims(), b.dims());
            let (m, k) = if ta { (da[1], da[0]) } else { (da[0], da[1]) };
            let nn = if tb { db[0] } else { db[1] };
            let (va, vb) = (a.f(), b.f());
            let mut o = vec![0.0; m * nn];
            for i in 0..m {
                for j in 0..nn {
                    let mut s = 0.0;
                    for p in 0..k {
                        let av = if ta { va[p * m + i] } else { va[i * k + p] };
                        let bv = if tb { vb[j * k + p] } else { vb[p * nn + j] };
                        s += av * bv;
                    }
                    o[i * nn + j] = alpha * s;
                }
            }
            let mut out = V::F(vec![m, nn], o);
            if let Some(c) = get(2) {
                let cc = V::F(c.dims().to_vec(), c.f().iter().map(|v| v * beta).collect());
                out = broadcast(&out, &cc, |a, b| a + b);
            }
            vec![out]
        }
        "MatMul" => {
            let (a, b) = (x(), get(1).unwrap());
            let (da, db) = (a.dims().to_vec(), b.dims().to_vec());
            assert!(da.len() >= 2 && db.len() >= 2);
            let (m, k, nn) = (da[da.len() - 2], da[da.len() - 1], db[db.len() - 1]);
            assert_eq!(k, db[db.len() - 2]);
            let ba = &da[..da.len() - 2];
            let bb = &db[..db.len() - 2];
            let r = ba.len().max(bb.len());
            let pa: Vec<usize> = std::iter::repeat_n(1, r - ba.len()).chain(ba.iter().copied()).collect();
            let pb: Vec<usize> = std::iter::repeat_n(1, r - bb.len()).chain(bb.iter().copied()).collect();
            let bd: Vec<usize> = (0..r).map(|i| pa[i].max(pb[i])).collect();
            let (sa, sb, so) = (strides(&pa), strides(&pb), strides(&bd));
            let nb: usize = bd.iter().product();
            let (va, vb) = (a.f(), b.f());
            let mut o = vec![0.0; nb * m * nn];
            for bi in 0..nb {
                let (mut ia, mut ib, mut rem) = (0, 0, bi);
                for q in 0..r {
                    let c = rem / so[q];
                    rem %= so[q];
                    if pa[q] > 1 {
                        ia += c * sa[q];
                    }
                    if pb[q] > 1 {
                        ib += c * sb[q];
                    }
                }
                let (oa, ob) = (ia * m * k, ib * k * nn);
                for i in 0..m {
                    for p in 0..k {
                        let av = va[oa + i * k + p];
                        let row = &vb[ob + p * nn..ob + (p + 1) * nn];
                        let orow = &mut o[(bi * m + i) * nn..(bi * m + i + 1) * nn];
                        for j in 0..nn {
                            orow[j] += av * row[j];
                        }
                    }
                }
            }
            let mut nd = bd;
            nd.extend([m, nn]);
            vec![V::F(nd, o)]
        }
        "Conv" => {
            let (xv, w) = (x(), get(1).unwrap());
            let (dx, dw) = (xv.dims(), w.dims());
            assert_eq!(dx.len(), 4);
            let (nb, c, h, wd) = (dx[0], dx[1], dx[2], dx[3]);
            let (co, cig, kh, kw) = (dw[0], dw[1], dw[2], dw[3]);
            let g = ai(n, "group", 1) as usize;
            let st = ais(n, "strides").unwrap_or(vec![1, 1]);
            let pd = ais(n, "pads").unwrap_or(vec![0, 0, 0, 0]);
            let dl = ais(n, "dilations").unwrap_or(vec![1, 1]);
            assert_eq!(dl, vec![1, 1]);
            let (sh, sw) = (st[0] as usize, st[1] as usize);
            let (pt, pl, pb, pr) = (pd[0] as usize, pd[1] as usize, pd[2] as usize, pd[3] as usize);
            let oh = (h + pt + pb - kh) / sh + 1;
            let ow = (wd + pl + pr - kw) / sw + 1;
            let cog = co / g;
            assert_eq!(cig * g, c);
            let (vx, vw) = (xv.f(), w.f());
            let bias = get(2).map(|b| b.f().to_vec());
            let mut o = vec![0.0; nb * co * oh * ow];
            for b in 0..nb {
                for oc in 0..co {
                    let gi = oc / cog;
                    for y in 0..oh {
                        for xo in 0..ow {
                            let mut s = bias.as_ref().map_or(0.0, |bb| bb[oc]);
                            for ic in 0..cig {
                                let cin = gi * cig + ic;
                                for ky in 0..kh {
                                    let iy = (y * sh + ky) as isize - pt as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for kx in 0..kw {
                                        let ix = (xo * sw + kx) as isize - pl as isize;
                                        if ix < 0 || ix >= wd as isize {
                                            continue;
                                        }
                                        s += vx[((b * c + cin) * h + iy as usize) * wd + ix as usize]
                                            * vw[((oc * cig + ic) * kh + ky) * kw + kx];
                                    }
                                }
                            }
                            o[((b * co + oc) * oh + y) * ow + xo] = s;
                        }
                    }
                }
            }
            vec![V::F(vec![nb, co, oh, ow], o)]
        }
        "GRU" => {
            let (xv, w, r) = (x(), get(1).unwrap(), get(2).unwrap());
            let (dx, dw) = (xv.dims(), w.dims());
            let (seq, batch, inp) = (dx[0], dx[1], dx[2]);
            let dirs = dw[0];
            let hs = ai(n, "hidden_size", 0) as usize;
            let lbr = ai(n, "linear_before_reset", 0) == 1;
            assert!(get(4).is_none(), "sequence_lens unsupported");
            let b = get(3).map(|b| b.f().to_vec()).unwrap_or_else(|| vec![0.0; dirs * 6 * hs]);
            let h0 = get(5).map(|h| h.f().to_vec()).unwrap_or_else(|| vec![0.0; dirs * batch * hs]);
            let (vx, vw, vr) = (xv.f(), w.f(), r.f());
            let mut y = vec![0.0; seq * dirs * batch * hs];
            let mut yh = vec![0.0; dirs * batch * hs];
            for dir in 0..dirs {
                let (wd, rd, bd) = (&vw[dir * 3 * hs * inp..], &vr[dir * 3 * hs * hs..], &b[dir * 6 * hs..]);
                for bt in 0..batch {
                    let mut h = h0[(dir * batch + bt) * hs..(dir * batch + bt + 1) * hs].to_vec();
                    for step in 0..seq {
                        let t = if dir == 0 { step } else { seq - 1 - step };
                        let xt = &vx[(t * batch + bt) * inp..(t * batch + bt + 1) * inp];
                        let mv = |m: &[f32], row: usize, v: &[f32]| -> f32 { m[row * v.len()..(row + 1) * v.len()].iter().zip(v).map(|(a, b)| a * b).sum() };
                        let mut hn = vec![0.0; hs];
                        for j in 0..hs {
                            let z = sig(mv(wd, j, xt) + mv(rd, j, &h) + bd[j] + bd[3 * hs + j]);
                            let rr = sig(mv(wd, hs + j, xt) + mv(rd, hs + j, &h) + bd[hs + j] + bd[4 * hs + j]);
                            let hh = if lbr {
                                (mv(wd, 2 * hs + j, xt) + bd[2 * hs + j] + rr * (mv(rd, 2 * hs + j, &h) + bd[5 * hs + j])).tanh()
                            } else {
                                unimplemented!("GRU linear_before_reset=0")
                            };
                            hn[j] = (1.0 - z) * hh + z * h[j];
                        }
                        h = hn;
                        y[((t * dirs + dir) * batch + bt) * hs..((t * dirs + dir) * batch + bt + 1) * hs].copy_from_slice(&h);
                    }
                    yh[(dir * batch + bt) * hs..(dir * batch + bt + 1) * hs].copy_from_slice(&h);
                }
            }
            vec![V::F(vec![seq, dirs, batch, hs], y), V::F(vec![dirs, batch, hs], yh)]
        }
        op => panic!("onnx_run: op {op} not implemented"),
    }
}

impl Graph {
    /// Multiply-accumulates and weight count of each compute node, from a finished `run`'s tensors.
    pub fn macs(&self, env: &HashMap<String, V>) -> Vec<(String, String, usize, usize)> {
        let dims = |s: &str| -> Vec<usize> { env.get(s).or_else(|| self.init.get(s)).map(|v| v.dims().to_vec()).unwrap_or_default() };
        let params = |s: &str| -> usize { self.init.get(s).map_or(0, |v| v.dims().iter().product()) };
        let mut out = vec![];
        for n in &self.nodes {
            let o = dims(&n.outputs[0]);
            let p: usize = n.inputs.iter().skip(1).map(|i| params(i)).sum();
            let m = match n.op.as_str() {
                "Conv" => {
                    let w = dims(&n.inputs[1]);
                    o.iter().product::<usize>() * w[1] * w[2] * w[3]
                }
                "GRU" => {
                    let (x, w) = (dims(&n.inputs[0]), dims(&n.inputs[1]));
                    let hs = w[1] / 3;
                    x[0] * w[0] * x[1] * 3 * hs * (x[2] + hs)
                }
                "Gemm" | "MatMul" => {
                    let a = dims(&n.inputs[0]);
                    o.iter().product::<usize>() * a[a.len() - 1]
                }
                _ => continue,
            };
            out.push((n.op.clone(), n.outputs[0].clone(), m, p));
        }
        out
    }
}

impl Graph {
    /// The constant (initializer or Constant node) feeding input `idx` of the node that produces `output`
    /// (`/model/` prefix and `_output_0` suffix may be left out).
    pub fn param(&self, output: &str, idx: usize) -> &V {
        let full = if output.starts_with('/') { output.to_string() } else { format!("/model/{output}_output_0") };
        let n = self.nodes.iter().find(|n| n.outputs.first() == Some(&full)).unwrap_or_else(|| panic!("no node {full}"));
        let name = &n.inputs[idx];
        self.init
            .get(name)
            .or_else(|| {
                self.nodes.iter().find(|m| m.op == "Constant" && m.outputs[0] == *name).and_then(|m| match m.attrs.get("value") {
                    Some(A::T(t)) => Some(t),
                    _ => None,
                })
            })
            .unwrap_or_else(|| panic!("{full}: input {idx} ({name}) is not a constant"))
    }
}

/// Round to bfloat16 (nearest even) and back.
pub fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

impl Graph {
    /// A copy with every float initializer of rank >= 2 (the weight matrices / kernels) rounded to bf16.
    pub fn weights_bf16(&self) -> Graph {
        let mut g = self.clone();
        for v in g.init.values_mut() {
            if let V::F(d, x) = v {
                if d.len() >= 2 {
                    x.iter_mut().for_each(|a| *a = bf16_round(*a));
                }
            }
        }
        g
    }
}
