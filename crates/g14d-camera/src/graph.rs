//! An ONNX model with a fixed input shape, constants folded: what is left are the steps that depend on the image.
//! [`Graph::run`] is the fp32 reference (the CPU fallback and the yardstick for the int8 NPU version).

use crate::onnx::{Data, Model, Node, Tensor};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Step {
    pub node: Node,
    /// Output shape.
    pub dims: Vec<usize>,
}

#[derive(Debug)]
pub struct Graph {
    pub input: String,
    pub input_dims: Vec<usize>,
    pub output: String,
    pub steps: Vec<Step>,
    pub consts: HashMap<String, Tensor>,
}

impl Graph {
    /// Fix the input shape and fold everything that does not depend on the input's values.
    pub fn new(m: Model, input_dims: &[usize]) -> Result<Graph, String> {
        let [input] = m.inputs.as_slice() else {
            return Err(format!("{} inputs, expected one", m.inputs.len()));
        };
        let mut consts = m.inits;
        // Shapes of the image-dependent tensors, found by running the graph once on zeros.
        let mut live: HashMap<String, Tensor> = HashMap::new();
        let n = input_dims.iter().product();
        live.insert(input.clone(), Tensor::f(input_dims.to_vec(), vec![0.5; n]));
        let mut steps = Vec::new();
        for node in m.nodes {
            let out = node.outputs[0].clone();
            if node.op == "Shape" {
                let t = live
                    .get(&node.inputs[0])
                    .or_else(|| consts.get(&node.inputs[0]))
                    .ok_or_else(|| format!("missing {}", node.inputs[0]))?;
                let d: Vec<i64> = t.dims.iter().map(|&d| d as i64).collect();
                consts.insert(out, Tensor::i(vec![d.len()], d));
                continue;
            }
            let is_live = node.inputs.iter().any(|i| live.contains_key(i));
            let t = {
                let ins = node
                    .inputs
                    .iter()
                    .map(|i| {
                        if i.is_empty() {
                            return Ok(None);
                        }
                        live.get(i)
                            .or_else(|| consts.get(i))
                            .map(Some)
                            .ok_or_else(|| format!("{}: missing input {i}", node.op))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                eval(&node, &ins)?
            };
            if is_live {
                steps.push(Step {
                    dims: t.dims.clone(),
                    node,
                });
                live.insert(out, t);
            } else {
                consts.insert(out, t);
            }
        }
        let output = m.outputs.first().ok_or("no output")?.clone();
        // Keep only what the steps read.
        consts.retain(|k, _| steps.iter().any(|s| s.node.inputs.contains(k)));
        Ok(Graph {
            input: input.clone(),
            input_dims: input_dims.to_vec(),
            output,
            steps,
            consts,
        })
    }

    /// fp32 forward pass; `tap` sees every step's output.
    pub fn run_with(&self, x: Vec<f32>, tap: impl FnMut(&Step, &Tensor)) -> Result<Tensor, String> {
        self.forward(
            0..self.steps.len(),
            HashMap::from([(self.input.as_str(), x)]),
            tap,
        )
    }

    /// The output of step `last`, running only up to it.
    pub fn run_to(&self, last: usize, x: Vec<f32>) -> Result<Tensor, String> {
        let part = HashMap::from([(self.input.as_str(), x)]);
        self.forward(0..last + 1, part, |_, _| {})
    }

    /// Run the steps after `last`, whose output is `y`, on image `x`.
    pub fn resume(&self, last: usize, y: Vec<f32>, x: Vec<f32>) -> Result<Tensor, String> {
        let name = self.steps[last].node.outputs[0].as_str();
        self.forward(
            last + 1..self.steps.len(),
            HashMap::from([(self.input.as_str(), x), (name, y)]),
            |_, _| {},
        )
    }

    fn forward(
        &self,
        part: std::ops::Range<usize>,
        given: HashMap<&str, Vec<f32>>,
        mut tap: impl FnMut(&Step, &Tensor),
    ) -> Result<Tensor, String> {
        let mut last: HashMap<&str, usize> = HashMap::new();
        for (k, s) in self.steps.iter().enumerate() {
            for i in &s.node.inputs {
                last.insert(i, k);
            }
        }
        let mut live: HashMap<&str, Tensor> = given
            .into_iter()
            .map(|(k, x)| {
                let made = self.steps.iter().find(|s| s.node.outputs[0] == k);
                let dims = made.map_or(&self.input_dims, |s| &s.dims);
                (k, Tensor::f(dims.clone(), x))
            })
            .collect();
        for (k, s) in self
            .steps
            .iter()
            .enumerate()
            .take(part.end)
            .skip(part.start)
        {
            let t = {
                let ins: Vec<Option<&Tensor>> = s
                    .node
                    .inputs
                    .iter()
                    .map(|i| live.get(i.as_str()).or_else(|| self.consts.get(i)))
                    .collect();
                eval(&s.node, &ins)?
            };
            tap(s, &t);
            for i in &s.node.inputs {
                if last.get(i.as_str()) == Some(&k) {
                    live.remove(i.as_str());
                }
            }
            live.insert(&s.node.outputs[0], t);
        }
        let out = if part.end == self.steps.len() {
            &self.output
        } else {
            &self.steps[part.end - 1].node.outputs[0]
        };
        live.remove(out.as_str())
            .ok_or_else(|| "the output was not computed".into())
    }

    pub fn run(&self, x: Vec<f32>) -> Result<Tensor, String> {
        self.run_with(x, |_, _| {})
    }

    /// Multiply-accumulates of the convolutions.
    pub fn macs(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.node.op == "Conv")
            .map(|s| {
                let w = &self.consts[&s.node.inputs[1]].dims;
                s.dims.iter().product::<usize>() * w[1] * w[2] * w[3]
            })
            .sum()
    }
}

fn eval(n: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor, String> {
    let get = |i: usize| -> Result<&Tensor, String> {
        ins.get(i)
            .copied()
            .flatten()
            .ok_or_else(|| format!("{}: no input {i}", n.op))
    };
    let opt = |i: usize| ins.get(i).copied().flatten();
    let map = |f: &dyn Fn(f32) -> f32| -> Result<Tensor, String> {
        let x = get(0)?;
        Ok(Tensor::f(
            x.dims.clone(),
            x.floats().iter().map(|&v| f(v)).collect(),
        ))
    };
    Ok(match n.op.as_str() {
        "Constant" => n
            .attrs
            .get("value")
            .and_then(|a| a.t.clone())
            .ok_or("Constant without a tensor")?,
        "ConstantOfShape" => {
            let dims: Vec<usize> = get(0)?.ints().iter().map(|&d| d as usize).collect();
            let len = dims.iter().product();
            match n.attrs.get("value").and_then(|a| a.t.as_ref()) {
                Some(t) => match &t.data {
                    Data::F(v) => Tensor::f(dims, vec![v[0]; len]),
                    Data::I(v) => Tensor::i(dims, vec![v[0]; len]),
                },
                None => Tensor::f(dims, vec![0.0; len]),
            }
        }
        "Conv" => conv(n, get(0)?, get(1)?, opt(2))?,
        "ConvTranspose" => conv_transpose(n, get(0)?, get(1)?, opt(2))?,
        "Relu" => map(&|v| v.max(0.0))?,
        "Sigmoid" => map(&|v| 1.0 / (1.0 + (-v).exp()))?,
        "Tanh" => map(&f32::tanh)?,
        "HardSwish" => map(&|v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0))?,
        "Ceil" => map(&f32::ceil)?,
        "Clip" => {
            let scalar = |i: usize, k: &str, d: f32| match opt(i) {
                Some(t) => t.floats()[0],
                None => n.float(k, d),
            };
            let (lo, hi) = (scalar(1, "min", f32::MIN), scalar(2, "max", f32::MAX));
            map(&|v| v.max(lo).min(hi))?
        }
        "Cast" => {
            let x = get(0)?;
            match (n.int("to", 1), &x.data) {
                (1, Data::I(v)) => Tensor::f(x.dims.clone(), v.iter().map(|&v| v as f32).collect()),
                (6 | 7, Data::F(v)) => {
                    Tensor::i(x.dims.clone(), v.iter().map(|&v| v as i64).collect())
                }
                (1 | 6 | 7, _) => x.clone(),
                (t, _) => return Err(format!("Cast to {t}")),
            }
        }
        "Add" | "Sub" | "Mul" | "Div" => binary(&n.op, get(0)?, get(1)?)?,
        "Concat" => {
            let all = ins.iter().flatten().copied().collect::<Vec<_>>();
            concat(&all, n.int("axis", 0))?
        }
        "Gather" => {
            let (x, i) = (get(0)?, get(1)?);
            if x.dims.len() != 1 || n.int("axis", 0) != 0 {
                return Err("Gather is supported on vectors only".into());
            }
            let at = |v: i64| {
                if v < 0 {
                    (v + x.dims[0] as i64) as usize
                } else {
                    v as usize
                }
            };
            match &x.data {
                Data::F(v) => {
                    Tensor::f(i.dims.clone(), i.ints().iter().map(|&k| v[at(k)]).collect())
                }
                Data::I(v) => {
                    Tensor::i(i.dims.clone(), i.ints().iter().map(|&k| v[at(k)]).collect())
                }
            }
        }
        "Unsqueeze" => {
            let x = get(0)?;
            let axes: Vec<i64> = match opt(1) {
                Some(t) => t.ints().to_vec(),
                None => n.ints("axes").ok_or("Unsqueeze without axes")?.to_vec(),
            };
            let rank = x.dims.len() + axes.len();
            let mut dims = x.dims.clone();
            let mut at: Vec<usize> = axes
                .iter()
                .map(|&a| if a < 0 { a + rank as i64 } else { a } as usize)
                .collect();
            at.sort();
            for a in at {
                dims.insert(a, 1);
            }
            Tensor {
                dims,
                data: x.data.clone(),
            }
        }
        "Reshape" => {
            let (x, s) = (get(0)?, get(1)?.ints());
            let mut dims: Vec<usize> = s
                .iter()
                .enumerate()
                .map(|(i, &d)| match d {
                    0 => x.dims[i],
                    -1 => 1,
                    d => d as usize,
                })
                .collect();
            if let Some(k) = s.iter().position(|&d| d == -1) {
                let rest: usize = dims.iter().product();
                dims[k] = x.dims.iter().product::<usize>() / rest.max(1);
            }
            match &x.data {
                Data::F(v) => Tensor::f(dims, v.clone()),
                Data::I(v) => Tensor::i(dims, v.clone()),
            }
        }
        "Transpose" => {
            let x = get(0)?;
            let p = n.ints("perm").ok_or("Transpose without perm")?;
            if x.dims.len() != 2 || p != [1, 0] {
                return Err("Transpose is supported on matrices only".into());
            }
            let (h, w) = (x.dims[0], x.dims[1]);
            let order = (0..w).flat_map(|j| (0..h).map(move |i| i * w + j));
            match &x.data {
                Data::F(v) => Tensor::f(vec![w, h], order.map(|k| v[k]).collect()),
                Data::I(v) => Tensor::i(vec![w, h], order.map(|k| v[k]).collect()),
            }
        }
        "Slice" => slice(get(0)?, get(1)?, get(2)?, opt(3), opt(4))?,
        "Pad" => {
            let x = get(0)?;
            let p = get(1)?.ints();
            let &[b, c, h, w] = x.dims.as_slice() else {
                return Err("Pad expects NCHW".into());
            };
            if p[0] != 0 || p[1] != 0 || p[4] != 0 || p[5] != 0 {
                return Err("Pad over batch or channels".into());
            }
            let (t, l, bt, r) = (p[2] as usize, p[3] as usize, p[6] as usize, p[7] as usize);
            let (h2, w2) = (h + t + bt, w + l + r);
            let fill = opt(2).map_or(0.0, |v| v.floats()[0]);
            let mut y = vec![fill; b * c * h2 * w2];
            for (k, row) in x.floats().chunks(w).enumerate() {
                let (ch, yy) = (k / h, k % h);
                let o = (ch * h2 + yy + t) * w2 + l;
                y[o..o + w].copy_from_slice(row);
            }
            Tensor::f(vec![b, c, h2, w2], y)
        }
        "Resize" => {
            let x = get(0)?;
            let &[b, c, h, w] = x.dims.as_slice() else {
                return Err("Resize expects NCHW".into());
            };
            let (h2, w2) = match (opt(3), opt(2)) {
                (Some(s), _) => (s.ints()[2] as usize, s.ints()[3] as usize),
                (None, Some(s)) => (
                    (h as f32 * s.floats()[2]) as usize,
                    (w as f32 * s.floats()[3]) as usize,
                ),
                _ => return Err("Resize without a size".into()),
            };
            if n.str("mode") != Some("linear") {
                return Err(format!("Resize mode {:?}", n.str("mode")));
            }
            let mut y = Vec::with_capacity(b * c * h2 * w2);
            for p in x.floats().chunks(h * w) {
                y.extend(bilinear(p, h, w, h2, w2));
            }
            Tensor::f(vec![b, c, h2, w2], y)
        }
        "ReduceMean" | "GlobalAveragePool" => {
            let x = get(0)?;
            let &[b, c, h, w] = x.dims.as_slice() else {
                return Err("mean expects NCHW".into());
            };
            let y = x
                .floats()
                .chunks(h * w)
                .map(|p| p.iter().sum::<f32>() / (h * w) as f32)
                .collect();
            Tensor::f(vec![b, c, 1, 1], y)
        }
        "BatchNormalization" => {
            let (x, s, b, m, v) = (get(0)?, get(1)?, get(2)?, get(3)?, get(4)?);
            let eps = n.float("epsilon", 1e-5);
            let hw: usize = x.dims[2..].iter().product();
            let mut y = x.floats().to_vec();
            for (c, p) in y.chunks_mut(hw).enumerate() {
                let g = s.floats()[c] / (v.floats()[c] + eps).sqrt();
                let o = b.floats()[c] - m.floats()[c] * g;
                p.iter_mut().for_each(|v| *v = *v * g + o);
            }
            Tensor::f(x.dims.clone(), y)
        }
        "InstanceNormalization" => {
            let (x, s, b) = (get(0)?, get(1)?, get(2)?);
            let eps = n.float("epsilon", 1e-5);
            let hw: usize = x.dims[2..].iter().product();
            let mut y = x.floats().to_vec();
            for (c, p) in y.chunks_mut(hw).enumerate() {
                let m = p.iter().sum::<f32>() / hw as f32;
                let v = p.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / hw as f32;
                let g = s.floats()[c] / (v + eps).sqrt();
                p.iter_mut().for_each(|v| *v = (*v - m) * g + b.floats()[c]);
            }
            Tensor::f(x.dims.clone(), y)
        }
        "MatMul" => {
            let (a, b) = (get(0)?, get(1)?);
            let (&[h, k], &[k2, w]) = (a.dims.as_slice(), b.dims.as_slice()) else {
                return Err("MatMul expects matrices".into());
            };
            if k != k2 {
                return Err(format!("MatMul {:?} x {:?}", a.dims, b.dims));
            }
            let mut y = vec![0.0; h * w];
            for i in 0..h {
                for j in 0..k {
                    let v = a.floats()[i * k + j];
                    for (o, b) in y[i * w..][..w].iter_mut().zip(&b.floats()[j * w..]) {
                        *o += v * b;
                    }
                }
            }
            Tensor::f(vec![h, w], y)
        }
        "Expand" => {
            let dims: Vec<usize> = get(1)?.ints().iter().map(|&d| d as usize).collect();
            let one = Tensor::f(dims.clone(), vec![1.0; dims.iter().product()]);
            binary("Mul", get(0)?, &one)?
        }
        op => return Err(format!("operator {op} is not supported")),
    })
}

fn concat(v: &[&Tensor], axis: i64) -> Result<Tensor, String> {
    let rank = v[0].dims.len();
    let a = if axis < 0 { axis + rank as i64 } else { axis } as usize;
    let mut dims = v[0].dims.clone();
    dims[a] = v.iter().map(|t| t.dims[a]).sum();
    let outer: usize = dims[..a].iter().product();
    let size = |t: &Tensor| t.dims[a..].iter().product::<usize>();
    Ok(match &v[0].data {
        Data::F(_) => {
            let mut y = Vec::with_capacity(dims.iter().product());
            for o in 0..outer {
                for t in v {
                    y.extend_from_slice(&t.floats()[o * size(t)..][..size(t)]);
                }
            }
            Tensor::f(dims, y)
        }
        Data::I(_) => {
            let mut y = Vec::new();
            for o in 0..outer {
                for t in v {
                    y.extend_from_slice(&t.ints()[o * size(t)..][..size(t)]);
                }
            }
            Tensor::i(dims, y)
        }
    })
}

fn slice(
    x: &Tensor,
    starts: &Tensor,
    ends: &Tensor,
    axes: Option<&Tensor>,
    steps: Option<&Tensor>,
) -> Result<Tensor, String> {
    let rank = x.dims.len();
    let mut range: Vec<(i64, i64, usize)> = x.dims.iter().map(|&d| (0, 1, d)).collect();
    for k in 0..starts.ints().len() {
        let a = axes.map_or(k as i64, |a| a.ints()[k]);
        let a = if a < 0 { a + rank as i64 } else { a } as usize;
        let d = x.dims[a] as i64;
        let st = steps.map_or(1, |s| s.ints()[k]);
        let norm = |v: i64| if v < 0 { v.saturating_add(d) } else { v };
        let (s, e) = (norm(starts.ints()[k]), norm(ends.ints()[k]));
        let (s, n) = if st > 0 {
            let (s, e) = (s.clamp(0, d), e.clamp(0, d));
            (s, (e - s + st - 1).max(0) / st)
        } else {
            let (s, e) = (s.clamp(0, d - 1), e.clamp(-1, d - 1));
            (s, (s - e - st - 1).max(0) / -st)
        };
        range[a] = (s, st, n as usize);
    }
    let dims: Vec<usize> = range.iter().map(|r| r.2).collect();
    let mut idx = vec![0usize];
    for (a, &(s, st, n)) in range.iter().enumerate() {
        let d = x.dims[a];
        idx = idx
            .iter()
            .flat_map(|&b| (0..n).map(move |k| b * d + (s + st * k as i64) as usize))
            .collect();
    }
    Ok(match &x.data {
        Data::F(v) => Tensor::f(dims, idx.iter().map(|&i| v[i]).collect()),
        Data::I(v) => Tensor::i(dims, idx.iter().map(|&i| v[i]).collect()),
    })
}

fn binary(op: &str, a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let rank = a.dims.len().max(b.dims.len());
    let pad = |t: &Tensor| -> Vec<usize> {
        let mut d = vec![1; rank - t.dims.len()];
        d.extend(&t.dims);
        d
    };
    let (da, db) = (pad(a), pad(b));
    let mut dims = Vec::with_capacity(rank);
    for (&x, &y) in da.iter().zip(&db) {
        if x != y && x != 1 && y != 1 {
            return Err(format!("{op}: {:?} with {:?}", a.dims, b.dims));
        }
        dims.push(x.max(y));
    }
    let index = |d: &[usize]| -> Vec<usize> {
        let mut idx = vec![0usize];
        for (k, &n) in d.iter().enumerate() {
            idx = idx
                .iter()
                .flat_map(|&b| (0..dims[k]).map(move |i| b * n + if n == 1 { 0 } else { i }))
                .collect();
        }
        idx
    };
    let (ia, ib) = (index(&da), index(&db));
    Ok(match (&a.data, &b.data) {
        (Data::F(x), Data::F(y)) => {
            let f: fn(f32, f32) -> f32 = match op {
                "Add" => |a, b| a + b,
                "Sub" => |a, b| a - b,
                "Mul" => |a, b| a * b,
                _ => |a, b| a / b,
            };
            let v = ia.iter().zip(&ib).map(|(&i, &j)| f(x[i], y[j])).collect();
            Tensor::f(dims, v)
        }
        (Data::I(x), Data::I(y)) => {
            let f: fn(i64, i64) -> i64 = match op {
                "Add" => |a, b| a + b,
                "Sub" => |a, b| a - b,
                "Mul" => |a, b| a * b,
                _ => |a, b| a / b,
            };
            let v = ia.iter().zip(&ib).map(|(&i, &j)| f(x[i], y[j])).collect();
            Tensor::i(dims, v)
        }
        _ => return Err(format!("{op} of mixed types")),
    })
}

/// One plane, half-pixel centres, edges clamped (ONNX `half_pixel` / `pytorch_half_pixel` for sizes above 1).
pub fn bilinear(x: &[f32], h: usize, w: usize, h2: usize, w2: usize) -> Vec<f32> {
    let axis = |n: usize, n2: usize| -> Vec<(usize, usize, f32)> {
        (0..n2)
            .map(|i| {
                let p = ((i as f32 + 0.5) * n as f32 / n2 as f32 - 0.5).clamp(0.0, (n - 1) as f32);
                let a = p as usize;
                (a, (a + 1).min(n - 1), p - a as f32)
            })
            .collect()
    };
    let (ys, xs) = (axis(h, h2), axis(w, w2));
    let mut out = Vec::with_capacity(h2 * w2);
    for &(y0, y1, fy) in &ys {
        let (a, b) = (&x[y0 * w..][..w], &x[y1 * w..][..w]);
        for &(x0, x1, fx) in &xs {
            let t = a[x0] + (a[x1] - a[x0]) * fx;
            let u = b[x0] + (b[x1] - b[x0]) * fx;
            out.push(t + (u - t) * fy);
        }
    }
    out
}

fn pair(n: &Node, k: &str, d: usize) -> (usize, usize) {
    match n.ints(k) {
        Some([a, b]) => (*a as usize, *b as usize),
        _ => (d, d),
    }
}

/// Run `f(channel, plane)` over the output planes on all cores.
fn planes(y: &mut [f32], hw: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let c = y.len() / hw;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let per = c.div_ceil(threads).max(1);
    if y.len() < 1 << 15 {
        for (o, p) in y.chunks_mut(hw).enumerate() {
            f(o, p);
        }
        return;
    }
    std::thread::scope(|s| {
        for (k, part) in y.chunks_mut(per * hw).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, p) in part.chunks_mut(hw).enumerate() {
                    f(k * per + i, p);
                }
            });
        }
    });
}

fn conv(n: &Node, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor, String> {
    let (&[1, ci, h, wi], &[co, cg, kh, kw]) = (x.dims.as_slice(), w.dims.as_slice()) else {
        return Err(format!("Conv {:?} with {:?}", x.dims, w.dims));
    };
    let g = n.int("group", 1) as usize;
    let (sh, sw) = pair(n, "strides", 1);
    let p: Vec<usize> = match n.ints("pads") {
        Some(p) if p.len() == 4 => p.iter().map(|&v| v as usize).collect(),
        _ => vec![0; 4],
    };
    if pair(n, "dilations", 1) != (1, 1) || cg * g != ci {
        return Err(format!(
            "Conv: dilation or groups ({g} groups, {ci} channels)"
        ));
    }
    let (h2, w2) = (
        (h + p[0] + p[2] - kh) / sh + 1,
        (wi + p[1] + p[3] - kw) / sw + 1,
    );
    let (xv, wv) = (x.floats(), w.floats());
    let mut y = vec![0.0; co * h2 * w2];
    planes(&mut y, h2 * w2, |o, out| {
        if let Some(b) = b {
            out.fill(b.floats()[o]);
        }
        let first = o / (co / g) * cg;
        for i in 0..cg {
            let plane = &xv[(first + i) * h * wi..][..h * wi];
            for ky in 0..kh {
                for kx in 0..kw {
                    let k = wv[((o * cg + i) * kh + ky) * kw + kx];
                    if k == 0.0 {
                        continue;
                    }
                    // Output columns whose input column is inside the image.
                    let x0 = p[1].saturating_sub(kx).div_ceil(sw);
                    let x1 = if wi + p[1] > kx {
                        ((wi + p[1] - kx - 1) / sw + 1).min(w2)
                    } else {
                        0
                    };
                    if x0 >= x1 {
                        continue;
                    }
                    for yo in 0..h2 {
                        let yi = yo * sh + ky;
                        if yi < p[0] || yi - p[0] >= h {
                            continue;
                        }
                        let row = &plane[(yi - p[0]) * wi..][..wi];
                        let out = &mut out[yo * w2 + x0..yo * w2 + x1];
                        let row = &row[x0 * sw + kx - p[1]..];
                        if sw == 1 {
                            for (a, v) in out.iter_mut().zip(row) {
                                *a += k * v;
                            }
                        } else {
                            for (a, v) in out.iter_mut().zip(row.iter().step_by(sw)) {
                                *a += k * v;
                            }
                        }
                    }
                }
            }
        }
    });
    Ok(Tensor::f(vec![1, co, h2, w2], y))
}

fn conv_transpose(n: &Node, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor, String> {
    let (&[1, ci, h, wi], &[ci2, co, kh, kw]) = (x.dims.as_slice(), w.dims.as_slice()) else {
        return Err(format!("ConvTranspose {:?} with {:?}", x.dims, w.dims));
    };
    let (sh, sw) = pair(n, "strides", 1);
    if ci != ci2 || n.int("group", 1) != 1 || n.ints("pads").is_some_and(|p| p != [0; 4]) {
        return Err("ConvTranspose: groups or padding".into());
    }
    let (h2, w2) = ((h - 1) * sh + kh, (wi - 1) * sw + kw);
    let mut y = vec![0.0; co * h2 * w2];
    for o in 0..co {
        let out = &mut y[o * h2 * w2..][..h2 * w2];
        if let Some(b) = b {
            out.fill(b.floats()[o]);
        }
        for i in 0..ci {
            for yi in 0..h {
                for xi in 0..wi {
                    let v = x.floats()[(i * h + yi) * wi + xi];
                    for ky in 0..kh {
                        for kx in 0..kw {
                            out[(yi * sh + ky) * w2 + xi * sw + kx] +=
                                v * w.floats()[((i * co + o) * kh + ky) * kw + kx];
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::f(vec![1, co, h2, w2], y))
}
