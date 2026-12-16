//! `camera-model <model.onnx> <C> <H> <W>`: the folded graph (steps, shapes, MACs) and the fp32 time per image.
use g14d_camera::{graph::Graph, onnx};
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [path, c, h, w] = a.as_slice() else {
        return Err("usage: camera-model <model.onnx> <C> <H> <W>".into());
    };
    let dim = |s: &String| s.parse::<usize>().map_err(|e| e.to_string());
    let dims = [1, dim(c)?, dim(h)?, dim(w)?];
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let g = Graph::new(onnx::load(&bytes)?, &dims)?;
    let short = |s: &str| s.rsplit('/').next().unwrap_or(s).to_string();
    for (k, s) in g.steps.iter().enumerate() {
        let n = &s.node;
        let what = match g.consts.get(n.inputs.get(1).map_or("", |v| v)) {
            Some(t) if n.op == "Conv" => format!(
                "{}x{} s{} g{} pads {:?}",
                t.dims[2],
                t.dims[3],
                n.ints("strides").map_or(1, |s| s[0]),
                n.int("group", 1),
                n.ints("pads").unwrap_or(&[])
            ),
            Some(t) => format!("const {:?}", t.dims),
            None => String::new(),
        };
        let from: Vec<String> = n
            .inputs
            .iter()
            .filter(|i| !g.consts.contains_key(*i) && !i.is_empty())
            .map(
                |i| match g.steps.iter().position(|s| s.node.outputs[0] == *i) {
                    Some(p) => p.to_string(),
                    None => short(i),
                },
            )
            .collect();
        println!(
            "{k:3} {:22} {:?} <- [{}] {what}",
            n.op,
            &s.dims[1..],
            from.join(", ")
        );
    }
    println!("{} steps, {:.1} MMAC", g.steps.len(), g.macs() as f64 / 1e6);
    let x = vec![0.5; dims.iter().product()];
    g.run(x.clone())?;
    let t = Instant::now();
    for _ in 0..5 {
        g.run(x.clone())?;
    }
    println!(
        "fp32 on the CPU: {:.1} ms",
        t.elapsed().as_secs_f64() * 200.0
    );
    Ok(())
}
