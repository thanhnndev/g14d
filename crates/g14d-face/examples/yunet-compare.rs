//! Compare two YuNet ONNX files: same graph after parsing? how different are the weights?
use g14d_face::{onnx, yunet};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n1 = yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    let n2 = yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[2]).unwrap()).unwrap()).unwrap();
    println!(
        "steps {} vs {}, heads equal {}",
        n1.steps.len(),
        n2.steps.len(),
        n1.heads == n2.heads
    );
    let (mut same, mut diff, mut maxrel) = (0, 0, 0f32);
    for (s1, s2) in n1.steps.iter().zip(&n2.steps) {
        if let (yunet::Op::Conv(c1), yunet::Op::Conv(c2)) = (&s1.op, &s2.op) {
            let d =
                c1.w.iter()
                    .zip(&c2.w)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
            let m = c1.w.iter().map(|x| x.abs()).fold(0f32, f32::max);
            if d == 0.0 {
                same += 1
            } else {
                diff += 1
            }
            maxrel = maxrel.max(d / m);
        }
    }
    println!(
        "convs with identical weights {same}, different {diff}, max relative diff {maxrel:.3}"
    );
}
