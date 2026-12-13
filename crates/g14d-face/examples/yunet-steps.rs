use g14d_face::{onnx, yunet};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net =
        yunet::YuNet::from_onnx(&onnx::load(&std::fs::read(&a[1]).unwrap()).unwrap()).unwrap();
    for (i, s) in net.steps.iter().enumerate() {
        let d = match &s.op {
            yunet::Op::Conv(c) => format!(
                "conv k{} s{} g{} {}->{} relu {} bias {}",
                c.k,
                c.stride,
                c.groups,
                c.cin,
                c.cout,
                c.relu,
                c.b.iter().any(|v| *v != 0.0)
            ),
            o => format!("{o:?}"),
        };
        println!("t{} = {d} <- {:?}", i + 1, s.inputs);
    }
    println!("heads {:?}", net.heads);
}
