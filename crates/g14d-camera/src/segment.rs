//! The person segmentation network (Longpipe `small`): a short fp32 front and an fp32 refiner on the CPU, and the int8
//! body between them, which is what the NPU runs.

use crate::graph::Graph;
use crate::net::{Net, QNet, pixels, transpose};
use crate::onnx;

/// Model input, and the mask: height and width.
pub const SIZE: (usize, usize) = (224, 384);
/// The body's input and output as the graph has them (before [`transpose`]).
const BODY_IN: (usize, usize, usize) = (32, 56, 96);
const BODY_OUT: (usize, usize, usize) = (2, 112, 192);

/// Largest magnitude of every body tensor over the calibration frames (`examples/quantise.rs`), divided by 127.
const SCALES: &str = include_str!("longpipe.scales");

pub struct Model {
    pub graph: Graph,
    /// First and last graph step of the body.
    pub first: usize,
    pub last: usize,
    pub net: Net,
}

impl Model {
    pub fn load(onnx: &[u8]) -> Result<Model, String> {
        let graph = Graph::new(onnx::load(onnx)?, &[1, 3, SIZE.0, SIZE.1])?;
        let find = |op: &str, (c, h, w): (usize, usize, usize)| {
            graph
                .steps
                .iter()
                .position(|s| s.node.op == op && s.dims[1..] == [c, h, w])
                .ok_or_else(|| format!("not the expected network: no {op} of {c}x{h}x{w}"))
        };
        let first = find("Clip", BODY_IN)? + 1;
        let last = find("Relu", BODY_OUT)?;
        let mut net = Net::lower(&graph, first, last, true)?;
        net.fuse_last_upsample()?;
        Ok(Model {
            graph,
            first,
            last,
            net,
        })
    }

    /// The int8 body with the calibrated scales.
    pub fn quantised(&self) -> Result<QNet, String> {
        let v: Vec<f32> = SCALES
            .split_whitespace()
            .map(|v| v.parse().map_err(|e| format!("scales: {e}")))
            .collect::<Result<_, _>>()?;
        if v.len() != self.net.shapes.len() {
            return Err("scales do not fit the network".into());
        }
        let per = v.iter().zip(&self.net.shapes).map(|(v, s)| vec![*v; s.0]);
        Ok(QNet::from_scales(&self.net, per.collect()))
    }

    /// The body's input for an RGB image (planar, 0..1).
    pub fn front(&self, rgb: &[f32]) -> Result<Vec<f32>, String> {
        let y = self.graph.run_to(self.first - 1, rgb.to_vec())?;
        Ok(transpose(y.floats(), BODY_IN))
    }

    /// The mask, from the body's output and the image.
    pub fn back(&self, y: &[f32], rgb: &[f32]) -> Result<Vec<f32>, String> {
        let y = pixels(y, *self.net.shapes.last().unwrap());
        let (c, h, w) = BODY_OUT;
        let y = transpose(&y, (c, w, h));
        let a = self.graph.resume(self.last, y, rgb.to_vec())?;
        Ok(a.floats().to_vec())
    }
}
