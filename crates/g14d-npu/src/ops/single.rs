//! One streamed op on one core, as its own design: input buffer (f32) → `sym_begin`, the weight stream in chunks →
//! `sym_chunk`, `sym_end` → output buffer (f32). One dispatch per step; the core keeps its state between dispatches.
//! Used to test ops on the NPU one at a time, and as the shape of a streamed stage in larger designs.
use crate::mlir::memref;

pub struct Streamed<'a> {
    pub sym: &'a str,
    pub obj: &'a str,
    pub n_in: usize,
    pub n_out: usize,
    pub ch: usize,
    pub n_chunks: usize,
    /// Core data memory the kernel's statics need (bytes), on top of the FIFO buffers.
    pub data: usize,
}

impl Streamed<'_> {
    pub fn mlir(&self) -> String {
        let (fi, fw, fo) = (memref(self.n_in, "f32"), memref(self.ch, "bf16"), memref(self.n_out, "f32"));
        let nw = self.ch * self.n_chunks;
        let tw = memref(nw, "bf16");
        let (s, o, ni, no, ch, nch) = (self.sym, self.obj, self.n_in, self.n_out, self.ch, self.n_chunks);
        let half = ch / 2;
        let data = self.data;
        format!(
            r#"module {{
  aie.device(npu2) {{
    %core = aie.logical_tile<CoreTile>(?, ?)
    %shim_in = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_w = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_out = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @io_in(%shim_in, {{%core}}, 1 : i32) : !aie.objectfifo<{fi}>
    aie.objectfifo @wts(%shim_w, {{%core}}, 2 : i32) : !aie.objectfifo<{fw}>
    aie.objectfifo @io_out(%core, {{%shim_out}}, 1 : i32) : !aie.objectfifo<{fo}>
    func.func private @{s}_begin({fi}) attributes {{link_with = "{o}"}}
    func.func private @{s}_chunk({fw}) attributes {{link_with = "{o}"}}
    func.func private @{s}_end({fo}) attributes {{link_with = "{o}"}}
    %0 = aie.core(%core) {{
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %nch = arith.constant {nch} : index
      scf.while : () -> () {{
        %true = arith.constant true
        scf.condition(%true)
      }} do {{
        %i = aie.objectfifo.acquire @io_in(Consume, 1) : {fi}
        func.call @{s}_begin(%i) : ({fi}) -> ()
        aie.objectfifo.release @io_in(Consume, 1)
        scf.for %k = %c0 to %nch step %c1 {{
          %w = aie.objectfifo.acquire @wts(Consume, 1) : {fw}
          func.call @{s}_chunk(%w) : ({fw}) -> ()
          aie.objectfifo.release @wts(Consume, 1)
        }}
        %o = aie.objectfifo.acquire @io_out(Produce, 1) : {fo}
        func.call @{s}_end(%o) : ({fo}) -> ()
        aie.objectfifo.release @io_out(Produce, 1)
        scf.yield
      }}
      aie.end
    }} {{stack_size = 8192 : i32, data_size = {data} : i32}}
    aie.runtime_sequence(%a_in: {fi}, %a_w: {tw}, %a_out: {fo}) {{
      %1 = aiex.dma_configure_task_for @io_in {{
        aie.dma_bd(%a_in : {fi} offset = 0 len = {ni} sizes = [1, 1, 1, {ni}] strides = [0, 0, 0, 1])
        aie.end
      }}
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @wts {{
        aie.dma_bd(%a_w : {tw} offset = 0 len = {nw} sizes = [1, {nch}, 2, {half}] strides = [0, {ch}, {half}, 1])
        aie.end
      }}
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @io_out {{
        aie.dma_bd(%a_out : {fo} offset = 0 len = {no} sizes = [1, 1, 1, {no}] strides = [0, 0, 0, 1])
        aie.end
      }} {{issue_token = true}}
      aiex.dma_start_task(%3)
      aiex.dma_await_task(%3)
      aiex.dma_free_task(%1)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
    }}
  }}
}}
"#
        )
    }
}
