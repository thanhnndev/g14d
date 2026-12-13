// Whole DTLN hop on one core: io_in -> dtln_begin, NCH weight chunks -> dtln_chunk, dtln_end -> io_out.
// Hand-written AIE dialect, compiled by aiecc (native) from `g14d-bench-npu build-dtln`. @NCH@ and @NW@
// are filled in by the builder.
module {
  aie.device(npu2) {
    %core = aie.logical_tile<CoreTile>(?, ?)
    %shim_in = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_w = aie.logical_tile<ShimNOCTile>(?, ?)
    %shim_out = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @io_in(%shim_in, {%core}, 1 : i32) : !aie.objectfifo<memref<1840xf32>>
    aie.objectfifo @wts(%shim_w, {%core}, 2 : i32) : !aie.objectfifo<memref<2048xbf16>>
    aie.objectfifo @io_out(%core, {%shim_out}, 1 : i32) : !aie.objectfifo<memref<1536xf32>>
    func.func private @dtln_begin(memref<1840xf32>) attributes {link_with = "dtln.o"}
    func.func private @dtln_chunk(memref<2048xbf16>) attributes {link_with = "dtln.o"}
    func.func private @dtln_end(memref<1536xf32>) attributes {link_with = "dtln.o"}
    %0 = aie.core(%core) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %nch = arith.constant @NCH@ : index
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %i = aie.objectfifo.acquire @io_in(Consume, 1) : memref<1840xf32>
        func.call @dtln_begin(%i) : (memref<1840xf32>) -> ()
        aie.objectfifo.release @io_in(Consume, 1)
        scf.for %k = %c0 to %nch step %c1 {
          %w = aie.objectfifo.acquire @wts(Consume, 1) : memref<2048xbf16>
          func.call @dtln_chunk(%w) : (memref<2048xbf16>) -> ()
          aie.objectfifo.release @wts(Consume, 1)
        }
        %o = aie.objectfifo.acquire @io_out(Produce, 1) : memref<1536xf32>
        func.call @dtln_end(%o) : (memref<1536xf32>) -> ()
        aie.objectfifo.release @io_out(Produce, 1)
        scf.yield
      }
      aie.end
    } {stack_size = 8192 : i32, data_size = 13312 : i32}
    aie.runtime_sequence(%a_in: memref<1840xf32>, %a_w: memref<@NW@xbf16>, %a_out: memref<1536xf32>) {
      %1 = aiex.dma_configure_task_for @io_in {
        aie.dma_bd(%a_in : memref<1840xf32> offset = 0 len = 1840 sizes = [1, 1, 1, 1840] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @wts {
        aie.dma_bd(%a_w : memref<@NW@xbf16> offset = 0 len = @NW@ sizes = [1, @NCH@, 2, 1024] strides = [0, 2048, 1024, 1])
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @io_out {
        aie.dma_bd(%a_out : memref<1536xf32> offset = 0 len = 1536 sizes = [1, 1, 1, 1536] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%3)
      aiex.dma_await_task(%3)
      aiex.dma_free_task(%1)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
    }
  }
}
