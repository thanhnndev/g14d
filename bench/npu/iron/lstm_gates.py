#!/usr/bin/env python3
"""DTLN's first LSTM step on the NPU (mlir-aie / IRON, Strix = npu2).

The NPU computes the gate pre-activations of one LSTM step,
    g = W_cat @ [x; h; 1; 0...]          (512 x 448, bf16 in, bf16 out)
where W_cat = [W_ih | W_hh | b_ih + b_hh | 0-pad] from DTLN `model_1.onnx` (ONNX gate order i, o, f, c).
The sigmoid/tanh/cell update stays on the CPU for now (bench/npu `lstm` subcommand).

  python lstm_gates.py export  MODEL_1_ONNX OUT_DIR   # W_cat as f32, little endian, row major
  python lstm_gates.py compile OUT_DIR                 # xclbin + insts for npu2
  python lstm_gates.py check   OUT_DIR                 # run once through pyxrt and compare with numpy
Run with the IRON venv (docs/npu-rust.md).
"""
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

M, K, IN, HID = 512, 448, 257, 128   # 4*HID gates; K = IN + HID + 1 (bias) padded to a multiple of 64
TILE_M = 16                          # rows per core call (16 x 448 bf16 = 14 KiB per A buffer)


# ---- minimal ONNX reader (stdlib protobuf walk, no `onnx` package) ----
def _fields(b):
    i = 0
    while i < len(b):
        k = s = 0
        while True:
            c = b[i]; i += 1; k |= (c & 0x7F) << s; s += 7
            if c < 0x80:
                break
        f, w = k >> 3, k & 7
        if w == 0:
            v = s = 0
            while True:
                c = b[i]; i += 1; v |= (c & 0x7F) << s; s += 7
                if c < 0x80:
                    break
            yield f, w, v
        elif w == 1:
            yield f, w, b[i:i + 8]; i += 8
        elif w == 5:
            yield f, w, b[i:i + 4]; i += 4
        elif w == 2:
            n = s = 0
            while True:
                c = b[i]; i += 1; n |= (c & 0x7F) << s; s += 7
                if c < 0x80:
                    break
            yield f, w, b[i:i + n]; i += n
        else:
            raise ValueError(w)


def _tensor(t):
    dims, name, raw, floats, dtype = [], None, None, [], None
    for f, w, v in _fields(t):
        if f == 1:
            if w == 2:  # packed dims
                for _, _, d in _fields_packed(v):
                    dims.append(d)
            else:
                dims.append(v)
        elif f == 2:
            dtype = v
        elif f == 8:
            name = v.decode()
        elif f == 9:
            raw = v
        elif f == 4 and w == 2:
            floats = np.frombuffer(v, "<f4")
    if dtype != 1:  # not float32 (e.g. int64 shape constants): not needed here
        return name, None
    arr = np.frombuffer(raw, "<f4") if raw is not None else np.asarray(floats, "<f4")
    return name, arr.reshape(dims)


def _fields_packed(b):
    i = 0
    while i < len(b):
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 0x7F) << s; s += 7
            if c < 0x80:
                break
        yield 0, 0, v


def first_lstm(path):
    model = Path(path).read_bytes()
    graph = next(v for f, w, v in _fields(model) if f == 7)
    inits, consts, lstms = {}, {}, []
    for f, w, v in _fields(graph):
        if f == 5:
            n, a = _tensor(v)
            inits[n] = a
        elif f == 1:
            ins, outs, op = [], [], None
            attrs = []
            for nf, nw, nv in _fields(v):
                if nf == 1:
                    ins.append(nv.decode())
                elif nf == 2:
                    outs.append(nv.decode())
                elif nf == 4:
                    op = nv.decode()
                elif nf == 5:
                    attrs.append(nv)
            if op == "LSTM":
                lstms.append(ins)
            if op == "Constant":
                for a in attrs:
                    for af, aw, av in _fields(a):
                        if af == 5:  # attribute.t
                            consts[outs[0]] = _tensor(av)[1]
    tensors = {**consts, **inits}
    x, w, r, b = lstms[0][:4]
    return tensors[w][0], tensors[r][0], tensors[b][0]


def export(onnx_path, out):
    W, R, B = first_lstm(onnx_path)
    assert W.shape == (M, IN) and R.shape == (M, HID) and B.shape == (2 * M,), (W.shape, R.shape, B.shape)
    cat = np.zeros((M, K), np.float32)
    cat[:, :IN] = W
    cat[:, IN:IN + HID] = R
    cat[:, IN + HID] = B[:M] + B[M:]
    Path(out).mkdir(parents=True, exist_ok=True)
    cat.astype("<f4").tofile(Path(out) / "lstm1_wcat_f32.bin")
    print(f"W {W.shape} R {R.shape} B {B.shape} -> {out}/lstm1_wcat_f32.bin ({cat.nbytes} B)")


def design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker, kernels

    @iron.jit
    def lstm_gates(A: In, Bv: In, C: Out, *, M: CompileTime[int], K: CompileTime[int], m: CompileTime[int]):
        n_tiles = M // m
        mv = kernels.mv(dim_m=m, dim_k=K, input_dtype=bfloat16, output_dtype=bfloat16, vectorized=True)
        a_fifo = ObjectFifo(np.ndarray[(m * K,), np.dtype[bfloat16]], name="memA")
        b_fifo = ObjectFifo(np.ndarray[(K,), np.dtype[bfloat16]], name="vecB")
        c_fifo = ObjectFifo(np.ndarray[(m,), np.dtype[bfloat16]], name="outC")

        def core_fn(of_a, of_b, of_c, k_mv):
            a = of_a.acquire(1)
            b = of_b.acquire(1)
            c = of_c.acquire(1)
            k_mv(m, 0, a, b, c)  # (rows, row_offset, A, b, c)
            of_a.release(1)
            of_b.release(1)
            of_c.release(1)

        worker = Worker(core_fn, [a_fifo.cons(), b_fifo.cons(), c_fifo.prod(), mv])
        b_tap = TensorAccessPattern.full((1, K)).repeat(n_tiles)

        def sequence(a_in, b_in, c_out, a_h, b_h, c_h):
            b_h.fill(b_in, b_tap)
            a_h.fill(a_in)
            c_h.drain(c_out, wait=True)

        rt = Runtime(
            sequence,
            [np.ndarray[(M, K), np.dtype[bfloat16]], np.ndarray[(1, K), np.dtype[bfloat16]],
             np.ndarray[(1, M), np.dtype[bfloat16]], a_fifo.prod(), b_fifo.prod(), c_fifo.cons()],
        )
        return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()

    return lstm_gates


def compile_(out):
    import aie.iron as iron
    from aie.iron.device import NPU2
    iron.set_current_device(NPU2())
    out = Path(out)
    design().specialize(M=M, K=K, m=TILE_M).compile(
        xclbin_path=str(out / "lstm_gates.xclbin"), inst_path=str(out / "lstm_gates_insts.bin"))
    print("compiled ->", out)


def check(out):
    import aie.iron as iron
    cat = np.fromfile(Path(out) / "lstm1_wcat_f32.bin", "<f4").reshape(M, K)
    rng = np.random.default_rng(0)
    z = np.zeros(K, np.float32)
    z[:IN] = np.abs(rng.normal(0, 1, IN))
    z[IN:IN + HID] = rng.uniform(-1, 1, HID)
    z[IN + HID] = 1.0
    a = iron.tensor(cat.astype(bfloat16).reshape(-1), dtype=bfloat16, device="npu")
    b = iron.tensor(z.astype(bfloat16), dtype=bfloat16, device="npu")
    c = iron.zeros(M, dtype=bfloat16, device="npu")
    design()(a, b, c, M=M, K=K, m=TILE_M)
    got = c.numpy().astype(np.float32)
    ref = cat @ z
    ref_bf = cat.astype(bfloat16).astype(np.float32) @ z.astype(bfloat16).astype(np.float32)
    print(f"max |npu - f32 ref| {np.abs(got - ref).max():.4f}; max |npu - bf16-input ref| {np.abs(got - ref_bf).max():.4f};"
          f" ref range [{ref.min():.2f}, {ref.max():.2f}]")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"export": lambda: export(sys.argv[2], sys.argv[3]),
     "compile": lambda: compile_(sys.argv[2]),
     "check": lambda: check(sys.argv[2])}[cmd]()
