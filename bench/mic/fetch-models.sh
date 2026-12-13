#!/bin/sh
# Fetch the ONNX models used by bench/mic into data/models (git-ignored) and check their hashes.
# Pinned to the upstream commits the numbers were measured with. ~5.3 MB, plus ~63 MB for the 48 kHz DFN family (2026-12-13).
set -eu
cd "$(dirname "$0")"
D=data/models
mkdir -p "$D/gtcrn" "$D/dtln" "$D/dnsmos" "$D/dfn3" "$D/dpdfnet" "$D/opennc"
get() { curl -fsSL -o "$D/$1" "$2"; }
G=https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73
T=https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc
M=https://raw.githubusercontent.com/microsoft/DNS-Challenge/785ab12275d5cf9341c5e946b0eee9f8825ece3b
get gtcrn/gtcrn.onnx         $G/stream/onnx_models/gtcrn.onnx         # MIT
get gtcrn/gtcrn_simple.onnx  $G/stream/onnx_models/gtcrn_simple.onnx  # MIT
get dtln/model_1.onnx        $T/pretrained_model/model_1.onnx         # MIT
get dtln/model_2.onnx        $T/pretrained_model/model_2.onnx         # MIT
get dnsmos/sig_bak_ovr.onnx  $M/DNSMOS/DNSMOS/sig_bak_ovr.onnx        # CC-BY-4.0
get dnsmos/model_v8.onnx     $M/DNSMOS/DNSMOS/model_v8.onnx           # CC-BY-4.0
F=https://github.com/Rikorose/DeepFilterNet/raw/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b
H=https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964
get dfn3/DeepFilterNet3_onnx.tar.gz  $F/models/DeepFilterNet3_onnx.tar.gz   # MIT OR Apache-2.0
get dpdfnet/dpdfnet2_48khz_hr.onnx   $H/onnx/dpdfnet2_48khz_hr.onnx         # Apache-2.0
get dpdfnet/dpdfnet8_48khz_hr.onnx   $H/onnx/dpdfnet8_48khz_hr.onnx         # Apache-2.0
get opennc/opennc-v1-stream.zip      https://github.com/MAkcanca/OpenNC/releases/download/v1/opennc-v1-stream.zip  # Apache-2.0
cd "$D" && sha256sum -c <<'SUMS'
f648b02f2d7ff96ebcb0eec2219688a08ed12fe7e3d50f248605a90eba8cad17  gtcrn/gtcrn.onnx
b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87  gtcrn/gtcrn_simple.onnx
22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3  dtln/model_1.onnx
e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639  dtln/model_2.onnx
269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd  dnsmos/sig_bak_ovr.onnx
9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91  dnsmos/model_v8.onnx
c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616  dfn3/DeepFilterNet3_onnx.tar.gz
7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b  dpdfnet/dpdfnet2_48khz_hr.onnx
7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631  dpdfnet/dpdfnet8_48khz_hr.onnx
939d6cf1c4b7c50dedb0efd639748d027775e85d90178ed67a24c44daf78dd11  opennc/opennc-v1-stream.zip
SUMS
(cd dfn3 && tar xzf DeepFilterNet3_onnx.tar.gz) && (cd opennc && unzip -oq opennc-v1-stream.zip)
