#!/bin/sh
# Puts the int8 multilingual-e5-small model into the volume TEI serves from, once.
#
# Why a hand-built folder instead of `--model-id Xenova/multilingual-e5-small`:
#   - The services used to load Xenova's int8 file (onnx/model_quantized.onnx)
#     in-process. Serving the SAME file keeps every stored vector comparable,
#     so nothing has to be re-embedded.
#   - TEI's ONNX backend loads `onnx/model.onnx`. Pointed at the Xenova repo it
#     picks that repo's fp32 model.onnx, which measured about twice the RAM.
#   - config.json comes from intfloat (the original model): TEI needs a
#     BERT-style config it can parse; the weights are the same model.
#
# Revisions and sha256 checksums are pinned. A file already present with the
# right checksum is skipped, so every `up` after the first makes no network call.
set -eu

dir=/data/multilingual-e5-small-int8
mkdir -p "$dir/onnx"

fetch() {  # repo revision path-in-repo dest sha256
    dest="$dir/$4"
    if [ -f "$dest" ] && echo "$5  $dest" | sha256sum -c - >/dev/null 2>&1; then
        return
    fi
    echo "fetching $1 $3"
    curl -fsSL --retry 3 -o "$dest.part" "https://huggingface.co/$1/resolve/$2/$3"
    echo "$5  $dest.part" | sha256sum -c -
    mv "$dest.part" "$dest"
}

XENOVA=761b726dd34fb83930e26aab4e9ac3899aa1fa78
INTFLOAT=614241f622f53c4eeff9890bdc4f31cfecc418b3

fetch Xenova/multilingual-e5-small "$XENOVA" onnx/model_quantized.onnx onnx/model.onnx \
    f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193
fetch Xenova/multilingual-e5-small "$XENOVA" tokenizer.json tokenizer.json \
    0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39
fetch intfloat/multilingual-e5-small "$INTFLOAT" config.json config.json \
    69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959
fetch intfloat/multilingual-e5-small "$INTFLOAT" tokenizer_config.json tokenizer_config.json \
    a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b

echo "model ready in $dir"
