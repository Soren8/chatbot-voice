"""Export GigaAM Multilingual v2 to the streaming ONNX files ``src/gigaam.py`` reads.

Usage: ``python export_gigaam.py CHECKPOINT_DIR OUTPUT_DIR``. Runs in the
``gigaam-export`` image stage; needs ``requirements-export.txt``.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel


def main(checkpoint: str, output: str) -> None:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, device="cpu")
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        name = model.to_onnx(scratch, streaming=True, dynamic_context=True)
        source = Path(scratch)
        manifest = json.loads((source / "streaming.json").read_text())
        quantize_dynamic(
            source / manifest["step"]["file"],
            out / "encoder.int8.onnx",
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            extra_options={"MatMulConstBOnly": True},
        )
        shutil.copy(source / manifest["frontend"]["file"], out / "frontend.onnx")
        for part in ("decoder", "joint"):
            shutil.copy(source / f"{name}_e2e_{part}.onnx", out / f"{part}.onnx")
        shutil.copy(source / f"{name}_e2e_tokenizer.model", out / "tokenizer.model")
        states = {
            "frontend": [state["shape"] for state in manifest["frontend"]["states"]],
            "encoder": [state["shape"] for state in manifest["states"]],
        }
        (out / "states.json").write_text(json.dumps(states))


if __name__ == "__main__":
    main(*sys.argv[1:])
