"""Export the Kronos weights to ONNX graphs used by ``lite_engine.py``.

Run once on a machine with PyTorch installed::

    python scripts/export_lite.py

It writes ``lite/enc.onnx``, ``lite/dec.onnx``, ``lite/s1.onnx`` and
``lite/s2.onnx`` (about 34 MB in total).  The server then needs only
onnxruntime + numpy + pandas, which is what lets it run in 512 MB.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("KRONOS_SRC", str(ROOT / "Kronos")))

from model import Kronos, KronosTokenizer  # noqa: E402

# Defaults export Kronos-mini; the env vars let the same script build a second
# engine (e.g. Kronos-small) into its own directory for a side-by-side test.
OUT = Path(os.environ.get("LITE_OUT", str(ROOT / "lite")))
OUT.mkdir(exist_ok=True)

MODEL_REPO = os.environ.get("LITE_MODEL_REPO", "NeoQuasar/Kronos-mini")
TOKENIZER_REPO = os.environ.get("LITE_TOKENIZER_REPO", "NeoQuasar/Kronos-Tokenizer-2k")
TRACE_LEN = 48


class S1(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pre, post, stamp):
        return self.model.decode_s1(pre, post, stamp)


class S2(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context, s1_ids):
        return self.model.decode_s2(context, s1_ids)


class Encode(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def forward(self, x):
        first, second = self.tokenizer.encode(x, half=True)
        return first, second


class Decode(torch.nn.Module):
    """Decoder half of ``KronosTokenizer.decode``: bits -> OHLCV."""

    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def forward(self, bits):
        z = self.tokenizer.post_quant_embed(bits)
        for layer in self.tokenizer.decoder:
            z = layer(z)
        return self.tokenizer.head(z)


def export(module, args, path, input_names, output_names, dynamic):
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic,
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_REPO).eval()
    model = Kronos.from_pretrained(MODEL_REPO).eval()
    d_model = model.d_model
    dim = TRACE_LEN

    export(
        Encode(tokenizer),
        (torch.zeros(1, dim, 6),),
        OUT / "enc.onnx",
        ["x"],
        ["i1", "i2"],
        {"x": {0: "B", 1: "L"}, "i1": {0: "B", 1: "L"}, "i2": {0: "B", 1: "L"}},
    )

    export(
        S1(model),
        (
            torch.zeros(1, dim, dtype=torch.long),
            torch.zeros(1, dim, dtype=torch.long),
            torch.zeros(1, dim, 5),
        ),
        OUT / "s1.onnx",
        ["pre", "post", "stamp"],
        ["logits", "ctx"],
        {
            "pre": {0: "B", 1: "L"},
            "post": {0: "B", 1: "L"},
            "stamp": {0: "B", 1: "L"},
            "logits": {0: "B", 1: "L"},
            "ctx": {0: "B", 1: "L"},
        },
    )

    # s2 is called with one freshly sampled token per sequence.
    export(
        S2(model),
        (torch.zeros(1, dim, d_model), torch.zeros(1, 1, dtype=torch.long)),
        OUT / "s2.onnx",
        ["ctx", "s1"],
        ["logits"],
        {"ctx": {0: "B", 1: "L"}, "s1": {0: "B", 1: "S1L"}, "logits": {0: "B", 1: "S1L"}},
    )

    export(
        Decode(tokenizer),
        (torch.zeros(1, dim, 20),),
        OUT / "dec.onnx",
        ["bits"],
        ["z"],
        {"bits": {0: "B", 1: "L"}, "z": {0: "B", 1: "L"}},
    )


if __name__ == "__main__":
    main()
