"""Pack a trained GPT for the browser demo.

Each number is stored as int8 (1 byte instead of 4), with one scale per row.
Writes demo/model.bin and demo/model.json.

python export.py results/gpt
"""
import json
import sys
from pathlib import Path

import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent


def quantize(t):
    rows = t.reshape(t.shape[0], -1) if t.dim() > 1 else t.reshape(1, -1)
    scale = rows.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
    return torch.round(rows / scale).to(torch.int8), scale


def main(folder, out=ROOT / "demo"):
    folder = Path(folder)
    ckpt = torch.load(folder / "model.pt", map_location="cpu")
    tensors, blob = [], b""
    rounded = {}
    for name, t in ckpt["state"].items():
        q, scale = quantize(t.float())
        tensors.append({"name": name, "shape": list(t.shape), "rows": q.shape[0]})
        blob += scale.numpy().astype("<f4").tobytes() + q.numpy().tobytes()
        blob += b"\0" * (-len(blob) % 4)  # keep the next scales aligned
        rounded[name] = (q * scale).reshape(t.shape)
    out.mkdir(exist_ok=True)
    (out / "model.bin").write_bytes(blob)

    # A known answer, so the JavaScript version can be checked against PyTorch.
    model = GPT(GPTConfig(**ckpt["config"])).eval()
    model.load_state_dict(rounded)
    n = min(40, model.block_size)
    ids = [(i * 7 + 3) % ckpt["config"]["vocab_size"] for i in range(n)]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1].tolist()
    summary = json.loads((folder / "summary.json").read_text())
    (out / "model.json").write_text(json.dumps({
        "config": ckpt["config"], "chars": ckpt["chars"], "tensors": tensors,
        "parameters": summary["parameters"], "val_loss": summary["best_val_loss"],
        "check": {"ids": ids, "logits": logits},
    }, ensure_ascii=False), encoding="utf-8")
    print(f"demo/model.bin: {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "gpt")
