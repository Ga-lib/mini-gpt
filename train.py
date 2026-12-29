"""Train the bigram baseline or the GPT.

python train.py --model bigram
python train.py --model gpt
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from model import GPT, Bigram, GPTConfig, generate, loss_from
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent


def split(text, chunks=100):
    """Every 10th chunk is for validation, so both parts contain every book."""
    size = -(-len(text) // chunks)
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    train = "".join(p for i, p in enumerate(pieces) if i % 10 != 9)
    val = "".join(p for i, p in enumerate(pieces) if i % 10 == 9)
    return train, val


def get_batch(data, block_size, batch_size, device):
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])  # x moved by one
    return x.to(device), y.to(device)


@torch.no_grad()
def val_loss(model, data, block_size, batch_size, device):
    """Average loss over the whole validation text, so the number does not jump around."""
    model.eval()
    n = (len(data) - 1) // block_size
    x = data[:n * block_size].view(n, block_size)
    y = data[1:n * block_size + 1].view(n, block_size)
    total = 0.0
    for i in range(0, n, batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        total += loss_from(model(xb), yb).item() * len(xb)
    model.train()
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["bigram", "gpt"], default="gpt")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--name", help="name of the results folder")
    args = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = (ROOT / "data" / "input.txt").read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    train_data, val_data = (torch.tensor(tok.encode(t)) for t in split(text))

    if args.model == "bigram":
        model, config = Bigram(tok.vocab_size), {"vocab_size": tok.vocab_size}
    else:
        cfg = GPTConfig(tok.vocab_size, args.block_size, args.n_layer, args.n_head,
                        args.n_embd, args.dropout)
        model, config = GPT(cfg), asdict(cfg)
    model.to(device)
    params = sum(t.numel() for t in model.parameters())
    print(f"{args.model}: {params:,} parameters on {device}", flush=True)

    out = ROOT / "results" / (args.name or args.model)
    out.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best, best_step, log, running = float("inf"), 0, [], []
    start = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            val = val_loss(model, val_data, args.block_size, args.batch_size, device)
            train = sum(running) / len(running) if running else None
            running = []
            log.append([step, "" if train is None else round(train, 4), round(val, 4), round(time.time() - start)])
            print(f"step {step:5d}  train {log[-1][1]}  val {val:.4f}  {log[-1][3]}s", flush=True)
            if val < best:  # keep the best model, not the last one
                best, best_step = val, step
                torch.save({"kind": args.model, "config": config, "chars": tok.chars,
                            "state": model.state_dict()}, out / "model.pt")
        if step == args.steps:
            break
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(xb)
        loss = loss_from(logits.float(), yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running.append(loss.item())
    seconds = round(time.time() - start)

    model.load_state_dict(torch.load(out / "model.pt", map_location=device)["state"])
    first = torch.tensor([tok.encode("\n")], device=device)
    samples = [tok.decode(generate(model, first, 400)[0].tolist()).strip() for _ in range(3)]
    (out / "samples.txt").write_text("\n\n--- next sample ---\n\n".join(samples) + "\n", encoding="utf-8")
    with open(out / "loss.csv", "w", newline="") as f:
        csv.writer(f).writerows([["step", "train_loss", "val_loss", "seconds"], *log])
    (out / "summary.json").write_text(json.dumps({
        "model": args.model, "parameters": params, "config": config,
        "best_val_loss": round(best, 4), "best_step": best_step,
        "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.lr,
        "training_seconds": seconds,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }, indent=2) + "\n")
    print(f"best val loss {best:.4f} at step {best_step}, {seconds}s\n\n{samples[0]}")


if __name__ == "__main__":
    main()
