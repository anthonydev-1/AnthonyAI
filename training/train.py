"""Train AnthonyTransformer from random initialization on a plain-text corpus.
Run in a cloud notebook with a GPU where possible. This is a small research baseline,
not a route to ChatGPT-level capability without a very large, carefully licensed corpus.
"""
import argparse, json, math, random
from pathlib import Path
import torch
from ai_engine.model import AnthonyTransformer, ModelConfig
from ai_engine.tokenizer import encode, VOCAB_SIZE

def load_tokens(path):
    text = Path(path).read_text(encoding="utf-8")
    ids = torch.tensor(encode(text), dtype=torch.long)
    if len(ids) < 100: raise ValueError("Training corpus is too small. Add substantially more clean text to the corpus.")
    return ids

def get_batch(data, batch_size, block_size, device):
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in starts]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in starts]).to(device)
    return x, y

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training/config.json")
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out", default="checkpoints/anthony_ai.pt")
    args = p.parse_args()
    cfg_data = json.loads(Path(args.config).read_text())
    cfg = ModelConfig(vocab_size=VOCAB_SIZE, **cfg_data["model"])
    train_cfg = cfg_data["training"]
    random.seed(train_cfg["seed"]); torch.manual_seed(train_cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = load_tokens(args.data)
    split = int(0.9 * len(tokens)); train_data, val_data = tokens[:split], tokens[split:]
    model = AnthonyTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"])
    best_val = math.inf
    for step in range(train_cfg["max_steps"]):
        model.train()
        xb, yb = get_batch(train_data, train_cfg["batch_size"], cfg.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % train_cfg["eval_interval"] == 0 or step == train_cfg["max_steps"] - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, train_cfg["batch_size"], cfg.block_size, device)
                _, val_loss = model(vx, vy)
            print(f"step {step}: train_loss={loss.item():.4f} val_loss={val_loss.item():.4f}")
            if val_loss.item() < best_val:
                best_val = val_loss.item(); Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "model_config": cfg.__dict__, "step": step, "val_loss": best_val}, args.out)
    print(f"Best checkpoint saved to {args.out}; validation loss={best_val:.4f}")

if __name__ == "__main__": main()
