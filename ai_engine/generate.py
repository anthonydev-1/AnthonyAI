"""Text generation helpers for a trained Anthony AI checkpoint."""
import torch
from .tokenizer import encode, decode, BOS, EOS

def generate(model, prompt: str, max_new_tokens: int = 300, temperature: float = 0.8, top_k: int = 40, device: str = "cpu") -> str:
    if temperature <= 0: raise ValueError("temperature must be greater than zero")
    model.eval()
    ids = encode(prompt, add_bos=True)
    x = torch.tensor([ids[-model.cfg.block_size:]], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(x)
            logits = logits[:, -1, :] / temperature
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            if next_id.item() == EOS: break
            x = torch.cat((x, next_id), dim=1)
    return decode(x[0].tolist()[len(ids):].__add__([]))
