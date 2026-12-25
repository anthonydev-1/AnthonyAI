"""Text generation helpers for a trained Anthony AI checkpoint."""
import torch
from .tokenizer import encode, decode, EOS

def generate(model, prompt: str, max_new_tokens: int = 300, temperature: float = 0.8,
             top_k: int = 40, device: str = "cpu") -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if max_new_tokens < 1:
        return ""
    model.eval()
    prompt_ids = encode(prompt, add_bos=True)
    x = torch.tensor([prompt_ids[-model.cfg.block_size:]], dtype=torch.long, device=device)
    generated = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(x)
            logits = logits[:, -1, :] / temperature
            if top_k and top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == EOS:
                break
            generated.append(next_id)
            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            x = torch.cat((x, next_tensor), dim=1)
            if x.size(1) > model.cfg.block_size:
                x = x[:, -model.cfg.block_size:]
    return decode(generated)
