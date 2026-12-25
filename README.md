# Anthony AI

Anthony AI is an independent language-model research project. Its first milestone is a decoder-only Transformer initialized with random weights and trained from a text corpus. It does **not** call OpenAI, Gemini, Claude, or any hosted AI API.

## Reality check

This starter model is a small educational baseline, not a ChatGPT-equivalent system. It will initially produce poor text. Capability depends on the size, quality, diversity, and licensing of the training corpus, compute, and careful evaluation. It cannot answer every question reliably.

## Project layout

- `ai_engine/model.py`: causal Transformer architecture.
- `ai_engine/tokenizer.py`: reversible UTF-8 byte tokenizer (258 token IDs).
- `ai_engine/generate.py`: autoregressive text generation.
- `training/train.py`: training loop from random initialization.
- `training/evaluate.py`: checkpoint smoke test.
- `training/config.json`: small starter configuration.
- `data/`: put your permitted plain-text training corpus here.

## Train in a cloud notebook

1. Open this repository in a cloud notebook environment with Python and PyTorch.
2. Clone the repository there.
3. Add a UTF-8 corpus at `data/train.txt`. Use only data you own or are licensed to use.
4. Install dependencies with `pip install -r requirements.txt`.
5. Run `python -m training.train --data data/train.txt`.
6. Test with `python -m training.evaluate --checkpoint checkpoints/anthony_ai.pt`.
7. Keep the resulting checkpoint in private model storage or an artifact store; do not commit large weight files to normal Git history.

The included config is intentionally small for a first code test. A byte-level tokenizer is simple and multilingual-friendly, but inefficient compared with a learned subword tokenizer. Training a genuinely useful general assistant requires a much larger model, a large carefully curated corpus, instruction tuning, safety evaluation, and substantial compute.

## Current status

Research prototype only. There is no web backend or Render deployment yet. The model must be trained and hosted on compute capable of inference before a public chat website can use it.
