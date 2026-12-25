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

## Train in Google Colab

Use the included [Google Colab training notebook](notebooks/train_anthony_ai_colab.ipynb). It runs Python and PyTorch in a temporary cloud runtime, so you do not need to install development tools on your laptop. Because this repository is private, download its ZIP from GitHub while signed in, then upload that ZIP when the notebook asks. Upload your own permitted UTF-8 `train.txt` corpus when prompted.

The notebook installs the project's requirements in the Colab runtime, runs `python training/train.py`, and offers the checkpoint for download. Download the checkpoint before the temporary runtime ends. Free cloud runtimes have changing limits and may disconnect; they are not guaranteed to be available.

The included config is intentionally small for a first code test. The training script can also be run from the repository root with `python training/train.py`; the evaluation script accepts `--checkpoint` and can be run with `python training/evaluate.py --checkpoint checkpoints/anthony_ai.pt`. A byte-level tokenizer is simple and multilingual-friendly, but inefficient compared with a learned subword tokenizer. Training a genuinely useful general assistant requires a much larger model, a large carefully curated corpus, instruction tuning, safety evaluation, and substantial compute.

## Current status

Research prototype only. There is no web backend or Render deployment yet. The model must be trained and hosted on compute capable of inference before a public chat website can use it.
