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
- `data/`: permitted plain-text training corpus.

## Train in Google Colab without downloading files to your laptop

Open the [training notebook in Google Colab](https://colab.research.google.com/github/anthonydev-1/AnthonyAI/blob/main/notebooks/train_anthony_ai_colab.ipynb). The notebook clones the project directly from GitHub into Google's temporary cloud runtime. Nothing needs to be downloaded or installed on your laptop.

Because this repository is private, add a GitHub personal access token as a Colab Secret named `GITHUB_TOKEN`. Give the token access only to this repository, with **Contents: read and write** permission. Never paste the token into a notebook cell or share it.

Create `data/train.txt` directly in GitHub using **Add file → Create new file**. Use text you own or have permission to use, and do not include private conversations or personal information. The notebook installs dependencies in Colab, trains the model, and saves the checkpoint back into the repository. Free Colab access has usage limits and may disconnect.

A byte-level tokenizer is simple and multilingual-friendly, but inefficient compared with a learned subword tokenizer. Training a genuinely useful general assistant requires a much larger model, a large carefully curated corpus, instruction tuning, safety evaluation, and substantial compute.

## Current status

Research prototype only. There is no web backend or Render deployment yet. The model must be trained and hosted on compute capable of inference before a public chat website can use it.
