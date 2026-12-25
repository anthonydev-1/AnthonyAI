"""Stable UTF-8 byte tokenizer; no external tokenizer package or learned vocab needed."""
BOS = 256
EOS = 257
VOCAB_SIZE = 258

def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    ids = list(text.encode("utf-8"))
    if add_bos: ids.insert(0, BOS)
    if add_eos: ids.append(EOS)
    return ids

def decode(ids: list[int]) -> str:
    data = bytes(i for i in ids if 0 <= i <= 255)
    return data.decode("utf-8", errors="replace")
