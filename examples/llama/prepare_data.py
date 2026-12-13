"""Downloads TinyStories (validation split, 22 MB), trains a 1024-token BPE on it and writes the token ids.

    pip install tokenizers safetensors numpy
    python examples/llama/prepare_data.py            # -> runs/llama/{tokenizer.json,tokens.safetensors}
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
END = "<|endoftext|>"  # between stories in the source file: id 0

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/llama")
out.mkdir(parents=True, exist_ok=True)
text_file = out / "tinystories.txt"
if not text_file.exists():
    urllib.request.urlretrieve(URL, text_file)
text = text_file.read_text(encoding="utf-8")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(
    text.split(END),
    trainers.BpeTrainer(
        vocab_size=1024, special_tokens=[END], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    ),
)
tok.save(str(out / "tokenizer.json"))

stories = [s.strip() for s in text.split(END) if s.strip()]
ids = np.concatenate([[0, *e.ids] for e in tok.encode_batch(stories)]).astype(np.int32)
n_val = len(ids) // 20
save_file({"train": ids[:-n_val], "val": ids[-n_val:]}, out / "tokens.safetensors")
print(f"{len(ids) - n_val} train and {n_val} validation tokens, vocabulary {tok.get_vocab_size()}")
