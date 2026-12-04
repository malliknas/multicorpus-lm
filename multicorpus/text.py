"""Deterministic tokenization and JSON vocabulary storage."""
from collections import Counter
import json
from pathlib import Path
import re


def words(text):
    return re.findall(r"[\w]+(?:[+#.'-][\w]+)*|[^\w\s]", text.lower())


class Vocabulary:
    """ID zero denotes an unknown token; the model does not use padding."""

    def __init__(self, tokens):
        if (not isinstance(tokens, (list, tuple)) or len(tokens) < 2
                or any(not isinstance(token, str) or not token for token in tokens)
                or tokens[0] != "<unk>" or len(set(tokens)) != len(tokens)):
            raise ValueError("Vocabulary must contain unique nonempty strings, starting with <unk>.")
        self.tokens = list(tokens)
        self.lookup = {token: index for index, token in enumerate(tokens)}

    @classmethod
    def fit(cls, tokens, max_vocab=4000):
        if not isinstance(max_vocab, int) or max_vocab < 2:
            raise ValueError("max_vocab must be an integer of at least 2.")
        counts = Counter(tokens)
        ranked = sorted(counts, key=lambda token: (-counts[token], token))
        return cls(["<unk>"] + ranked[:max_vocab - 1])

    def encode(self, tokens):
        return [self.lookup.get(token, 0) for token in tokens]

    def save(self, path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
