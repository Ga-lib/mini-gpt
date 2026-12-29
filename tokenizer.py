"""Turns text into numbers and back. Every different character gets one number."""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.to_id = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.to_id[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)
