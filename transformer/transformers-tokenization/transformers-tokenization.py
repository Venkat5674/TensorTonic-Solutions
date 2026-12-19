class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token,
        ]
        self.word_to_id = {token: idx for idx, token in enumerate(special_tokens)}
        self.id_to_word = {idx: token for idx, token in enumerate(special_tokens)}

        unique_words = set()
        for text in texts:
            unique_words.update(text.lower().split())

        next_id = len(special_tokens)
        for word in sorted(unique_words):
            if word not in self.word_to_id:
                self.word_to_id[word] = next_id
                self.id_to_word[next_id] = word
                next_id += 1

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        unk_id = self.word_to_id.get(self.unk_token, 1)
        return [self.word_to_id.get(word, unk_id) for word in text.lower().split()]

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        return " ".join(self.id_to_word.get(idx, self.unk_token) for idx in ids)