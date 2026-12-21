import torch
import torch.nn as nn

class UniversalByteTokenizer:
    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    ACT_ID = 259
    VOCAB_SIZE = 260

    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        raw_bytes = list(text.encode("utf-8"))
        if add_special_tokens:
            return [self.BOS_ID] + raw_bytes + [self.EOS_ID]
        return raw_bytes

    def decode(self, token_ids: list) -> str:
        valid_bytes = [int(t) for t in token_ids if 0 <= int(t) < 256]
        return bytes(valid_bytes).decode("utf-8", errors="replace")

class LanguageCortexIO(nn.Module):
    def __init__(self, hidden_dim: int, vocab_size: int = UniversalByteTokenizer.VOCAB_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def embed_tokens(self, token_tensor: torch.Tensor) -> torch.Tensor:
        return self.token_emb(token_tensor)

    def decode_logits(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_state)
