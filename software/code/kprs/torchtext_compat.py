"""Minimal pure-Python torchtext.vocab.Vocab replacement.

scgpt's tokenizer imports `torchtext.vocab.Vocab`, but the compiled torchtext
extension is incompatible with some PyTorch builds (notably macOS CPU wheels).
This module shadows torchtext with the tiny subset scgpt actually uses.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import List, Optional

try:
    import torch  # noqa: F401  (used by FlashMHA base class)
except Exception:  # pragma: no cover - torch is installed in practice
    torch = None


class Vocab:
    """Mirror of torchtext.vocab.Vocab (interface used by scgpt)."""

    def __init__(self, vocab=None, min_freq: int = 1,
                 specials: Optional[List[str]] = None,
                 special_first: bool = True):
        self.min_freq = min_freq
        self._stoi: dict = {}
        self._itos: list = []
        self._default_index = -1
        self._pad_token = None
        self.vocab = vocab if isinstance(vocab, (dict, OrderedDict)) else None
        if vocab is None:
            self.vocab = OrderedDict()
        if isinstance(vocab, (dict, OrderedDict)):
            self._build_from_dict(vocab)
        elif vocab:
            self._build_from_iterator(vocab, specials, special_first)

    # -- builders ---------------------------------------------------------
    def _build_from_dict(self, vocab) -> None:
        for token, freq in vocab.items():
            if freq >= self.min_freq and token not in self._stoi:
                self.insert_token(token, len(self._itos))

    def _build_from_iterator(self, vocab, specials=None, special_first=True):
        counter = defaultdict(int)
        for token in vocab:
            counter[token] += 1
        if specials is not None:
            for tok in specials:
                counter.pop(tok, None)
        ordered = OrderedDict(sorted(counter.items(), key=lambda x: x[0]))
        ordered = OrderedDict(sorted(ordered.items(), key=lambda x: x[1],
                                     reverse=True))
        if specials is not None:
            if special_first:
                specials = specials[::-1]
            for symbol in specials:
                ordered[symbol] = self.min_freq
                ordered.move_to_end(symbol, last=not special_first)
        self.vocab = ordered
        for token, freq in ordered.items():
            if freq >= self.min_freq and token not in self._stoi:
                self.insert_token(token, len(self._itos))

    # -- interface used by scgpt ------------------------------------------
    def insert_token(self, token: str, index: int) -> None:
        if index > len(self._itos):
            raise ValueError("vocab indices must be consecutive")
        if index == len(self._itos):
            self._itos.append(token)
        else:
            self._itos[index] = token
        self._stoi[token] = index
        if self.vocab is not None:
            self.vocab[token] = self.min_freq

    def __getitem__(self, token: str) -> int:
        if token in self._stoi:
            return self._stoi[token]
        if self._default_index >= 0:
            return self._default_index
        raise KeyError(token)

    def __contains__(self, token) -> bool:
        return token in self._stoi

    def __len__(self) -> int:
        return len(self._itos)

    def get_stoi(self) -> dict:
        return dict(self._stoi)

    def get_itos(self) -> list:
        return list(self._itos)

    def lookup_tokens(self, indices) -> List[str]:
        return [self._itos[i] for i in indices]

    def lookup_indices(self, tokens) -> List[int]:
        return [self[t] for t in tokens]

    def set_default_index(self, index: Optional[int]) -> None:
        self._default_index = -1 if index is None else index

    def get_default_index(self) -> int:
        return self._default_index

    @property
    def pad_token(self):
        return self._pad_token

    @pad_token.setter
    def pad_token(self, token: str) -> None:
        if token not in self:
            raise ValueError(f"{token} is not in the vocabulary.")
        self._pad_token = token

    @classmethod
    def from_dict(cls, ordered_dict, min_freq: int = 1):
        return cls(ordered_dict, min_freq=min_freq)


def vocab(ordered_dict, min_freq: int = 1, specials=None,
          special_first: bool = True) -> Vocab:
    """Factory mirroring torchtext.vocab.vocab()."""
    return Vocab(ordered_dict, min_freq=min_freq)


def install_torchtext_shim():
    """Register this module as torchtext and torchtext.vocab in sys.modules."""
    import sys
    import types
    mod = types.ModuleType("torchtext")
    mod.vocab = types.ModuleType("torchtext.vocab")
    mod.vocab.Vocab = Vocab
    mod.vocab.vocab = vocab
    mod.Vocab = Vocab
    sys.modules["torchtext"] = mod
    sys.modules["torchtext.vocab"] = mod.vocab
    return mod


# --------------------------------------------------------------------------
# Minimal flash_attn shim (macOS: no compiled flash-attn available)
# --------------------------------------------------------------------------
class FlashMHA(torch.nn.Module):
    """Pure-PyTorch drop-in for flash_attn.flash_attention.FlashMHA.

    Uses the same fused Wqkv parameter layout as flash-attn so that scGPT
    checkpoints trained with fast_transformer=True load without modification.
    """

    def __init__(self, embed_dim, num_heads, batch_first=True,
                 attention_dropout=0.0, **kwargs):
        super().__init__()
        import math

        import torch.nn as nn
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x, key_padding_mask=None):
        import torch
        B, L, D = x.shape
        H = self.num_heads
        hd = self.head_dim
        qkv = self.Wqkv(x)                       # (B, L, 3D)
        qkv = qkv.reshape(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            # flash-attn convention: 0 = padding
            mask = key_padding_mask[:, None, None, :]
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v                            # (B, H, L, hd)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.out_proj(out), None


def install_flash_attn_shim():
    """Register a pure-PyTorch flash_attn.flash_attention.FlashMHA shim."""
    import sys
    import types
    fa = types.ModuleType("flash_attn")
    fa_attention = types.ModuleType("flash_attn.flash_attention")
    fa_attention.FlashMHA = FlashMHA
    fa.flash_attention = fa_attention
    fa.FlashMHA = FlashMHA
    sys.modules["flash_attn"] = fa
    sys.modules["flash_attn.flash_attention"] = fa_attention
    return fa
