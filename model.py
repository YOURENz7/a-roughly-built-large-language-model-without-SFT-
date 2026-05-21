# -*- coding: utf-8 -*-
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False


class CharTokenizer:
    # === [PYTORCH REWRITE: TOKENIZER SUPPORT] ===
    # [EQUIVALENT TO NUMPY: 原来的 CharTokenizer]
    def __init__(self, text: str):
        vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(vocab)
        self.model_name = "char"

    def encode(self, text: str):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def export_metadata(self):
        vocab_text = "".join(self.itos[i] for i in range(self.vocab_size))
        return {
            "tokenizer_type": "char",
            "tokenizer_model_name": "",
            "vocab_text": vocab_text,
        }

    @staticmethod
    def from_metadata(metadata):
        vocab_text = metadata.get("vocab_text", "")
        return CharTokenizer(vocab_text)


class BpeTokenizer:
    # === [PYTORCH REWRITE: TOKENIZER SUPPORT] ===
    # [EQUIVALENT TO NUMPY: 原来的 BpeTokenizer]
    def __init__(self, model_name: str = "gpt2"):
        if not TIKTOKEN_AVAILABLE:
            raise ImportError("tiktoken is not installed. Please install it with: pip install tiktoken")
        self.model_name = model_name
        self.encoder = tiktoken.get_encoding(model_name)
        self.vocab_size = self.encoder.n_vocab

    def encode(self, text: str):
        return self.encoder.encode(text)

    def decode(self, ids):
        return self.encoder.decode(list(int(i) for i in ids))

    def export_metadata(self):
        return {
            "tokenizer_type": "bpe",
            "tokenizer_model_name": self.model_name,
            "vocab_text": "",
        }

    @staticmethod
    def from_metadata(metadata):
        return BpeTokenizer(model_name=metadata.get("tokenizer_model_name", "gpt2"))


def build_context_dataset(token_ids, context_size):
    # === [PYTORCH REWRITE: DATASET BUILDING] ===
    # [EQUIVALENT TO NUMPY: 原来的 build_context_dataset]
    xs, ys = [], []
    for i in range(context_size, len(token_ids)):
        xs.append(token_ids[i - context_size : i])
        ys.append(token_ids[i])
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


def create_tokenizer(text: str, tokenizer_type: str = "char", tokenizer_model_name: str = "gpt2"):
    if tokenizer_type == "bpe":
        return BpeTokenizer(model_name=tokenizer_model_name)
    return CharTokenizer(text)


def create_tokenizer_from_metadata(metadata):
    if metadata.get("tokenizer_type", "char") == "bpe":
        return BpeTokenizer.from_metadata(metadata)
    return CharTokenizer.from_metadata(metadata)


def random_train_val_split(x, y, val_ratio=0.2, seed=42):
    # === [PYTORCH REWRITE: RANDOM SPLIT FOR FAIRER EVAL] ===
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(x.size(0), generator=generator)
    split_idx = max(1, int(x.size(0) * (1.0 - val_ratio)))
    split_idx = min(split_idx, x.size(0) - 1)
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def apply_temperature_and_topk(logits, temperature=1.0, top_k=None):
    # === [PYTORCH REWRITE: GENERATION STRATEGY] ===
    # [EQUIVALENT TO NUMPY: 原来的 apply_temperature_and_topk]
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = logits / temperature
    if top_k is not None:
        top_k = max(1, min(int(top_k), logits.size(-1)))
        values, _ = torch.topk(logits, top_k)
        cutoff = values[..., -1, None]
        logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
    return logits


class CausalSelfAttention(nn.Module):
    # === [PYTORCH REWRITE: ATTENTION MODULE] ===
    # [EQUIVALENT TO NUMPY: q/k/v + causal mask + attention output projection]
    def __init__(self, n_embd, n_head, dropout_p):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout_p)
        self.resid_dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if hasattr(F, "scaled_dot_product_attention"):
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            attn_out = attn @ v

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_embd)
        return self.resid_dropout(self.out_proj(attn_out))


class FeedForward(nn.Module):
    # === [PYTORCH REWRITE: FEED-FORWARD NETWORK] ===
    # [EQUIVALENT TO NUMPY: 原来的 W1/b1 -> activation -> W2/b2]
    def __init__(self, n_embd, hidden_size, dropout_p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, n_embd),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    # === [PYTORCH REWRITE: TRANSFORMER BLOCK] ===
    # [EQUIVALENT TO NUMPY: LayerNorm + Attention + Residual + FFN + Residual]
    def __init__(self, n_embd, n_head, hidden_size, dropout_p):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout_p)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, hidden_size, dropout_p)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MultiLayerMultiHeadTransformer(nn.Module):
    # === [PYTORCH REWRITE: MAIN LANGUAGE MODEL] ===
    # [EQUIVALENT TO NUMPY: MultiLayerMultiHeadTransformer 主模型]
    def __init__(
        self,
        vocab_size: int,
        context_size: int,
        n_embd: int,
        hidden_size: int,
        n_head: int = 4,
        n_layer: int = 4,
        dropout_p: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_size = context_size
        self.n_embd = n_embd
        self.hidden_size = hidden_size
        self.n_head = n_head
        self.n_layer = n_layer
        self.dropout_p = dropout_p

        # [EQUIVALENT TO NUMPY: C / P embeddings]
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(context_size, n_embd)
        self.dropout = nn.Dropout(dropout_p)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, hidden_size, dropout_p) for _ in range(n_layer)]
        )
        self.final_ln = nn.LayerNorm(n_embd)

        # [EQUIVALENT TO NUMPY: output Wo / bo]
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        bsz, seq_len = idx.shape
        if seq_len > self.context_size:
            raise ValueError(f"sequence length {seq_len} exceeds context_size {self.context_size}")

        positions = torch.arange(0, seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_ln(x)
        logits = self.lm_head(x[:, -1, :]) + self.lm_bias

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def eval_loss(self, x, y):
        was_training = self.training
        self.eval()
        _, loss = self.forward(x, y)
        if was_training:
            self.train()
        return float(loss.item())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids,
        max_new_tokens: int,
        device,
        seed: int = 123,
        temperature: float = 1.0,
        top_k: int | None = None,
        mode: str = "sample",
    ):
        was_training = self.training
        self.eval()

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        for _ in range(max_new_tokens):
            context = ids[:, -self.context_size :]
            logits, _ = self.forward(context)
            logits = apply_temperature_and_topk(logits, temperature=temperature, top_k=top_k)
            if mode == "greedy":
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            elif mode == "sample":
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            else:
                raise ValueError("mode must be either 'sample' or 'greedy'")
            ids = torch.cat([ids, next_id], dim=1)

        if was_training:
            self.train()
        return ids[0].tolist()

    def export_config(self):
        return {
            "vocab_size": self.vocab_size,
            "context_size": self.context_size,
            "n_embd": self.n_embd,
            "hidden_size": self.hidden_size,
            "n_head": self.n_head,
            "n_layer": self.n_layer,
            "dropout_p": self.dropout_p,
        }


def ensure_dir(path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
