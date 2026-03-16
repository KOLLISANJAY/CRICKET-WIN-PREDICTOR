"""
model.py
Cricket Win Predictor — Deep Learning Model Architectures

Provides three sequence models:
  1. LSTMPredictor        — bidirectional LSTM with attention pooling
  2. GRUPredictor         — stacked GRU (lighter, faster)
  3. TransformerPredictor — multi-head self-attention encoder

All models share a common interface:
  - input  : (batch, seq_len, n_features)
  - output : (batch,) raw logit — pass through sigmoid for probability

Usage:
    from src.model import build_model
    model = build_model("lstm", n_features=13, seq_len=20)
"""

import math
import warnings

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. LSTM Predictor
# ---------------------------------------------------------------------------

class LSTMPredictor(nn.Module):
    """
    Bidirectional LSTM with attention-weighted pooling + MLP head.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int   = 128,
        num_layers: int   = 2,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)                           # (B, T, 2H)
        scores  = torch.softmax(self.attn(out), dim=1)  # (B, T, 1)
        ctx     = (scores * out).sum(dim=1)             # (B, 2H)
        return self.classifier(ctx).squeeze(-1)         # (B,)


# ---------------------------------------------------------------------------
# 2. GRU Predictor
# ---------------------------------------------------------------------------

class GRUPredictor(nn.Module):
    """
    Stacked GRU — cheaper than LSTM, nearly as accurate.
    Uses the last hidden state for classification.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int   = 128,
        num_layers: int   = 2,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h   = self.gru(x)          # h: (num_layers, B, H)
        last_h = h[-1]                # (B, H)
        return self.classifier(last_h).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# 3. Transformer Predictor
# ---------------------------------------------------------------------------

class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()

        # ✅ Fix 1: compute separate div terms for sin/cos columns so that
        #    odd d_model values never cause a shape mismatch.
        #    sin fills even indices (0,2,4,...), cos fills odd (1,3,5,...)
        sin_cols = torch.arange(0, d_model, 2)              # length = ceil(d_model/2)
        cos_cols = torch.arange(0, d_model - 1, 2)          # length = floor(d_model/2)

        pe[:, 0::2] = torch.sin(pos * torch.exp(sin_cols * (-math.log(10000.0) / d_model)))
        pe[:, 1::2] = torch.cos(pos * torch.exp(cos_cols * (-math.log(10000.0) / d_model)))

        self.register_buffer("pe", pe.unsqueeze(0))         # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerPredictor(nn.Module):
    """
    Transformer encoder: project → positional encoding → N encoder layers
    → mean-pool → classify.
    """

    def __init__(
        self,
        n_features: int,
        d_model:    int   = 64,
        nhead:      int   = 4,
        num_layers: int   = 2,
        dim_ff:     int   = 128,
        dropout:    float = 0.1,
    ):
        super().__init__()

        # ✅ Fix 2: replace assert with raise ValueError so the check cannot
        #    be silently skipped when Python runs with the -O optimise flag.
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            )

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = _PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_enc(self.input_proj(x))  # (B, T, d_model)
        x = self.encoder(x)                   # (B, T, d_model)
        x = x.mean(dim=1)                     # (B, d_model) — mean pool
        return self.classifier(x).squeeze(-1) # (B,)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY = {
    "lstm":        LSTMPredictor,
    "gru":         GRUPredictor,
    "transformer": TransformerPredictor,
}


def build_model(
    architecture: str,
    n_features:   int,
    seq_len:      int = 20,
    **kwargs,
) -> nn.Module:
    """
    Instantiate a model by name.

    Parameters
    ----------
    architecture : "lstm" | "gru" | "transformer"
    n_features   : number of input features per timestep
    seq_len      : kept for API compatibility — not used inside models
    **kwargs     : forwarded to the model constructor (hidden_dim, etc.)

    Returns
    -------
    nn.Module
    """
    arch = architecture.lower()
    if arch not in _REGISTRY:
        raise ValueError(
            f"Unknown architecture '{arch}'. Choose from {list(_REGISTRY)}"
        )

    # ✅ Fix 3: warn the caller if they pass a non-default seq_len, because
    #    the value is silently dropped — avoids hard-to-debug confusion.
    if seq_len != 20:
        warnings.warn(
            f"seq_len={seq_len} is ignored by all model architectures. "
            "It is only used externally for sequence generation in "
            "feature_engineering.build_sequences().",
            UserWarning,
            stacklevel=2,
        )

    return _REGISTRY[arch](n_features=n_features, **kwargs)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    B, T, F = 8, 20, 13
    x = torch.randn(B, T, F)

    for name in ["lstm", "gru", "transformer"]:
        m      = build_model(name, n_features=F, seq_len=T)
        out    = m(x)
        params = sum(p.numel() for p in m.parameters())
        assert out.shape == (B,), f"{name}: expected ({B},) got {out.shape}"
        print(f"{name:12s}  output={tuple(out.shape)}  params={params:,}  ✓")