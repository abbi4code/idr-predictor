"""BiLSTM tagger for per-residue IDR prediction.

Architecture (CLAUDE.md §4.6):
    Input:    [B, L, 25]   per-residue feature matrix
    -> 2x bidirectional LSTM, hidden=128, dropout=0.3 between layers
    -> Linear(2*hidden, 1)
    Output:   [B, L]       one logit per residue (apply sigmoid externally)

Why BiLSTM:
- Reads the sequence in both directions so each residue's prediction uses
  context from the N-terminal AND C-terminal sides — protein structure is
  influenced by neighbours on both sides.
- Handles variable-length sequences naturally (we pad+mask in the loss).
- Trains in minutes on M4 with MPS.
- Easy to defend in viva: "a recurrent net that processes the sequence
  bidirectionally and outputs a disorder probability per residue."
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMTagger(nn.Module):
    """2-layer bidirectional LSTM with a linear head producing one logit/residue."""

    def __init__(
        self,
        input_dim: int = 25,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            # nn.LSTM only applies dropout between layers (not after the last
            # one), which is exactly what we want here.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim * 2, 1)  # *2 because bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, input_dim] -> logits: [B, L]"""
        h, _ = self.lstm(x)        # [B, L, 2*hidden]
        logits = self.head(h)      # [B, L, 1]
        return logits.squeeze(-1)  # [B, L]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
