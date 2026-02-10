import torch
import torch.nn as nn

class LSTMTokenModel(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hidden_dim: int = 512, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(input_size = emb_dim, hidden_size = hidden_dim, num_layers = n_layers, batch_first = True, dropout = dropout if n_layers > 1 else 0.)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x, state = None):
        e = self.emb(x)
        o, state = self.lstm(e, state)
        logits = self.fc(o)
        return logits, state
    