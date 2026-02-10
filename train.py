import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from midi_events import Vocab
from tokendataset import TokenWindowDataset
from model_lstm import LSTMTokenModel



def train(token_dir, max_shift=100, seq_len=256, batch_size=16, emb_dim=256, hidden_dim=512, n_layers=2,
          dropout=0.1, lr=3e-4, steps=1000, log_every=50, num_workers=0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    vocab = Vocab()

    ds = TokenWindowDataset(token_dir, seq_len=seq_len)
    dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)

    model = LSTMTokenModel(vocab_size=vocab.size, emb_dim=emb_dim, hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    it = iter(dl)

    for step in range(1, steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)

        x = x.to(device)
        y = y.to(device)

        logits, _ = model(x)

        # CrossEntropyLoss
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0:
            print(f"step {step}/{steps} | loss={loss.item():.4f}")

    # Chat a fait la suite du code pour sauvegarder le modèle donc je sais pas ce que ça vaut...      

    ckpt = {
        "model_state": model.state_dict(),
        "vocab_max_shift": vocab.max_shift,
        "vocab_size": vocab.size,
        "config": {
            "seq_len": seq_len,
            "emb_dim": emb_dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "dropout": dropout,
        },
    }
    torch.save(ckpt, "lstm_tokens.pt")
    print("saved lstm_tokens.pt")