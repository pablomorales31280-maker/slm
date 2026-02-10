import os
import pickle
import random
import torch

class TokenWindowDataset(torch.utils.data.IterableDataset):
    # lit des fichiers .pkl contenant (tokens, programs) et retourne des fenêtres (x, y)
    
    def __init__(self, token_dir: str, seq_len: int, max_files: int | None = None):
        super().__init__()
        self.token_dir = token_dir
        self.seq_len = seq_len

        files = [f for f in os.listdir(token_dir) if f.endswith(".pkl")]
        files.sort()
        if max_files is not None :
            files = files[:max_files]
        self.files = files

    def __iter__(self):
        files = self.files[:]
        random.shuffle(files)
        stride = 1
        for fn in files: 
            path = os.path.join(self.token_dir, fn)
            try:
                with open(path, "rb") as f:
                    tokens, _programs = pickle.load(f)
            except Exception:
                continue
            if not isinstance(tokens, list):
                continue
            if len(tokens) < self.seq_len+1:
                continue
            for i in range(0, len(tokens) - self.seq_len - 1, stride):
                x = torch.tensor(tokens[i:i+self.seq_len], dtype = torch.long)
                y = torch.tensor(tokens[i+1:i+self.seq_len+1], dtype = torch.long)
                yield x, y