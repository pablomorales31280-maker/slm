import os
import pickle
import mido
from midi_events import Vocab, midi_to_tokens

def convert_dir(input_dir: str, output_dir: str, max_files: int | None = None,
                steps_per_beat : int = 24, max_shift: int = 100, keep_drums: bool = True, min_tokens: int = 200) :
    os.makedirs(output_dir, exist_ok=True)
    vocab = Vocab()
    files = [f for f in os.listdir(input_dir) if f.lower().endswith((".mid", ".midi"))]
    files.sort()
    if max_files is not None :
        files = files[:max_files]
    kept = 0
    skipped = 0
    for i, fn in enumerate(files, 1) :
        path = os.path.join(input_dir, fn)

        # ça marchait pas du tout au début ce que j'avais fait du coup chat m'a dit de mettre un try pour skip les fichiers qui plantaient
        # c'est parce que j'essayais avec un autre dataset qui était quand même moins pratique
        try:
            midi = mido.MidiFile(path)
            tokens, programs = midi_to_tokens(midi, vocab = vocab, steps_per_beat = steps_per_beat, keep_drums = keep_drums)
            
            # je ne garde pas les morceaux trop courts s'il y en a
            if len(tokens) < min_tokens:
                skipped += 1
            
            out_path = os.path.join(output_dir, fn.rsplit(".", 1)[0] + ".pkl")
            with open(out_path, "wb") as f:
                pickle.dump((tokens, programs), f)
            kept += 1
            if i % 50 == 0 or i == len(files) :
                print(f"{i}/{len(files)} lus | gardés = {kept} | passés = {skipped}")
        except Exception:
            skipped += 1
            continue
    print(f"Conversion finie : {kept} fichier convertis")