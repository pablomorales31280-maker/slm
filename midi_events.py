import mido
from typing import List, Tuple

class Vocab:
    max_shift: int = 100

    @property
    def bos(self) -> int:
        return 0

    @property
    def chan_base(self) -> int:
        return 1 + self.max_shift

    @property
    def note_on_base(self) -> int:
        return self.chan_base + 16

    @property
    def note_off_base(self) -> int:
        return self.note_on_base + 128

    def time_shift(self, k: int) -> int:
        assert 1 <= k <= self.max_shift
        return k

    def chan(self, c: int) -> int:
        assert 0 <= c <= 15
        return self.chan_base + c

    def note_on(self, pitch: int) -> int:
        assert 0 <= pitch <= 127
        return self.note_on_base + pitch

    def note_off(self, pitch: int) -> int:
        assert 0 <= pitch <= 127
        return self.note_off_base + pitch

    @property
    def size(self) -> int:
        return 1 + self.max_shift + 16 + 128 + 128


def emit_time_shifts(tokens: List[int], vocab: Vocab, steps: int):
    while steps > 0:
        k = min(steps, vocab.max_shift)
        tokens.append(vocab.time_shift(k))
        steps -= k


def midi_to_tokens(midi: mido.MidiFile, vocab: Vocab, steps_per_beat: int = 24, keep_drums: bool = True):
    # Convertit un fichier Midi en tokens
    tpb = midi.ticks_per_beat
    step_ticks = max(1, tpb // steps_per_beat)

    tokens: List[int] = [vocab.bos]

    abs_ticks = 0
    last_quantized_ticks = 0

    programs = [0] * 16
    current_channel = None

    # notes actives par channel: set((ch, pitch))
    active = set()

    for msg in midi.merged_track:
        abs_ticks += msg.time

        if msg.type == "program_change":
            ch = int(getattr(msg, "channel", 0))
            programs[ch] = int(msg.program)
            continue

        if msg.type not in ("note_on", "note_off"):
            continue

        ch = int(getattr(msg, "channel", 0))

        # channel 9 (index 9 est 10 en MIDI) = drums par convention
        if not keep_drums and ch == 9:
            continue

        pitch = int(msg.note)
        is_off = (msg.type == "note_off") or (msg.type == "note_on" and getattr(msg, "velocity", 0) == 0)

        # time shift
        delta_ticks = abs_ticks - last_quantized_ticks
        if delta_ticks > 0:
            steps = int(round(delta_ticks / step_ticks))
            if steps > 0:
                emit_time_shifts(tokens, vocab, steps)
                last_quantized_ticks += steps * step_ticks

        # chan
        if current_channel != ch:
            tokens.append(vocab.chan(ch))
            current_channel = ch

        # note on / off
        key = (ch, pitch)
        if is_off:
            if key in active:
                tokens.append(vocab.note_off(pitch))
                active.remove(key)
        else:
            if key not in active:
                tokens.append(vocab.note_on(pitch))
                active.add(key)

    return tokens, programs



def tokens_to_midi(tokens: List[int], programs_init: List[int] | None, vocab: Vocab, ticks_per_beat: int = 480, steps_per_beat: int = 24):
    # Reconstruit un Midi à partir de tokens
    step_ticks = max(1, ticks_per_beat // steps_per_beat)

    midi = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi.tracks.append(track)

    pending_time = 0

    # program par channel
    programs = [0] * 16
    if programs_init is not None:
        for ch in range(16):
            programs[ch] = int(programs_init[ch])

    # On émet un program_change initial pour chaque channel
    for ch in range(16):
        track.append(mido.Message("program_change", program=programs[ch], channel=ch, time=0))

    current_channel = 0
    active = set()

    for tok in tokens:
        if tok == vocab.bos:
            continue

        # time shift
        if 1 <= tok <= vocab.max_shift:
            pending_time += tok * step_ticks
            continue

        # chan
        if vocab.chan_base <= tok < vocab.chan_base + 16:
            current_channel = tok - vocab.chan_base
            continue

        # note on
        if vocab.note_on_base <= tok < vocab.note_on_base + 128:
            pitch = tok - vocab.note_on_base
            key = (current_channel, pitch)
            if key not in active:
                track.append(mido.Message("note_on", note=pitch, velocity=64, channel=current_channel, time=pending_time))
                pending_time = 0
                active.add(key)
            continue

        # note off
        if vocab.note_off_base <= tok < vocab.note_off_base + 128:
            pitch = tok - vocab.note_off_base
            key = (current_channel, pitch)
            if key in active:
                track.append(mido.Message("note_off", note=pitch, velocity=64, channel=current_channel, time=pending_time))
                pending_time = 0
                active.remove(key)
            continue

    # fermer les notes restantes
    for (ch, pitch) in list(active):
        track.append(mido.Message("note_off", note=pitch, velocity=64, channel=ch, time=pending_time))
        pending_time = 0
        active.remove((ch, pitch))

    return midi