"""Sound for Unit Arcade: every effect synthesized here from tones, sweeps and noise (no sound files).

Games stay silent and pure: each has a `sounds(before, after)` function that names the sounds a
frame calls for by comparing the game before and after it (a block's hit points went down: "brick";
the score went up: "point"), and the arcade plays them. Without an audio device (or in a browser
that refuses), `Audio` does nothing.
"""
from __future__ import annotations

import numpy as np

RATE = 22050


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(RATE * seconds)) / RATE


def _envelope(n: int, attack: float = 0.004, decay: float = 1.0) -> np.ndarray:
    """A quick attack, then an exponential fade (decay: how fast, 1 = to ~5% at the end)."""
    env = np.exp(-3 * decay * np.linspace(0, 1, n))
    a = max(1, int(RATE * attack))
    env[:a] *= np.linspace(0, 1, a)
    return env


def tone(freq: float, seconds: float, wave: str = "square", decay: float = 1.0, to: float | None = None,
         volume: float = 0.5) -> np.ndarray:
    """A note (or, with `to`, a sweep from freq to `to`) as floats in -1..1."""
    t = _t(seconds)
    f = np.full(t.shape, float(freq)) if to is None else np.geomspace(freq, to, t.size)
    phase = 2 * np.pi * np.cumsum(f) / RATE
    if wave == "square":
        w = np.sign(np.sin(phase)) * 0.6
    elif wave == "triangle":
        w = 2 / np.pi * np.arcsin(np.sin(phase))
    else:
        w = np.sin(phase)
    return w * _envelope(t.size, decay=decay) * volume


def noise(seconds: float, decay: float = 1.0, volume: float = 0.4, smooth: int = 1) -> np.ndarray:
    n = np.random.default_rng(len(_t(seconds))).uniform(-1, 1, len(_t(seconds)))
    if smooth > 1:                                      # a crude low-pass: duller, thuddier
        n = np.convolve(n, np.ones(smooth) / smooth, "same") * np.sqrt(smooth) * 0.7
    return n * _envelope(n.size, decay=decay) * volume


def seq(*parts: np.ndarray, gap: float = 0.0) -> np.ndarray:
    silence = np.zeros(int(RATE * gap))
    out = []
    for p in parts:
        out += [p, silence]
    return np.concatenate(out[:-1]) if out else np.zeros(1)


def mix(*parts: np.ndarray) -> np.ndarray:
    out = np.zeros(max(p.size for p in parts))
    for p in parts:
        out[:p.size] += p
    return out


NOTE = {name: 440 * 2 ** ((k - 9) / 12) for k, name in enumerate("C C# D D# E F F# G G# A A# B".split())}


def note(name: str, octave: int = 5) -> float:
    return NOTE[name] * 2 ** (octave - 4)


def _library() -> dict:
    """Every sound the games use, by name."""
    c = lambda *names, o=5, s=0.09: seq(*(tone(note(n, o), s, "square", 1.2) for n in names))  # noqa: E731
    return {
        # shared
        "paddle": tone(note("A", 5), 0.06, "square", 2.5),
        "wall": tone(note("E", 5), 0.04, "square", 3, volume=0.3),
        "point": c("C", "E", "G"),
        "miss": seq(tone(note("E", 4), 0.12, "square", 1), tone(note("C", 4), 0.2, "square", 1)),
        "win": seq(c("C", "E", "G", s=0.1), tone(note("C", 6), 0.45, "square", 0.8)),
        "lose": seq(*(tone(note(n, 4), 0.16, "triangle", 0.8, volume=0.6) for n in ("G", "E", "C")),
                    tone(note("C", 3), 0.5, "triangle", 0.6, volume=0.6)),
        "launch": tone(300, 0.12, "square", 1.5, to=900, volume=0.35),
        # Breaker
        "brick": tone(note("C", 6), 0.05, "square", 2.5, volume=0.35),
        "break": mix(tone(note("G", 6), 0.08, "square", 2, volume=0.3), noise(0.12, 2.5, 0.25, smooth=3)),
        "life": seq(tone(500, 0.35, "triangle", 0.6, to=90, volume=0.6)),
        "level": c("C", "E", "G", "C", s=0.08),
        # Hopper
        "jump": tone(280, 0.14, "square", 1.2, to=720, volume=0.3),
        "land": noise(0.05, 3, 0.18, smooth=12),
        "milestone": seq(tone(note("E", 6), 0.08, "square", 1.5, volume=0.35),
                         tone(note("A", 6), 0.16, "square", 1.2, volume=0.35)),
        "crash": mix(noise(0.35, 1.5, 0.5, smooth=6), tone(180, 0.35, "square", 1.2, to=50, volume=0.4)),
        # Chess
        "move": noise(0.06, 3.5, 0.5, smooth=25),
        "capture": mix(noise(0.09, 2.5, 0.6, smooth=18), tone(110, 0.09, "sine", 3, volume=0.4)),
        "castle": seq(noise(0.05, 3.5, 0.5, smooth=25), noise(0.06, 3.5, 0.5, smooth=25), gap=0.07),
        "check": seq(tone(note("A", 5), 0.07, "triangle", 1.5), tone(note("E", 6), 0.12, "triangle", 1.2)),
        "end": seq(tone(note("C", 5), 0.18, "triangle", 0.8), tone(note("G", 4), 0.18, "triangle", 0.8),
                   tone(note("C", 5), 0.5, "triangle", 0.6)),
        # Racer
        "beep": tone(note("A", 5), 0.15, "square", 0.8, volume=0.35),
        "go": tone(note("A", 6), 0.45, "square", 0.6, volume=0.35),
        "bump": mix(noise(0.08, 3, 0.4, smooth=10), tone(90, 0.08, "square", 3, volume=0.3)),
        "lap": c("G", "C", o=5, s=0.08),
        "pass": tone(note("E", 6), 0.07, "triangle", 1.5, volume=0.4),
        # Kart
        "item": tone(note("B", 6), 0.03, "square", 3, volume=0.2),
        "get": seq(tone(note("E", 6), 0.06, "square", 2, volume=0.3), tone(note("B", 6), 0.1, "square", 1.5,
                                                                             volume=0.3)),
        "turbo": mix(tone(200, 0.45, "square", 0.9, to=900, volume=0.3), noise(0.45, 1.2, 0.25, smooth=4)),
        "hop": tone(420, 0.07, "square", 2.5, to=700, volume=0.22),
        "spin": tone(700, 0.5, "triangle", 0.7, to=160, volume=0.5),
        "splash": mix(noise(0.6, 1.0, 0.5, smooth=3), tone(300, 0.3, "sine", 1.5, to=120, volume=0.3)),
        "spark": tone(note("A", 7), 0.06, "triangle", 2, volume=0.3),
        "orb": tone(1200, 0.25, "square", 1.2, to=300, volume=0.3),
        "slick": noise(0.25, 1.5, 0.45, smooth=20),
    }


ENGINE_PITCHES = (52, 64, 78, 95, 116, 141)


def engine_loop(freq: float, seconds: float = 0.5) -> np.ndarray:
    """A buzzing engine note that loops without a click: a whole number of its periods."""
    periods = max(1, round(freq * seconds))
    t = np.arange(int(RATE * periods / freq)) / RATE
    phase = 2 * np.pi * freq * t
    saw = 2 * ((freq * t) % 1) - 1
    w = 0.5 * saw + 0.3 * np.sign(np.sin(phase)) + 0.2 * np.sin(2 * phase)
    return w * 0.35


class Audio:
    """Plays the library's sounds through pygame's mixer; F8 (`toggle`) mutes. Silent if the
    mixer will not start."""

    def __init__(self, pygame):
        self.sounds, self.muted = {}, False
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 2, 512)
            rate, _, channels = pygame.mixer.get_init()
            for name, wave in _library().items():
                if rate != RATE:                         # resample to the device's rate
                    wave = np.interp(np.arange(int(wave.size * rate / RATE)) * RATE / rate,
                                     np.arange(wave.size), wave)
                pcm = (np.clip(wave, -1, 1) * 32767 * 0.7).astype(np.int16)
                if channels > 1:
                    pcm = np.repeat(pcm[:, None], channels, axis=1)
                self.sounds[name] = pygame.mixer.Sound(buffer=np.ascontiguousarray(pcm).tobytes())
            for i, f in enumerate(ENGINE_PITCHES):
                wave = engine_loop(f)
                if rate != RATE:
                    wave = np.interp(np.arange(int(wave.size * rate / RATE)) * RATE / rate,
                                     np.arange(wave.size), wave)
                pcm = (np.clip(wave, -1, 1) * 32767 * 0.7).astype(np.int16)
                if channels > 1:
                    pcm = np.repeat(pcm[:, None], channels, axis=1)
                self.sounds[f"engine{i}"] = pygame.mixer.Sound(buffer=np.ascontiguousarray(pcm).tobytes())
            pygame.mixer.set_num_channels(16)
            pygame.mixer.set_reserved(len(ENGINE_PITCHES))
        except Exception:                                # no audio device, or a browser without one
            self.sounds = {}
        self.engines = None

    def play(self, *names):
        if self.muted:
            return
        for name in dict.fromkeys(names):                # each sound once a frame
            sound = self.sounds.get(name)
            if sound is not None:
                sound.play()

    def engine(self, level: float | None):
        """An engine hum whose pitch follows `level` (0 standing, 1 flat out), made by crossfading
        loops of six pitches; None silences it."""
        if not self.sounds or "engine0" not in self.sounds:
            return
        try:
            import pygame
            if level is None or self.muted:
                if self.engines:
                    for ch in self.engines:
                        ch.stop()
                    self.engines = None
                return
            if self.engines is None:
                self.engines = []
                for i in range(len(ENGINE_PITCHES)):
                    ch = pygame.mixer.Channel(i)
                    ch.play(self.sounds[f"engine{i}"], loops=-1)
                    ch.set_volume(0.0)
                    self.engines.append(ch)
            pos = max(0.0, min(1.0, level)) * (len(ENGINE_PITCHES) - 1)
            for i, ch in enumerate(self.engines):
                ch.set_volume(max(0.0, 1 - abs(pos - i)) * 0.22)
        except Exception:
            self.engines = None

    def toggle(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            try:
                import pygame
                pygame.mixer.stop()
            except Exception:
                pass
        return self.muted
