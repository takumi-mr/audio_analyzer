"""ジャンル変換で重ねる楽器 (ドラム・ベース・和音) の合成音源"""

import re
from functools import lru_cache

import numpy as np

from effect.dsp import FxContext, eq, high_shelf, hp, lp, peak

NOTE_NUMBERS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}  # fmt: skip

# コード接尾辞 -> ルートからの半音数
CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "M7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "mM7": (0, 3, 7, 11),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}


def parse_chord(name: str) -> tuple[int, int, tuple[int, ...]] | None:
    """'C#m7/E' -> (ルート, ベース音, 構成音の半音数)。和音なし・不明は None"""
    match = re.fullmatch(r"([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?", name.strip())
    if not match:
        return None
    root = NOTE_NUMBERS.get(match[1])
    if root is None:
        return None
    suffix = match[2]
    intervals = CHORD_INTERVALS.get(suffix)
    if intervals is None:
        # 未知のテンションはトライアドに簡略化する
        minor = suffix.startswith("m") and not suffix.startswith("maj")
        intervals = CHORD_INTERVALS["m" if minor else ""]
    return root, NOTE_NUMBERS.get(match[3] or match[1], root), intervals


def _env(n: int, sr: int, attack: float, decay: float, release: float) -> np.ndarray:
    """アタック -> 指数減衰 -> 末尾リリースのエンベロープ"""
    t = np.arange(n) / sr
    env = np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / decay)
    return env * np.minimum((n - np.arange(n)) / max(release * sr, 1), 1.0)


# ---------------------------------------------------------------- ドラム


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((2, n)).astype(np.float32)


def _kick(sr: int, start: float, end: float, decay: float, click: float) -> np.ndarray:
    n = int(sr * min(decay * 5, 1.4))
    t = np.arange(n) / sr
    phase = 2 * np.pi * np.cumsum(end + (start - end) * np.exp(-t / 0.025)) / sr
    body = np.tanh(1.6 * np.sin(phase)) * _env(n, sr, 0.001, decay, 0.02)
    tick = _noise(n, 1) * np.exp(-t / 0.003) * click
    return body + tick


def _snare(sr: int, tone: float, decay: float, low: float) -> np.ndarray:
    n = int(sr * decay * 6)
    env = _env(n, sr, 0.001, decay, 0.01)
    body = np.sin(2 * np.pi * tone * np.arange(n) / sr) * env**2
    rattle = eq(hp(low), lp(9000))(_noise(n, 2), FxContext(sr, 0.5)) * env
    return 0.6 * body + 0.7 * rattle


def _clap(sr: int) -> np.ndarray:
    n = int(sr * 0.35)
    t = np.arange(n) / sr
    bursts = sum(
        np.where(t >= d, np.exp(-(t - d) / 0.008), 0) for d in (0, 0.011, 0.022)
    )
    env = bursts + 0.8 * np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.07), 0)
    return eq(hp(700), peak(1400, 8), lp(8000))(_noise(n, 4), FxContext(sr, 0.5)) * env


def _cymbal(sr: int, decay: float, low: float, metal: float) -> np.ndarray:
    n = int(sr * min(decay * 5, 2.5))
    t = np.arange(n) / sr
    ring = sum(
        np.sign(np.sin(2 * np.pi * f * t))
        for f in (3140.0, 4210.0, 5370.0, 6130.0, 7450.0)
    )
    source = _noise(n, 5) * (1 - metal) + 0.4 * metal * ring
    shaped = eq(hp(low), high_shelf(9000, -4))(
        source.astype(np.float32), FxContext(sr, 0.5)
    )
    return shaped * _env(n, sr, 0.001, decay, 0.01) * 0.5


KITS = {
    "electronic": {
        "kick": lambda sr: _kick(sr, 190, 48, 0.13, 0.25),
        "snare": _clap,
        "hat": lambda sr: _cymbal(sr, 0.03, 7500, 0.3),
        "open": lambda sr: _cymbal(sr, 0.12, 6500, 0.3),
    },
    "dusty": {
        "kick": lambda sr: _kick(sr, 120, 52, 0.10, 0.08),
        "snare": lambda sr: _snare(sr, 185, 0.07, 700),
        "hat": lambda sr: _cymbal(sr, 0.025, 6000, 0.1) * 0.7,
        "open": lambda sr: _cymbal(sr, 0.09, 5500, 0.1) * 0.7,
    },
    "rock": {
        "kick": lambda sr: _kick(sr, 150, 58, 0.09, 0.5),
        "snare": lambda sr: _snare(sr, 200, 0.10, 400),
        "hat": lambda sr: _cymbal(sr, 0.05, 5000, 0.4),
        "open": lambda sr: _cymbal(sr, 0.35, 3500, 0.4),
    },
    "trap": {
        "kick": lambda sr: _kick(sr, 160, 42, 0.22, 0.3),
        "snare": lambda sr: 0.6 * _pad_sum(_clap(sr), _snare(sr, 210, 0.08, 900)),
        "hat": lambda sr: _cymbal(sr, 0.018, 8500, 0.2),
        "open": lambda sr: _cymbal(sr, 0.10, 7500, 0.2),
    },
    "brush": {
        "kick": lambda sr: _kick(sr, 95, 55, 0.08, 0.03) * 0.6,
        "snare": lambda sr: _snare(sr, 190, 0.09, 1500) * 0.4,
        "hat": lambda sr: _cymbal(sr, 0.03, 6500, 0.5) * 0.6,
        "open": lambda sr: _cymbal(sr, 0.35, 5500, 0.6) * 0.6,  # ライドとして使う
    },
    "retro": {
        "kick": lambda sr: _kick(sr, 170, 50, 0.14, 0.3),
        "snare": lambda sr: _snare(sr, 175, 0.16, 500),
        "hat": lambda sr: _cymbal(sr, 0.03, 7000, 0.5),
        "open": lambda sr: _cymbal(sr, 0.14, 6000, 0.5),
    },
}


def _pad_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros((2, max(a.shape[1], b.shape[1])))
    out[:, : a.shape[1]] += a
    out[:, : b.shape[1]] += b
    return out


@lru_cache(maxsize=64)
def drum_sample(kit: str, piece: str, sr: int) -> np.ndarray:
    if piece == "crash":
        return _cymbal(sr, 0.7, 3500, 0.3).astype(np.float32)
    return KITS[kit][piece](sr).astype(np.float32)


# ---------------------------------------------------------------- 音程楽器


def _table_osc(freq: float, n: int, sr: int, shape: str, phase: float) -> np.ndarray:
    """倍音をナイキスト周波数未満に制限したウェーブテーブル発振器"""
    harmonics = max(1, min(48, int(sr * 0.45 / freq)))
    table = _wavetable(shape, harmonics)
    index = (np.arange(n) * freq / sr + phase) % 1.0 * len(table)
    return table[index.astype(int) % len(table)]


@lru_cache(maxsize=256)
def _wavetable(shape: str, harmonics: int) -> np.ndarray:
    t = np.arange(4096) / 4096
    k = np.arange(1, harmonics + 1)
    amps = np.where(k % 2 == 1, 1.0 / k, 0.0) if shape == "square" else 1.0 / k
    return (2 / np.pi) * (amps[:, None] * np.sin(2 * np.pi * k[:, None] * t)).sum(0)


def _unison(freq: float, n: int, sr: int, voices: int, cents: float) -> np.ndarray:
    """デチューンしたノコギリ波を左右に広げて重ねる"""
    out = np.zeros((2, n))
    for i in range(voices):
        pos = i / (voices - 1) * 2 - 1
        osc = _table_osc(freq * 2 ** (pos * cents / 1200), n, sr, "saw", (i * 0.37) % 1)
        out[0] += osc * (1 - pos * 0.7)
        out[1] += osc * (1 + pos * 0.7)
    return out / voices


@lru_cache(maxsize=512)
def tone(name: str, midi: float, n: int, sr: int) -> np.ndarray:
    """1音を合成する (2, n)。同じ音の繰り返しが多いためキャッシュする"""
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(n) / sr
    ctx = FxContext(sr, 0.5)
    sine = np.sin(2 * np.pi * freq * t)

    if name == "supersaw":
        y = _unison(freq, n, sr, 7, 18) * _env(n, sr, 0.008, 4.0, 0.05)
        y = eq(hp(150), lp(7500))(y, ctx)
    elif name == "pad":
        y = _unison(freq, n, sr, 5, 12) * _env(n, sr, 0.35, 30.0, 0.5)
        y = eq(lp(1800))(y, ctx)
    elif name == "epiano":
        # 減衰する変調指数のFMで、打鍵だけ明るいエレピ風にする
        mod = np.sin(2 * np.pi * freq * t) * 1.3 * np.exp(-t / 0.35)
        bell = 0.12 * np.sin(2 * np.pi * freq * 7 * t) * np.exp(-t / 0.05)
        mono = (np.sin(2 * np.pi * freq * t + mod) + bell) * _env(
            n, sr, 0.004, 0.9, 0.06
        )
        trem = 0.18 * np.sin(2 * np.pi * 4.5 * t)
        y = np.stack([mono * (1 + trem), mono * (1 - trem)])
    elif name == "sub":
        y = np.tanh(1.5 * sine) * _env(n, sr, 0.004, 0.9, 0.03)
        y = np.stack([y, y])
    elif name == "synthbass":
        y = _table_osc(freq, n, sr, "saw", 0) * 0.6 + sine * 0.6
        y = y * _env(n, sr, 0.003, 0.35, 0.02)
        y = eq(lp(900))(np.stack([y, y]), ctx)
    elif name == "pickbass":
        y = _table_osc(freq, n, sr, "square", 0) * 0.5 + sine * 0.6
        y = y * _env(n, sr, 0.002, 0.6, 0.02)
        y = eq(lp(1500))(np.stack([y, y]), ctx)
    elif name == "upright":
        y = sine + 0.35 * np.sin(4 * np.pi * freq * t) * np.exp(-t / 0.15)
        y = y * _env(n, sr, 0.006, 0.45, 0.04)
        y = np.stack([y, y])
    elif name == "guitar":
        # 左右で別テイク風にデチューンしたノコギリ波。歪みは和音全体に後段で掛ける
        env = _env(n, sr, 0.003, 1.2, 0.02)
        left = _table_osc(freq * 0.998, n, sr, "saw", 0.0)
        right = _table_osc(freq * 1.002, n, sr, "saw", 0.4)
        y = np.stack([left * env, right * env])
    else:
        raise ValueError(f"Unknown tone: {name}")
    return y.astype(np.float32)
