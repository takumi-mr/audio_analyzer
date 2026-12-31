"""ステレオ波形 (2, samples) に対するオフラインDSP。

各ファクトリ関数は `Fx` (波形とコンテキストを受け取り同じ長さの波形を返す関数) を返すので、
プリセットではエフェクトを並べるだけでチェーンを宣言できる。
"""

from collections.abc import Callable
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter, oaconvolve, sosfiltfilt


@dataclass(frozen=True)
class FxContext:
    sr: int
    beat_sec: float  # 変換後の1拍の長さ (ディレイ等のテンポ同期用)


Fx = Callable[[np.ndarray, FxContext], np.ndarray]
# (種類, 周波数Hz, ゲインdB, Q)
Band = tuple[str, float, float, float]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def db(value: float) -> float:
    return 10.0 ** (value / 20.0)


def lp(freq: float) -> Band:
    return ("lp", freq, 0.0, 0.707)


def hp(freq: float) -> Band:
    return ("hp", freq, 0.0, 0.707)


def low_shelf(freq: float, gain: float) -> Band:
    return ("ls", freq, gain, 0.707)


def high_shelf(freq: float, gain: float) -> Band:
    return ("hs", freq, gain, 0.707)


def peak(freq: float, gain: float, q: float = 1.0) -> Band:
    return ("pk", freq, gain, q)


def _biquad(band: Band, sr: int) -> np.ndarray:
    """RBJ Audio EQ Cookbook の係数。往復適用するためゲインは半分にする"""
    kind, freq, gain, q = band
    w = 2 * np.pi * min(freq, sr * 0.45) / sr
    cos, alpha = np.cos(w), np.sin(w) / (2 * q)
    a = 10 ** (gain / 2 / 40)
    if kind in ("lp", "hp"):
        sign = 1 if kind == "lp" else -1
        b1 = sign * (1 - sign * cos)
        c = [b1 * sign / 2, b1, b1 * sign / 2, 1 + alpha, -2 * cos, 1 - alpha]
    elif kind == "pk":
        c = [
            1 + alpha * a,
            -2 * cos,
            1 - alpha * a,
            1 + alpha / a,
            -2 * cos,
            1 - alpha / a,
        ]
    else:
        s = 1 if kind == "ls" else -1
        k = 2 * np.sqrt(a) * alpha
        c = [
            a * ((a + 1) - s * (a - 1) * cos + k),
            s * 2 * a * ((a - 1) - s * (a + 1) * cos),
            a * ((a + 1) - s * (a - 1) * cos - k),
            (a + 1) + s * (a - 1) * cos + k,
            -s * 2 * ((a - 1) + s * (a + 1) * cos),
            (a + 1) + s * (a - 1) * cos - k,
        ]
    return np.array(c) / c[3]


def eq(*bands: Band) -> Fx:
    """ゼロ位相EQ。位相がずれないため原音とのクロスフェードで櫛形フィルタが起きない"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        sos = np.stack([_biquad(b, ctx.sr) for b in bands])
        padlen = min(int(ctx.sr * 0.05), x.shape[1] - 1)
        return sosfiltfilt(sos, x, axis=1, padlen=padlen).astype(np.float32)

    return run


def saturate(drive: float) -> Fx:
    """tanhサチュレーション。入力レベルに依存せず同じ歪み量になるようRMS基準で正規化する"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        level = rms(x)
        if level < 1e-6:
            return x
        y = np.tanh(x * (drive / (level * 4)))
        return (y * (level / max(rms(y), 1e-9))).astype(np.float32)

    return run


def compress(threshold_db: float = -6.0, ratio: float = 4.0) -> Fx:
    """平均音量を基準としたコンプレッサー (threshold は平均RMSからの相対dB)"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        level = rms(x)
        if level < 1e-6:
            return x
        hop = 256
        n = -(-x.shape[1] // hop)
        power = np.mean(np.square(x), axis=0)
        env = np.add.reduceat(power, np.arange(0, x.shape[1], hop)) / hop
        smooth = np.exp(-hop / (ctx.sr * 0.05))
        env = lfilter([1 - smooth], [1, -smooth], env)
        over = 10 * np.log10(np.maximum(env, 1e-12) / level**2) - threshold_db
        gain = 10 ** (-np.maximum(over, 0) * (1 - 1 / ratio) / 20)
        y = x * np.interp(np.arange(x.shape[1]), np.arange(n) * hop, gain)
        return (y * (level / max(rms(y), 1e-9))).astype(np.float32)

    return run


def reverb(seconds: float, wet: float, tone_hz: float = 6000.0) -> Fx:
    """指数減衰ノイズのインパルス応答によるリバーブ"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        n = int(seconds * ctx.sr)
        predelay = int(0.015 * ctx.sr)
        noise = np.random.default_rng(7).standard_normal((2, n))
        ir = noise * np.exp(-6.9 * np.arange(n) / n)
        ir = eq(lp(tone_hz), hp(180))(ir.astype(np.float32), ctx)
        ir /= np.sqrt(np.sum(ir**2, axis=1, keepdims=True))
        tail = oaconvolve(x, ir, axes=1)[:, : x.shape[1]]
        out = x.copy()
        out[:, predelay:] += wet * tail[:, : max(x.shape[1] - predelay, 0)]
        return out.astype(np.float32)

    return run


def delay(beats: float, wet: float, feedback: float = 0.45) -> Fx:
    """テンポ同期のピンポンディレイ"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        step = int(beats * ctx.beat_sec * ctx.sr)
        out = x.copy()
        tap, gain = x, wet
        for i in range(1, 6):
            tap = tap[::-1]
            if step * i >= x.shape[1] or step <= 0:
                break
            out[:, step * i :] += gain * tap[:, : x.shape[1] - step * i]
            gain *= feedback
        return out

    return run


def modulated_delay(
    x: np.ndarray, sr: int, base_ms: float, depth_ms: float, rate: float, spread: float
) -> np.ndarray:
    """LFOで揺れる分数ディレイ。spread は左右のLFO位相差 (rad)"""
    t = np.arange(x.shape[1])
    out = np.empty_like(x)
    for ch in range(2):
        lfo = np.sin(2 * np.pi * rate * t / sr + ch * spread)
        out[ch] = np.interp(t - (base_ms + depth_ms * lfo) * sr / 1000, t, x[ch])
    return out


def chorus(depth_ms: float = 3.0, rate: float = 0.6, wet: float = 0.5) -> Fx:
    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        wobble = modulated_delay(x, ctx.sr, 12.0, depth_ms, rate, np.pi / 2)
        return x * (1 - wet * 0.5) + wobble * wet

    return run


def bitcrush(bits: int, hold: int) -> Fx:
    """ビット深度とサンプルレートを落としてサンプラー風の質感にする"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        scale = max(float(np.max(np.abs(x), initial=0.0)), 1e-6)
        steps = 2 ** (bits - 1)
        held = np.repeat(x[:, ::hold], hold, axis=1)[:, : x.shape[1]]
        return (np.round(held / scale * steps) / steps * scale).astype(np.float32)

    return run


def widen(amount: float) -> Fx:
    """M/S処理でステレオ幅を変える (1.0で変化なし)"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2 * amount
        return np.stack([mid + side, mid - side])

    return run


def vinyl_noise(n: int, sr: int, seed: int = 3) -> np.ndarray:
    """レコード風のヒスとプチノイズ (RMS=1に正規化)"""
    rng = np.random.default_rng(seed)
    ctx = FxContext(sr, 0.5)
    hiss = rng.standard_normal((2, n)).astype(np.float32) * 0.3
    clicks = np.zeros((2, n), dtype=np.float32)
    pos = rng.integers(0, n, max(1, int(n / sr * 7)))
    clicks[:, pos] = rng.exponential(12.0, len(pos)) * rng.choice([-1, 1], len(pos))
    noise = eq(hp(500), lp(6500))(hiss + clicks, ctx)
    return noise / max(rms(noise), 1e-9)


def limiter_gain(mix: np.ndarray, sr: int, ceiling: float = 0.95) -> np.ndarray:
    """
    ミックスが ceiling を超えないようにする時変ゲインを返す。
    全ステムに同じゲインを掛けることで、ステムを分けたままマスターリミッターと同じ結果になる。
    """
    window = max(3, int(sr * 0.005) | 1)
    peaks = maximum_filter1d(np.max(np.abs(mix), axis=0), window)
    gain = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    # 最小値を保持した窓と同じ幅の平均なので、必要なゲイン以下であることが保証される
    return uniform_filter1d(gain, window)


def time_stretch(
    x: np.ndarray, rate: float, n_fft: int, block: int = 256
) -> np.ndarray:
    """
    位相ボコーダーによるピッチを保ったテンポ変更 (rate > 1 で速くなる)。
    メモリを曲の長さに比例させないよう、位相を引き継ぎながら block フレームずつ処理する。
    """
    hop = n_fft // 4
    length = round(x.shape[1] / rate)
    spec = librosa.stft(x.astype(np.float32), n_fft=n_fft, hop_length=hop)
    steps = np.arange(0, spec.shape[-1] - 1, rate)
    out = np.empty((*spec.shape[:-1], len(steps)), dtype=np.complex64)
    expected = (2 * np.pi * hop * np.arange(spec.shape[1]) / n_fft)[:, None]
    accumulated = np.angle(spec[..., :1]).astype(np.float64)

    for start in range(0, len(steps), block):
        position = steps[start : start + block]
        index = np.minimum(position.astype(int), spec.shape[-1] - 2)
        frac = (position - index).astype(np.float32)
        current, following = spec[..., index], spec[..., index + 1]

        # 隣接フレーム間の瞬時周波数から、出力フレームごとの位相を積算する
        phase = np.angle(current)
        advance = np.angle(following) - phase - expected
        advance += expected - 2 * np.pi * np.round(advance / (2 * np.pi))
        total = accumulated + np.cumsum(advance, axis=-1)
        angles = np.concatenate([accumulated, total[..., :-1]], axis=-1)
        accumulated = total[..., -1:]

        # 各ビンの位相回転を最寄りのスペクトルピークに揃える (位相ロック)。
        # ビン間の位相関係が保たれ、位相ボコーダー特有のこもりを抑えられる
        magnitude = np.abs(current)
        peaks = _nearest_peak(magnitude)
        angles = phase + np.take_along_axis(angles - phase, peaks, axis=-2)
        blended = magnitude * (1 - frac) + np.abs(following) * frac
        out[..., start : start + block] = blended * np.exp(1j * angles)

    return librosa.istft(out, hop_length=hop, length=length).astype(np.float32)


def _nearest_peak(magnitude: np.ndarray) -> np.ndarray:
    """周波数軸 (-2) に沿って、各ビンから最も近い極大ビンの番号を返す"""
    bins = magnitude.shape[-2]
    is_peak = maximum_filter1d(magnitude, 5, axis=-2) == magnitude
    position = np.arange(bins)[:, None]
    below = np.maximum.accumulate(np.where(is_peak, position, -bins), axis=-2)
    above = np.where(is_peak, position, 3 * bins)
    above = np.flip(np.minimum.accumulate(np.flip(above, -2), axis=-2), -2)
    return np.where(position - below <= above - position, below, above)
