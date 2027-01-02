"""ステレオ波形 (2, samples) に対するオフラインDSP。

各ファクトリ関数は `Fx` (波形とコンテキストを受け取り同じ長さの波形を返す関数) を返すので、
プリセットではエフェクトを並べるだけでチェーンを宣言できる。
"""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter, oaconvolve, sosfiltfilt


@dataclass(frozen=True)
class FxContext:
    sr: int
    beat_sec: float  # 変換後の1拍の長さ (ディレイ等のテンポ同期用)


Fx = Callable[[np.ndarray, FxContext], np.ndarray]
# (種類, 周波数Hz, ゲインdB, Q)
Band = tuple[str, float, float, float]


# ステムごとの処理が同時に動いても計算が増えすぎないよう、全体で1つのプールを使う。
# ここで動かす関数から、さらにこのプールを使ってはいけない (待ち合ったまま止まるため)
_POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
_BLOCK = 1 << 15


def fill_blocks(
    shape: tuple[int, ...], compute: Callable[[int, int], np.ndarray]
) -> np.ndarray:
    """
    compute(開始, 終了) の結果を並べた float32 の波形を返す。
    短い区間に分けて同時に計算するため、長い曲でも速く、途中のメモリも少なくて済む。
    """
    out = np.empty(shape, dtype=np.float32)

    def run(start: int) -> None:
        stop = min(start + _BLOCK, shape[-1])
        out[..., start:stop] = compute(start, stop)

    list(_POOL.map(run, range(0, shape[-1], _BLOCK)))
    return out


def per_channel(compute: Callable[[int], np.ndarray]) -> np.ndarray:
    """左右のチャンネルを同時に計算し、(2, samples) にまとめる"""
    return np.stack(list(_POOL.map(compute, range(2))))


def rms(x: np.ndarray) -> float:
    if not x.size:
        return 0.0

    def energy(start: int) -> float:
        block = x[..., start : start + _BLOCK]
        return float(np.sum(np.square(block, dtype=np.float64)))

    total = sum(_POOL.map(energy, range(0, x.shape[-1], _BLOCK)))
    return float(np.sqrt(total / x.size))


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
        return per_channel(
            lambda ch: sosfiltfilt(sos, x[ch], padlen=padlen).astype(np.float32)
        )

    return run


def saturate(drive: float) -> Fx:
    """tanhサチュレーション。入力レベルに依存せず同じ歪み量になるようRMS基準で正規化する"""

    def run(x: np.ndarray, ctx: FxContext) -> np.ndarray:
        level = rms(x)
        if level < 1e-6:
            return x
        y = fill_blocks(
            x.shape, lambda a, b: np.tanh(x[:, a:b] * (drive / (level * 4)))
        )
        y *= level / max(rms(y), 1e-9)
        return y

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
        knots = np.arange(n) * hop
        y = fill_blocks(
            x.shape, lambda a, b: x[:, a:b] * np.interp(np.arange(a, b), knots, gain)
        )
        y *= level / max(rms(y), 1e-9)
        return y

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
        tail = per_channel(lambda ch: oaconvolve(x[ch], ir[ch])[: x.shape[1]])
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
    last = x.shape[1] - 1

    def read(a: int, b: int) -> np.ndarray:
        t = np.arange(a, b)
        rows = []
        for ch in range(2):
            lfo = np.sin(2 * np.pi * rate * t / sr + ch * spread)
            # 曲の外を読む位置では、端の値を使う
            at = np.clip(t - (base_ms + depth_ms * lfo) * sr / 1000, 0, last)
            index = at.astype(np.int64)
            now, after = x[ch][index], x[ch][np.minimum(index + 1, last)]
            rows.append(now + (after - now) * (at - index))
        return np.stack(rows)

    return fill_blocks(x.shape, read)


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
    peaks = maximum_filter1d(np.maximum(np.abs(mix[0]), np.abs(mix[1])), window)
    gain = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    # 最小値を保持した窓と同じ幅の平均なので、必要なゲイン以下であることが保証される
    return uniform_filter1d(gain, window)


def time_stretch(
    x: np.ndarray, rate: float, n_fft: int, device: str = "cpu", block: int = 256
) -> np.ndarray:
    """
    位相ボコーダーによるピッチを保ったテンポ変更 (rate > 1 で速くなる)。
    計算の途中で使うメモリを抑えるため、位相を引き継ぎながら block フレームずつ処理する。
    """
    hop = n_fft // 4
    length = round(x.shape[1] / rate)
    window = torch.hann_window(n_fft, device=device)
    spec = torch.stft(
        torch.from_numpy(x.astype(np.float32)).to(device),
        n_fft,
        hop,
        window=window,
        pad_mode="constant",
        return_complex=True,
    )
    steps = torch.from_numpy(np.arange(0, spec.shape[-1] - 1, rate)).to(device)
    out = torch.empty(
        (*spec.shape[:-1], len(steps)), dtype=torch.complex64, device=device
    )
    # 位相は曲の最後まで積算するため、桁落ちしないよう倍精度で扱う
    bins = torch.arange(spec.shape[1], device=device, dtype=torch.float64)
    expected = (2 * np.pi * hop / n_fft * bins)[:, None]
    accumulated = spec[..., :1].angle().double()

    for start in range(0, len(steps), block):
        position = steps[start : start + block]
        index = position.long().clamp(max=spec.shape[-1] - 2)
        frac = (position - index).float()
        current, following = spec[..., index], spec[..., index + 1]

        # 隣接フレーム間の瞬時周波数から、出力フレームごとの位相を積算する
        phase = current.angle().double()
        advance = following.angle().double() - phase - expected
        advance += expected - 2 * np.pi * torch.round(advance / (2 * np.pi))
        total = accumulated + advance.cumsum(-1)
        angles = torch.cat([accumulated, total[..., :-1]], dim=-1)
        accumulated = total[..., -1:]

        # 各ビンの位相回転を最寄りのスペクトルピークに揃える (位相ロック)。
        # ビン間の位相関係が保たれ、位相ボコーダー特有のこもりを抑えられる
        magnitude = current.abs()
        peaks = _nearest_peak(magnitude)
        angles = phase + torch.gather(angles - phase, -2, peaks)
        blended = magnitude * (1 - frac) + following.abs() * frac
        out[..., start : start + block] = torch.polar(
            blended, torch.remainder(angles, 2 * np.pi).float()
        )

    return torch.istft(out, n_fft, hop, window=window, length=length).cpu().numpy()


def _nearest_peak(magnitude: torch.Tensor) -> torch.Tensor:
    """周波数軸 (-2) に沿って、各ビンから最も近い極大ビンの番号を返す"""
    bins = magnitude.shape[-2]
    highest = torch.nn.functional.max_pool1d(magnitude.mT, 5, stride=1, padding=2).mT
    is_peak = highest == magnitude
    position = torch.arange(bins, device=magnitude.device)[:, None]
    below = torch.where(is_peak, position, -bins).cummax(-2).values
    above = torch.where(is_peak, position, 3 * bins)
    above = above.flip(-2).cummin(-2).values.flip(-2)
    return torch.where(position - below <= above - position, below, above)
