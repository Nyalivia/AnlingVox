"""基础 DSP 工具：WAV 读写、滤波器、包络、动态处理、混响 IR、倒谱共振峰偏移。"""
from __future__ import annotations

import wave

import numpy as np
from scipy import signal

SR = 48000


# ----------------------------------------------------------------------------
# 基础换算
# ----------------------------------------------------------------------------
def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


def hz_to_midi(f):
    return 69.0 + 12.0 * np.log2(np.asarray(f, dtype=float) / 440.0)


def db_to_lin(db):
    return 10.0 ** (np.asarray(db, dtype=float) / 20.0)


def lin_to_db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(m):
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def name_to_midi(name):
    """'E4' / 'F#5' / 'Bb3' -> midi number."""
    name = name.strip()
    n = name[0].upper()
    rest = name[1:]
    acc = 0
    while rest and rest[0] in "#b":
        acc += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    octave = int(rest)
    return 12 * (octave + 1) + NOTE_NAMES.index(n) + acc


# ----------------------------------------------------------------------------
# WAV 读写（16/24/32-bit PCM）
# ----------------------------------------------------------------------------
def read_wav(path):
    """返回 (float64 数组 [n, ch], sr)。"""
    with wave.open(path, "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, nch, 3).astype(np.int32)
        x = a[..., 0] | (a[..., 1] << 8) | (a[..., 2] << 16)
        x = np.where(x >= 1 << 23, x - (1 << 24), x).astype(np.float64) / float(1 << 23)
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").reshape(-1, nch).astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").reshape(-1, nch).astype(np.float64) / float(1 << 31)
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).reshape(-1, nch).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width: {sw}")
    return x, sr


def write_wav(path, x, sr=SR, bits=16):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x = np.clip(x, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(sr)
        if bits == 16:
            w.writeframes(np.round(x * 32767.0).astype("<i2").tobytes())
        elif bits == 24:
            v = np.round(x * 8388607.0).astype(np.int32).reshape(-1)
            b = np.zeros((v.size, 3), dtype=np.uint8)
            b[:, 0] = v & 0xFF
            b[:, 1] = (v >> 8) & 0xFF
            b[:, 2] = (v >> 16) & 0xFF
            w.writeframes(b.tobytes())
        else:
            raise ValueError("bits must be 16 or 24")


# ----------------------------------------------------------------------------
# 滤波器
# ----------------------------------------------------------------------------
def biquad(kind, sr, f0, q=0.707, gain_db=0.0):
    """RBJ cookbook biquad，返回归一化后的 (b, a)。"""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        s = 2.0 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - s)]
        a = [(A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s]
    elif kind == "highshelf":
        s = 2.0 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s)]
        a = [(A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bandpass":
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        raise ValueError(kind)
    b = np.asarray(b, dtype=float) / a[0]
    a = np.asarray(a, dtype=float) / a[0]
    return b, a


def filt(x, b, a):
    return signal.lfilter(b, a, x, axis=0)


def resonator_coeffs(f, bw, sr=SR):
    """Klatt 共振峰谐振器：y = A*x + B*y[n-1] + C*y[n-2]，直流增益为 1。"""
    r = np.exp(-np.pi * bw / sr)
    w = 2.0 * np.pi * f / sr
    B = 2.0 * r * np.cos(w)
    C = -r * r
    A = 1.0 - B - C
    return A, np.array([1.0, -B, -C])


# ----------------------------------------------------------------------------
# 包络 / 交叉淡化
# ----------------------------------------------------------------------------
def fade(x, n_in=0, n_out=0):
    """原地应用余弦淡入淡出。"""
    n_in = int(n_in)
    n_out = int(n_out)
    if n_in > 0:
        n_in = min(n_in, len(x))
        x[:n_in] *= np.sin(np.linspace(0, np.pi / 2, n_in)) ** 2
    if n_out > 0:
        n_out = min(n_out, len(x))
        x[-n_out:] *= np.cos(np.linspace(0, np.pi / 2, n_out)) ** 2
    return x


def xcat(parts, xfade=480):
    """把若干段波形按等功率交叉淡化首尾相接。"""
    out = np.array(parts[0], dtype=float, copy=True)
    for p in parts[1:]:
        p = np.asarray(p, dtype=float)
        n = min(xfade, len(out), len(p))
        if n > 0:
            a = np.cos(np.linspace(0, np.pi / 2, n)) ** 2
            b = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
            out[-n:] = out[-n:] * a + p[:n] * b
            out = np.concatenate([out, p[n:]])
        else:
            out = np.concatenate([out, p])
    return out


# ----------------------------------------------------------------------------
# 动态处理
# ----------------------------------------------------------------------------
def compressor(x, sr=SR, threshold_db=-22.0, ratio=3.0, attack_ms=5.0, release_ms=120.0, makeup_db=0.0, block_ms=5.0):
    """块状 RMS 包络的压缩器（增益在 dB 域做 attack/release 平滑）。"""
    x = np.asarray(x, dtype=np.float64)
    mon = x if x.ndim == 1 else x.mean(axis=1)
    blk = max(1, int(block_ms * 1e-3 * sr))
    nb = len(mon) // blk
    if nb < 2:
        return x.copy()
    env = np.sqrt(np.mean(mon[: nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-9)
    over = np.maximum(env_db - threshold_db, 0.0)
    gr = -over * (1.0 - 1.0 / ratio)
    g = np.empty(nb)
    state = 0.0
    a_att = np.exp(-block_ms / attack_ms)
    a_rel = np.exp(-block_ms / release_ms)
    for i in range(nb):
        tgt = gr[i]
        c = a_att if tgt < state else a_rel
        state = c * state + (1.0 - c) * tgt
        g[i] = state
    gs = np.interp(np.arange(len(mon)), np.arange(nb) * blk + blk / 2.0, g)
    gain = 10.0 ** ((gs + makeup_db) / 20.0)
    return x * (gain if x.ndim == 1 else gain[:, None])


# ----------------------------------------------------------------------------
# 立体声合唱 / 混响
# ----------------------------------------------------------------------------
def _var_delay(x, delay_samples):
    idx = np.arange(len(x), dtype=float)
    return np.interp(idx - delay_samples, idx, x, left=0.0, right=0.0)


def chorus(x, sr=SR, mix=0.18):
    """左右声道使用不同 LFO 的调制延迟合唱，干声居中。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    t = np.arange(n) / sr
    ms = sr / 1000.0

    def d(base, depth, rate, phase):
        return (base + depth * np.sin(2 * np.pi * rate * t + phase)) * ms

    dl = _var_delay(x, d(14.0, 3.2, 0.31, 0.0)) + 0.5 * _var_delay(x, d(21.0, 4.1, 0.23, 1.1))
    dr = _var_delay(x, d(15.8, 3.4, 0.29, 2.0)) + 0.5 * _var_delay(x, d(19.5, 3.8, 0.21, 3.7))
    g = 1.0 / 1.5
    l = x * (1.0 - 0.35 * mix) + mix * g * dl
    r = x * (1.0 - 0.35 * mix) + mix * g * dr
    return np.stack([l, r], axis=1)


def make_reverb_ir(sr=SR, t60=1.8, predelay_ms=25.0, damp_hz=6000.0, hp_hz=180.0, seed=7):
    """合成指数衰减噪声的立体声混响冲激响应（单位能量）。"""
    rng = np.random.default_rng(seed)
    n = int(t60 * 1.1 * sr)
    t = np.arange(n) / sr
    env = np.exp(-6.9078 * t / t60)
    chans = []
    for _ in range(2):
        nz = rng.standard_normal(n) * env
        nz = filt(nz, *biquad("lowpass", sr, damp_hz, 0.7))
        nz = filt(nz, *biquad("highpass", sr, hp_hz, 0.7))
        k = int(0.012 * sr)
        nz[:k] *= np.linspace(0, 1, k)
        chans.append(nz)
    ir = np.stack(chans, axis=1)
    pd = int(predelay_ms * 1e-3 * sr)
    ir = np.vstack([np.zeros((pd, 2)), ir])
    ir /= np.sqrt(np.mean(np.sum(ir ** 2, axis=0)))
    return ir


def reverb(x_stereo, ir):
    out = np.empty_like(x_stereo)
    for c in range(2):
        wet = signal.fftconvolve(x_stereo[:, c], ir[:, c])[: len(x_stereo)]
        out[:, c] = wet
    return out


# ----------------------------------------------------------------------------
# 倒谱共振峰偏移（角色化）
# ----------------------------------------------------------------------------
def formant_shift(x, sr=SR, factor=1.05, n_fft=1024, hop=256, lifter=28):
    """把频谱包络沿频率轴拉伸 factor 倍，共振峰随之移动，而谐波位置不变。"""
    if abs(factor - 1.0) < 1e-4:
        return x
    f, t, Z = signal.stft(x, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True, scaling="spectrum")
    mag = np.abs(Z)
    phase = np.angle(Z)
    logmag = np.log(mag + 1e-9)
    cep = np.fft.irfft(logmag, axis=0)  # 每一列的实倒谱
    keep = np.zeros(cep.shape[0])
    keep[:lifter] = 1.0
    keep[-lifter + 1:] = 1.0
    env = np.exp(np.fft.rfft(cep * keep[:, None], axis=0).real)
    # 频率轴伸缩：env_new(f) = env(f / factor)
    idx = np.arange(len(f), dtype=float)
    src_idx = idx / factor
    env_s = np.empty_like(env)
    for j in range(env.shape[1]):
        env_s[:, j] = np.interp(src_idx, idx, env[:, j], left=env[0, j], right=env[-1, j])
    gain = np.clip(env_s / (env + 1e-9), 0.05, 20.0)
    Z2 = mag * gain * np.exp(1j * phase)
    _, y = signal.istft(Z2, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


# ----------------------------------------------------------------------------
# 归一化
# ----------------------------------------------------------------------------
def limiter(x, sr=SR, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=120.0):
    """前视峰值限幅器（1 ms 块处理）：提前 la 个块预知峰值、快速下压、缓慢释放。"""
    x = np.asarray(x, dtype=np.float64)
    c = db_to_lin(ceiling_db)
    blk = max(1, int(0.001 * sr))
    n = len(x)
    nb = (n + blk - 1) // blk
    pad = nb * blk - n
    xx = np.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1))
    a = np.abs(xx.reshape((nb, blk) + x.shape[1:]))
    pk = a.max(axis=tuple(range(1, a.ndim)))
    g = np.minimum(1.0, c / np.maximum(pk, 1e-12))
    la = max(1, int(round(lookahead_ms)))
    gm = g.copy()
    for k in range(1, la):                      # 向后看 la 个块内的最低增益
        gm[:-k] = np.minimum(gm[:-k], g[k:])
    out = np.empty(nb)
    st = 1.0
    a_att = np.exp(-3.0 / la)                   # 每 1 ms 块
    a_rel = np.exp(-1.0 / release_ms)
    for i in range(nb):
        tgt = gm[i]
        st = tgt + (st - tgt) * (a_att if tgt < st else a_rel)
        out[i] = st
    gs = np.interp(np.arange(n), (np.arange(nb) + 0.5) * blk, out)
    y = x * (gs if x.ndim == 1 else gs[:, None])
    p = np.abs(y).max()
    if p > c:                                   # 兜底
        y *= c / p
    return y


def de_esser(x, sr=SR, band=(5000.0, 11000.0), threshold_db=-28.0, ratio=6.0,
             attack_ms=0.5, release_ms=30.0, max_reduction_db=14.0):
    """动态齿音抑制：band 频段 1 ms 包络超过 threshold 的部分按 ratio 压下去（增益只作用在该频段）。"""
    x = np.asarray(x, dtype=np.float64)
    sos = signal.butter(4, band, "bandpass", fs=sr, output="sos")
    hi = signal.sosfiltfilt(sos, x)
    hop = max(1, int(0.001 * sr))
    n = len(hi)
    nb = n // hop
    e = np.sqrt((hi[: nb * hop].reshape(nb, hop) ** 2).mean(1) + 1e-18)
    edb = 20.0 * np.log10(e + 1e-9)
    over = np.maximum(edb - threshold_db, 0.0)
    red = -np.minimum(max_reduction_db, over * (1.0 - 1.0 / ratio))
    g = np.empty(nb)
    st = 0.0
    a_att = np.exp(-1.0 / max(attack_ms, 1e-3))
    a_rel = np.exp(-1.0 / release_ms)
    for i in range(nb):
        tgt = red[i]
        st = tgt + (st - tgt) * (a_att if tgt < st else a_rel)
        g[i] = st
    gs = np.interp(np.arange(n), (np.arange(nb) + 0.5) * hop, g)
    gain = 10.0 ** (gs / 20.0)
    return (x - hi) + hi * gain


def normalize_peak(x, peak_db=-1.0):
    p = np.abs(x).max()
    if p < 1e-9:
        return x
    return x * (db_to_lin(peak_db) / p)


def normalize_rms(x, rms_db=-18.0):
    r = rms(x)
    if r < 1e-9:
        return x
    return x * (db_to_lin(rms_db) / r)
