"""声库：用共振峰合成器“预录”中文音节的声母/韵母采样，写出 wav + manifest.json；也支持加载外部录音。

- 韵母（finals）：是一个连续的元音滑动（如 iao = i→a→o，iang = i→a→ng），
  每个韵母采一个长 ~1.2 s 的样本来表示，带一个稳态循环区间（用来拉长音）。
- 声母（initials）：塞音/擦音/塞擦音用带通噪声 + 爆破包络合成；m n l r 是浊辅音，用共振峰合成。
所有采样都按同一个基频 f0（默认 G4 = 392 Hz）合成，之后由 PSOLA 变调到乐谱音高。
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
from scipy import signal

from .dsp import SR, biquad, db_to_lin, fade, filt, midi_to_hz, rms, resonator_coeffs, write_wav

DEFAULT_F0 = 392.0  # G4
# 韵母采样里混入的气声噪声电平（相对发出声的 RMS，dB）。
# 默认 -26 dB 与 v0.2.0 一致；可调小（如 -36 / -50）作更干净的音色。
BREATH_NOISE_DB = -26.0

# ----------------------------------------------------------------------------
# 音色目标：元音/鼻尾的共振峰 (F1..F4)、带宽、幅度
# ----------------------------------------------------------------------------
VOWEL_TARGETS = {
    # 每个元音 5 个共振峰：F1–F4 决定元音音色，F5（约 4.7–5.1 kHz）在真人嗓音里也一直存在，
    # 少了它 4 kHz 以上会过早滚降，听起来“闷/合成味”。
    "a":  dict(f=[950, 1350, 2950, 3900, 4800], bw=[90, 110, 170, 230, 340], amp=1.00),
    "o":  dict(f=[520, 850, 2750, 3800, 4700],  bw=[70, 95, 160, 220, 340],  amp=1.00),
    "e":  dict(f=[540, 1250, 2700, 3800, 4800], bw=[80, 110, 160, 220, 340], amp=1.00),
    "i":  dict(f=[300, 2450, 3200, 4000, 5100], bw=[55, 110, 180, 230, 360], amp=0.95),
    "u":  dict(f=[340, 760, 2600, 3700, 4800],  bw=[65, 95, 160, 220, 340],  amp=0.95),
    "v":  dict(f=[300, 2050, 2550, 3800, 5000], bw=[55, 105, 165, 230, 350], amp=0.95),  # ü [y]
    "ee": dict(f=[800, 2000, 3000, 3900, 4800], bw=[140, 150, 220, 250, 340], amp=1.00),  # ê [ɛ]（按参考原唱长音反演：更开口；F1 带宽放宽）
    "er": dict(f=[520, 1400, 1900, 3600, 4700], bw=[85, 120, 170, 230, 330], amp=1.00),
    "ii": dict(f=[380, 1450, 2750, 3850, 4900], bw=[80, 120, 170, 230, 340], amp=0.95),  # 舌尖前元音 [ɿ]：zi ci si
    "iir": dict(f=[390, 1400, 2200, 3300, 4600], bw=[80, 120, 180, 240, 350], amp=0.95),  # 舌尖后元音 [ʅ]：zhi chi shi ri（卷舌，F3 更低）
    "n":  dict(f=[280, 1550, 2700, 3800, 4700], bw=[130, 220, 320, 320, 340], amp=0.32),  # 前鼻尾（压低：原来 0.55 太“嗯”）
    "ng": dict(f=[280, 1050, 2600, 3800, 4700], bw=[130, 240, 320, 320, 340], amp=0.30),  # 后鼻尾
}

# ----------------------------------------------------------------------------
# 韵母 → [(目标音, 秒), ...]，总长约 1.1–1.3 s；主元音所在段即循环区
# ----------------------------------------------------------------------------
FINAL_PARTS = {
    "a":  [("a", 1.25)],
    "o":  [("o", 1.25)],
    "e":  [("e", 1.25)],
    "i":  [("i", 1.25)],
    "u":  [("u", 1.25)],
    "v":  [("v", 1.25)],
    "er": [("er", 1.25)],
    "ii": [("ii", 1.25)],
    "iir": [("iir", 1.25)],
    # 复韵母
    "ai": [("a", 0.85), ("i", 0.35)],
    "ei": [("e", 0.85), ("i", 0.35)],
    "ao": [("a", 0.85), ("u", 0.35)],
    "ou": [("o", 0.85), ("u", 0.35)],
    # 鼻韵母
    "an": [("a", 0.95), ("n", 0.16)],
    "en": [("e", 0.95), ("n", 0.16)],
    "ang": [("a", 0.95), ("ng", 0.16)],
    "eng": [("e", 0.95), ("ng", 0.16)],
    "ong": [("o", 0.95), ("ng", 0.16)],
    # i 介音
    "ia":   [("i", 0.20), ("a", 1.00)],
    "ie":   [("i", 0.20), ("ee", 1.00)],     # i + ê [iɛ]
    "iao":  [("i", 0.18), ("a", 0.75), ("u", 0.30)],
    "iu":   [("i", 0.20), ("o", 0.70), ("u", 0.30)],
    "ian":  [("i", 0.20), ("ee", 0.80), ("n", 0.16)],   # i + ê + n [iɛn]
    "in":   [("i", 0.95), ("n", 0.16)],
    "iang": [("i", 0.20), ("a", 0.80), ("ng", 0.16)],
    "ing":  [("i", 0.95), ("ng", 0.16)],
    "iong": [("v", 0.20), ("o", 0.80), ("ng", 0.16)],
    # u 介音
    "ua":   [("u", 0.20), ("a", 1.00)],
    "uo":   [("u", 0.20), ("o", 1.00)],
    "uai":  [("u", 0.18), ("a", 0.70), ("i", 0.30)],
    "ui":   [("u", 0.20), ("e", 0.65), ("i", 0.30)],
    "uan":  [("u", 0.20), ("a", 0.75), ("n", 0.16)],
    "un":   [("u", 0.20), ("e", 0.75), ("n", 0.16)],
    "uang": [("u", 0.20), ("a", 0.75), ("ng", 0.16)],
    "ueng": [("u", 0.20), ("e", 0.75), ("ng", 0.16)],
    # ü 介音
    "ve":  [("v", 0.25), ("ee", 0.95)],     # ü + ê [yɛ]
    "van": [("v", 0.20), ("ee", 0.75), ("n", 0.16)],    # ü + ê + n [yɛn]
    "vn":  [("v", 0.95), ("n", 0.16)],
}

# ----------------------------------------------------------------------------
# 声母合成参数
# ----------------------------------------------------------------------------
INITIAL_SPECS = {
    # 塞音：closure(闭塞) + burst(爆破) + aspiration(送气)
    "b": dict(kind="stop", dur=0.045, closure=0.026, burst_dur=0.006, burst_fc=1200, burst_bw=1200, asp_dur=0.013, asp_rms=0.05),
    "p": dict(kind="stop", dur=0.085, closure=0.028, burst_dur=0.006, burst_fc=1200, burst_bw=1200, asp_dur=0.051, asp_rms=0.10),
    "d": dict(kind="stop", dur=0.045, closure=0.024, burst_dur=0.006, burst_fc=3800, burst_bw=2200, asp_dur=0.015, asp_rms=0.05),
    "t": dict(kind="stop", dur=0.085, closure=0.026, burst_dur=0.006, burst_fc=3800, burst_bw=2200, asp_dur=0.053, asp_rms=0.10),
    "g": dict(kind="stop", dur=0.050, closure=0.028, burst_dur=0.008, burst_fc=2000, burst_bw=1400, asp_dur=0.014, asp_rms=0.05),
    "k": dict(kind="stop", dur=0.090, closure=0.030, burst_dur=0.008, burst_fc=2000, burst_bw=1400, asp_dur=0.052, asp_rms=0.10),
    # 擦音：bands = [(峰频 Hz, 带宽 Hz, 相对增益), ...] 多峰叠加（真实擦音一般 2–3 个谱峰，单带通听起来太“哨”）
    "f": dict(kind="fric", dur=0.060, fc=4500, bw=4500, rms=0.028,
              bands=[(2400, 2400, 0.7), (4800, 4000, 1.0), (7600, 3000, 0.35)]),
    "h": dict(kind="fric", dur=0.050, fc=1400, bw=2000, rms=0.022, lp=2600),   # h[ x ]：更轻、更“呼气”，2.6 kHz 低通把宽带高通裙边压掉
    "x": dict(kind="fric", dur=0.055, fc=4000, bw=1700, rms=0.032,
              bands=[(3500, 1200, 1.0), (4900, 1400, 0.55), (6400, 1700, 0.22)]),
    "sh": dict(kind="fric", dur=0.060, fc=3100, bw=1100, rms=0.036,
               bands=[(2400, 900, 1.0), (3300, 1000, 0.75), (4400, 1300, 0.30)]),
    "s": dict(kind="fric", dur=0.060, fc=6800, bw=2200, rms=0.032,
              bands=[(5000, 2400, 0.6), (7000, 2200, 1.0), (9000, 2600, 0.4)]),
    # 塞擦音：burst + fric（dur = burst_dur + fric_dur，末尾不留空洞）
    "j": dict(kind="affric", dur=0.040, burst_dur=0.008, burst_fc=4300, burst_bw=1600, fric_dur=0.032,
              fc=4300, bw=1600, rms=0.030, bands=[(3900, 1300, 1.0), (5400, 1500, 0.5)]),
    "q": dict(kind="affric", dur=0.058, burst_dur=0.008, burst_fc=4300, burst_bw=1600, fric_dur=0.050,
              fc=4300, bw=1600, rms=0.038, bands=[(3900, 1300, 1.0), (5400, 1500, 0.5)]),
    "zh": dict(kind="affric", dur=0.044, burst_dur=0.008, burst_fc=3100, burst_bw=1100, fric_dur=0.036,
               fc=3100, bw=1100, rms=0.030, bands=[(2500, 900, 1.0), (3400, 1000, 0.7)]),
    "ch": dict(kind="affric", dur=0.064, burst_dur=0.008, burst_fc=3100, burst_bw=1100, fric_dur=0.056,
               fc=3100, bw=1100, rms=0.038, bands=[(2500, 900, 1.0), (3400, 1000, 0.7)]),
    "z": dict(kind="affric", dur=0.036, burst_dur=0.008, burst_fc=6800, burst_bw=2200, fric_dur=0.028,
              fc=6800, bw=2200, rms=0.030, bands=[(5200, 2200, 0.6), (7100, 2100, 1.0)]),
    "c": dict(kind="affric", dur=0.054, burst_dur=0.008, burst_fc=6800, burst_bw=2200, fric_dur=0.046,
              fc=6800, bw=2200, rms=0.036, bands=[(5200, 2200, 0.6), (7100, 2100, 1.0)]),
    # 浊辅音
    "m": dict(kind="voiced", dur=0.060, f=[260, 1000, 2400, 3500], bw=[100, 200, 250, 300], amp=0.60, rms=0.08),
    "n": dict(kind="voiced", dur=0.055, f=[270, 1500, 2600, 3600], bw=[110, 200, 250, 300], amp=0.60, rms=0.08),
    "l": dict(kind="voiced", dur=0.050, f=[360, 1150, 2800, 3700], bw=[70, 110, 180, 240], amp=0.85, rms=0.11),
    "r": dict(kind="voiced", dur=0.055, f=[360, 1400, 1900, 3600], bw=[80, 130, 180, 240], amp=0.70, rms=0.11, noise=0.15),
}


# ----------------------------------------------------------------------------
# 协同发音（coarticulation）：元音起点不总是直接从自己的目标音开始，而是从「前一个音」
# 的构音位置滑进来。给每个韵母样本的**开头**按上下文的构音位置各做一版变体（只改开头
# COART_HEAD_S 秒），开头共振峰从前一音的目标出发，按 COART_TAU 的时间常数过渡到本韵母。
# ----------------------------------------------------------------------------
COART_TARGETS = {
    # 元音 → 元音：按上一个韵母的收尾归类
    "open":  [950, 1350, 2950, 3900, 4800],   # a / er 结尾
    "front": [400, 2100, 2900, 3950, 5000],   # i / e / ii 结尾
    "back":  [430, 800, 2680, 3750, 4800],    # u / o 结尾
    "v":     [300, 2050, 2550, 3800, 5000],   # ü 结尾
    "nasal": [280, 1300, 2650, 3800, 4700],   # n / ng 结尾
    # 声母 → 元音：按声母的构音部位（locus）
    "lab":   [250, 800, 2200, 3400, 4600],    # b p m f
    "alv":   [300, 1700, 2600, 3500, 4700],   # d t n l
    "vel":   [300, 1000, 2500, 3300, 4600],   # g k h
    "pal":   [300, 2050, 2800, 3600, 4900],   # j q x zh ch sh r z c s
}
COART_END_CLASS = {"a": "open", "er": "open", "i": "front", "e": "front", "ii": "front",
                   "u": "back", "o": "back", "v": "v", "n": "nasal", "ng": "nasal"}
COART_INITIAL_CLASS = {
    "b": "lab", "p": "lab", "m": "lab", "f": "lab",
    "d": "alv", "t": "alv", "n": "alv", "l": "alv",
    "g": "vel", "k": "vel", "h": "vel",
    "j": "pal", "q": "pal", "x": "pal", "zh": "pal", "ch": "pal", "sh": "pal", "r": "pal",
    "z": "pal", "c": "pal", "s": "pal",
}
COART_HEAD_S = 0.14   # 变体只改韵母开头这么长（必须短于最短的循环起点 0.15 s）
COART_TAU = 0.030     # 共振峰从前一音位置过渡到目标的时间常数（秒）


def final_end_class(fin_name: str):
    """韵母的收尾属于哪一类协同发音上下文（用不了返回 None）。"""
    parts = FINAL_PARTS.get(fin_name)
    if not parts:
        return None
    return COART_END_CLASS.get(parts[-1][0])


# ----------------------------------------------------------------------------
# 合成核心
# ----------------------------------------------------------------------------
def _seed(name: str) -> int:
    return zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF


GLOTTAL_TILT = 1.45   # 声门源谐波幅度 1/k^p（p=2 是 -12 dB/oct；调小一点更亮、更像真唱的高频谐波）


GLOTTAL_OQ = 0.65     # 声门开放相（open quotient）
GLOTTAL_SQ = 2.0      # 速度商（开相 / 闭相 时长比）


def _rosenberg_phases(kmax: int):
    """Rosenberg 声门流速脉冲（开相+闭相）的谐波相位，给声门源一点真实的相位色散。

    全部同相位的余弦叠加是“对称三角脉冲”，波形尖、听起来更“嗡嗡”；
    真人声门脉冲是不对称的（开得快、关得慢），谐波之间有固定相位差 —— 只取相位、不用它的幅度，
    幅度仍按 1/k^GLOTTAL_TILT 控制。
    """
    n = 2048
    p = np.arange(n) / n
    oq = GLOTTAL_OQ
    tp = oq * (GLOTTAL_SQ / (1.0 + GLOTTAL_SQ))     # 开相（flow 上升）时长
    u = np.zeros(n)
    m1 = p < tp
    u[m1] = 0.5 * (1.0 - np.cos(np.pi * p[m1] / tp))
    m2 = (p >= tp) & (p < oq)
    u[m2] = np.cos(np.pi * (p[m2] - tp) / (2.0 * (oq - tp)))
    C = np.fft.rfft(u)
    kmax = max(1, min(kmax, len(C) - 1))
    return np.angle(C[1:kmax + 1])


def _glottal_source(n: int, f0: float, sr: int = SR) -> np.ndarray:
    """声门脉冲源：谐波幅度 1/k^GLOTTAL_TILT，相位取自 Rosenberg 声门脉冲。"""
    t = np.arange(n) / sr
    kmax = max(1, int(0.45 * sr / f0))
    ph = _rosenberg_phases(kmax)
    y = np.zeros(n)
    for k in range(1, kmax + 1):
        y += (1.0 / (k ** GLOTTAL_TILT)) * np.cos(2.0 * np.pi * k * f0 * t + ph[k - 1])
    y -= y.mean()
    return y


def _smooth(arr: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k) | 1)
    w = np.hanning(k + 2)[1:-1]
    w /= w.sum()
    pad = k // 2
    return signal.fftconvolve(np.pad(arr, (pad, pad), mode="edge"), w, mode="valid")   # FFT 卷积：快 10 倍


def _formant_tracks(parts, n: int, sr: int, smooth_ms: float = 28.0, onset_from=None):
    """把若干 (目标音, 秒) 控制点插值成逐采样共振峰轨迹。

    onset_from 不为 None 时（只合成韵母开头的一小段时用）：开头共振峰从 onset_from 的目标
    指数过渡到本韵母的目标（协同发音），过渡时间常数 COART_TAU。
    注意 pos 按「整个韵母的总时长」归一化，所以 n 只截开头一段也能得到同一条轨迹。
    """
    total = sum(d for _, d in parts)
    names = [nm for nm, _ in parts]
    # 控制点：每段的大部分时间保持在目标值（平台），只在段与段的交界处做 ±w 的过渡（w = min(50 ms, 段长的 30%)）。
    # 旧版是按段中点做线性插值：多段韵母的共振峰在整段里一直斜着走（三角形），几乎到不了目标值，
    # 循环区里也在缓慢变化 → 长音的音色不稳、元音不到位。
    starts, t = [], 0.0
    for _, d in parts:
        starts.append(t)
        t += d
    ws = [min(0.05, 0.30 * d) for _, d in parts]
    xs, idxs = [0.0], [0]
    for i in range(len(parts)):
        end = starts[i] + parts[i][1]
        xi = (end - ws[i]) / total
        if xi > xs[-1]:
            xs.append(xi)
            idxs.append(i)
        if i + 1 < len(parts):
            xn = min(1.0, (end + ws[i + 1]) / total)
            if xn > xs[-1]:
                xs.append(xn)
                idxs.append(i + 1)
    if xs[-1] < 1.0:
        xs.append(1.0)
        idxs.append(len(parts) - 1)
    xs = np.asarray(xs)
    idxs = np.asarray(idxs)
    pos = (np.arange(n) / sr) / total
    nf = len(VOWEL_TARGETS[names[0]]["f"])
    F = np.zeros((nf, n))
    BW = np.zeros((nf, n))
    for j in range(nf):
        vals = np.asarray([VOWEL_TARGETS[nm]["f"][j] for nm in names])[idxs]
        F[j] = np.interp(pos, xs, vals)
        vals_bw = np.asarray([VOWEL_TARGETS[nm]["bw"][j] for nm in names])[idxs]
        BW[j] = np.interp(pos, xs, vals_bw)
    vals_a = np.asarray([VOWEL_TARGETS[nm]["amp"] for nm in names])[idxs]
    A = np.interp(pos, xs, vals_a)
    k = int(smooth_ms * 1e-3 * sr)
    for j in range(nf):
        F[j] = _smooth(F[j], k)
        BW[j] = _smooth(BW[j], k)
    A = _smooth(A, k)
    if onset_from is not None:
        w = np.exp(-(np.arange(n) / sr) / COART_TAU)
        for j in range(nf):
            F[j] = F[j] + (float(onset_from[j]) - F[j][0]) * w
    return F, BW, A


def _cascade(x: np.ndarray, F: np.ndarray, BW: np.ndarray, sr: int = SR, block: int = 240) -> np.ndarray:
    """时变级联共振峰滤波（每 5 ms 更新一次系数，状态连续）。"""
    n = len(x)
    y = x.astype(np.float64)
    for j in range(F.shape[0]):
        out = np.empty(n)
        zi = np.zeros(2)
        for i0 in range(0, n, block):
            i1 = min(n, i0 + block)
            mid = (i0 + i1) // 2
            A, a = resonator_coeffs(float(F[j][mid]), float(BW[j][mid]), sr)
            out[i0:i1], zi = signal.lfilter([A], a, y[i0:i1], zi=zi)
        y = out
    return y


def _final_wave(name: str, parts, n: int, f0: float, sr: int, breath_db: float, onset_from=None):
    """韵母的 voiced + 气声 波形（未做首尾淡入淡出和归一）。n 可以只是开头一小段。"""
    rng = np.random.default_rng(_seed("final:" + name))
    F, BW, A = _formant_tracks(parts, n, sr, onset_from=onset_from)
    src = _glottal_source(n, f0, sr)
    voiced = _cascade(src, F, BW, sr)
    voiced = np.diff(voiced, prepend=voiced[0])          # 唇辐射（+6 dB/oct）
    noise = _cascade(rng.standard_normal(n), F, BW, sr)
    noise = np.diff(noise, prepend=noise[0])
    # 气声要限定在低频段：自然的气声集中在共振峰一带、高频快速滚降；白噪声经共振峰+嘴辐射之后
    # 3–12 kHz 还是一片平坦的"嘶"声（实测 6–12 kHz 频带里噪声占比只比谐波低 3 dB）。
    # 用 4 阶低通（3.5 kHz）把高频滚降下去，只保留贴近元音音色的一段气声。
    for _ in range(2):
        noise = filt(noise, *biquad("lowpass", sr, 3500.0, 0.707))
    # 按声门开合调制气声：声门打开时漏气多、闭合时几乎不漏 → 是“气息”而不是持续的白噪“嘶”声
    w = np.abs(voiced)
    w = _smooth(w, int(0.004 * sr))
    w = w / (np.percentile(w, 95) + 1e-12)
    w = np.clip(w, 0.0, 1.2)
    noise = noise * (0.45 + 0.55 * w)
    noise *= (rms(voiced) + 1e-12) / (rms(noise) + 1e-12) * db_to_lin(breath_db)  # 气声
    return (voiced + noise) * A


def synth_final(name: str, parts, f0: float = DEFAULT_F0, sr: int = SR, breath_db: float = BREATH_NOISE_DB):
    """合成一个韵母样本，返回 (波形, loop_start 秒, loop_end 秒, 归一化系数)。"""
    total = sum(d for _, d in parts)
    n = int(round(total * sr))
    y = _final_wave(name, parts, n, f0, sr, breath_db)
    fade(y, int(0.008 * sr), int(0.030 * sr))
    scale = 0.12 / (rms(y) + 1e-12)                       # 统一 RMS
    y = y * scale

    # 循环区间：取最长的一段（主元音）去掉两端过渡
    primary = max(parts, key=lambda p: p[1])
    p0 = sum(d for _, d in parts[: parts.index(primary)])
    p1 = p0 + primary[1]
    margin = 0.15
    ls = p0 + margin
    le = p1 - margin
    if le - ls < 0.12:  # 兜底
        mid = (p0 + p1) / 2.0
        ls, le = mid - 0.08, mid + 0.08
    n_periods = max(2, round((le - ls) * f0))
    le = ls + n_periods / f0                             # 循环长度取整数个周期，避免接缝爆音
    return y, float(ls), float(min(le, total - 1e-3)), float(scale)


def synth_final_head(name: str, parts, onset_from, f0: float = DEFAULT_F0, sr: int = SR,
                     breath_db: float = BREATH_NOISE_DB, scale: float = 1.0,
                     head_s: float = COART_HEAD_S) -> np.ndarray:
    """协同发音变体：只合成韵母开头 head_s 秒，共振峰先从 onset_from 的位置过渡进来。"""
    n = int(round(head_s * sr))
    n = max(240, (n // 240) * 240)                       # 对齐 _cascade 的分块
    y = _final_wave(name, parts, n, f0, sr, breath_db, onset_from=onset_from)
    fade(y, int(0.008 * sr), 0)
    return y * scale


# 多音高声库：在 5 个音高上各合成一套韵母样本（约相隔 5 个半音，覆盖 G3–E5 歌域）。
# 渲染时按音符音高选最近的样本，PSOLA 只需要变调 ≤ 2.6 个半音 →
# 谐波在共振峰上的采样误差从单音高时的 3–13 dB 降到 1–3 dB（测过）。
# 这些数值是按 DEFAULT_F0=392 Hz 定的；改 --f0 时按比例整体缩放。
VOICE_PITCHES = (196.0, 265.0, 359.0, 486.0, 659.0)


def pitch_set(f0: float = DEFAULT_F0) -> list:
    """声库要合成的音高网格（相对 f0 缩放，保证默认 f0=392 时就是 VOICE_PITCHES）。"""
    k = float(f0) / DEFAULT_F0
    return [round(p * k, 1) for p in VOICE_PITCHES]


INITIAL_VARIANTS = 3   # 每个清声母的噪声素材变体数（避免每个字都是逐样本同一段噪声）


def synth_initial(name: str, spec: dict, f0: float = DEFAULT_F0, sr: int = SR, variant: int = 0) -> np.ndarray:
    rng = np.random.default_rng(_seed(f"init:{name}:{variant}"))
    kind = spec["kind"]
    dur = spec["dur"]
    n = int(round(dur * sr))
    t = np.arange(n) / sr

    if kind == "voiced":
        src = _glottal_source(n, f0, sr)
        F = np.tile(np.asarray(spec["f"], dtype=float)[:, None], (1, n))
        BW = np.tile(np.asarray(spec["bw"], dtype=float)[:, None], (1, n))
        y = _cascade(src, F, BW, sr)
        y = np.diff(y, prepend=y[0])
        if spec.get("noise", 0.0) > 0:
            nz = _cascade(rng.standard_normal(n), F, BW, sr)
            nz = np.diff(nz, prepend=nz[0])
            nz *= (rms(y) + 1e-12) / (rms(nz) + 1e-12)
            y = y + spec["noise"] * nz
        y *= spec.get("amp", 1.0)
        fade(y, int(0.006 * sr), int(0.012 * sr))
        y *= spec["rms"] / (rms(y) + 1e-12)
        return y

    def noise_band(dur_s, fc, bw):
        m = max(8, int(round(dur_s * sr)))
        nz = rng.standard_normal(m)
        b, a = biquad("bandpass", sr, fc, max(0.3, fc / bw))
        nz = filt(nz, b, a)
        return nz / (rms(nz) + 1e-12)

    def noise_bands(dur_s, bands):
        """多峰噪声：几个带通叠加（峰位 ±5%、增益 ±15% 的抖动 → 每次发齿音不完全一样）。"""
        m = max(8, int(round(dur_s * sr)))
        nz = rng.standard_normal(m)
        out = np.zeros(m)
        for fc, bw, g in bands:
            fc = fc * rng.uniform(0.95, 1.05)
            b, a = biquad("bandpass", sr, fc, max(0.3, fc / bw))
            out += g * rng.uniform(0.85, 1.15) * filt(nz, b, a)
        return out / (rms(out) + 1e-12)

    y = np.zeros(n)
    if kind == "stop":
        nb = int(round(spec["burst_dur"] * sr))
        b0 = int(round(spec["closure"] * sr))
        burst = noise_band(spec["burst_dur"], spec["burst_fc"], spec["burst_bw"]) * np.linspace(0.2, 1.0, nb) ** 2
        i1 = min(n, b0 + nb)
        y[b0:i1] += 0.35 * burst[: i1 - b0]
        na = max(8, int(round(spec["asp_dur"] * sr)))
        i1 = min(n, b0 + nb + na)
        asp = noise_band(spec["asp_dur"], 1400.0, 2400.0) * np.exp(-np.linspace(0, 3.5, na))
        y[b0 + nb:i1] += spec["asp_rms"] / 0.1 * 0.22 * asp[: i1 - (b0 + nb)]
    elif kind == "affric":
        nb = int(round(spec["burst_dur"] * sr))
        burst = noise_band(spec["burst_dur"], spec["burst_fc"], spec["burst_bw"]) * np.linspace(0.4, 1.0, nb) ** 2
        y[: min(n, nb)] += 0.30 * burst[: min(n, nb)]
        nf = int(round(spec["fric_dur"] * sr))
        fric = noise_bands(spec["fric_dur"], spec["bands"]) if spec.get("bands") \
            else noise_band(spec["fric_dur"], spec["fc"], spec["bw"])
        env = np.ones(nf)
        ra = max(8, int(min(0.016, 0.35 * spec["fric_dur"]) * sr))   # 渐起/渐落（原来固定 12/10 ms，边缘太硬）
        env[:ra] = np.sin(np.linspace(0, np.pi / 2, ra)) ** 2
        env[-ra:] = np.cos(np.linspace(0, np.pi / 2, ra)) ** 2
        fric = fric * env
        i1 = min(n, nb + nf)
        y[nb:i1] += fric[: i1 - nb] * 0.9
    elif kind == "fric":
        nz = noise_bands(dur, spec["bands"]) if spec.get("bands") else noise_band(dur, spec["fc"], spec["bw"])
        if spec.get("lp"):
            nz = filt(nz, *biquad("lowpass", sr, spec["lp"], 0.707))
        env = np.ones(n)
        a = max(8, int(min(0.022, 0.35 * dur) * sr))                 # 22 ms 的柔和渐起渐落（自然齿音 10–30 ms）
        env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
        env[-a:] = np.cos(np.linspace(0, np.pi / 2, a)) ** 2
        y = nz * env
    else:
        raise ValueError(kind)

    fade(y, int(0.002 * sr), int(0.008 * sr))
    y *= spec.get("rms", 0.07) / (rms(y) + 1e-12)
    # 限制爆破音尖峰，避免比元音峰值还高出一倍多
    pk = np.abs(y).max()
    if pk > 0.35:
        y *= 0.35 / pk
    return y


# ----------------------------------------------------------------------------
# 构建 / 加载
# ----------------------------------------------------------------------------
def spec_signature(f0: float = DEFAULT_F0, breath_db: float = BREATH_NOISE_DB) -> str:
    """声库生成参数的签名：合成器改了音色/声母参数后，旧的内置声库能自动发现并重建。"""
    key = repr((FINAL_PARTS, INITIAL_SPECS, VOWEL_TARGETS, float(breath_db), float(f0), INITIAL_VARIANTS,
                COART_TARGETS, COART_END_CLASS, COART_INITIAL_CLASS, COART_HEAD_S, COART_TAU,
                GLOTTAL_TILT, GLOTTAL_OQ, GLOTTAL_SQ, VOICE_PITCHES))
    return f"{zlib.crc32(key.encode('utf-8')):08x}"


def build_voicebank(out_dir: str, f0: float = DEFAULT_F0, sr: int = SR, breath_db: float = BREATH_NOISE_DB) -> dict:
    os.makedirs(os.path.join(out_dir, "finals"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "initials"), exist_ok=True)
    pitches = pitch_set(f0)
    manifest = {"sr": sr, "f0": float(f0), "pitches": pitches, "source": "builtin", "breath_db": float(breath_db),
                "signature": spec_signature(f0, breath_db), "finals": {}, "initials": {}}

    for name, parts in FINAL_PARTS.items():
        per_pitch = {}
        for pf in pitches:
            y, ls, le, scale = synth_final(name, parts, pf, sr, breath_db=breath_db)
            rel = f"finals/{name}__{pf:g}.wav"
            write_wav(os.path.join(out_dir, rel), y, sr, bits=16)
            heads = {}
            for cls, tgt in COART_TARGETS.items():
                yh = synth_final_head(name, parts, tgt, pf, sr, breath_db, scale)
                hrel = f"finals/{name}__{pf:g}__{cls}.wav"
                write_wav(os.path.join(out_dir, hrel), yh, sr, bits=16)
                heads[cls] = hrel
            per_pitch[f"{pf:.1f}"] = dict(file=rel, dur=round(len(y) / sr, 4),
                                          loop_start=round(ls, 4), loop_end=round(le, 4),
                                          heads=heads, head_s=COART_HEAD_S)
        manifest["finals"][name] = dict(pitches=per_pitch)
    for name, spec in INITIAL_SPECS.items():
        voiced = spec["kind"] == "voiced"
        nvar = 1 if voiced else INITIAL_VARIANTS
        rels = []
        for v in range(nvar):
            y = synth_initial(name, spec, f0, sr, variant=v)
            rel = f"initials/{name}.wav" if v == 0 else f"initials/{name}_{v}.wav"
            write_wav(os.path.join(out_dir, rel), y, sr, bits=16)
            rels.append(rel)
        manifest["initials"][name] = dict(file=rels[0], variants=rels, dur=round(len(y) / sr, 4),
                                          voiced=voiced, kind=spec["kind"])

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    return manifest


class Voicebank:
    """声库加载器。支持多音高（manifest 里有 "pitches" 和 finals[name]["pitches"]）和旧的单音高格式。"""

    def __init__(self, bank_dir: str):
        path = os.path.join(bank_dir, "manifest.json")
        with open(path, "r", encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        self.dir = bank_dir
        self.sr = int(self.manifest["sr"])
        self.f0 = float(self.manifest["f0"])
        self.pitches = sorted(float(p) for p in (self.manifest.get("pitches") or [self.f0]))
        self._cache = {}
        self.finals = {}
        for name in self.manifest["finals"]:
            self.finals[name] = self.final(name)      # 默认音高（最接近 f0 的一套），兼容旧接口
        self.initials = {}
        for name, info in self.manifest["initials"].items():
            xs = [_read_mono(os.path.join(bank_dir, f))[0] for f in (info.get("variants") or [info["file"]])]
            x = xs[0]
            self.initials[name] = dict(x=x, xs=xs, dur=len(x) / self.sr, voiced=bool(info["voiced"]), kind=info.get("kind", ""))

    def _pick_pitch(self, midi):
        hz = self.f0 if midi is None else float(midi_to_hz(midi))
        return min(self.pitches, key=lambda p: abs(np.log2(hz / p)))

    def final(self, name: str, midi=None) -> dict:
        """取这个韵母在音符音高上的样本（选最近的音高库；懒加载并缓存）。"""
        key = (name, midi)
        if key in self._cache:
            return self._cache[key]
        info_all = self.manifest["finals"][name]
        per = info_all.get("pitches")
        if per:                                        # 多音高声库
            want = self._pick_pitch(midi)
            k = min(per, key=lambda s: abs(float(s) - want))
            info = per[k]
            pitch = float(k)
        else:                                          # 单音高一录好的声库（source: custom）
            info = info_all
            pitch = self.f0
        ck = (name, pitch)
        if ck in self._cache:
            self._cache[key] = self._cache[ck]
            return self._cache[ck]
        x, sr = _read_mono(os.path.join(self.dir, info["file"]))
        if sr != self.sr:
            raise ValueError(f"voicebank sample rate mismatch in {info['file']}: {sr} != {self.sr}")
        heads = {}
        for cls, rel in (info.get("heads") or {}).items():
            xh, sr_h = _read_mono(os.path.join(self.dir, rel))
            if sr_h != self.sr:
                raise ValueError(f"voicebank sample rate mismatch in {rel}: {sr_h} != {self.sr}")
            n = min(len(xh), len(x))
            y = x.copy()
            y[:n] = xh[:n]
            nxf = min(int(0.020 * self.sr), n)        # 末尾 20 ms 交叉回默认样本
            w = np.sin(np.linspace(0.0, np.pi / 2, nxf)) ** 2
            y[n - nxf:n] = xh[n - nxf:n] * (1.0 - w) + x[n - nxf:n] * w
            heads[cls] = y
        d = dict(x=x, dur=len(x) / sr, loop_start=info["loop_start"], loop_end=info["loop_end"],
                 heads=heads, f0=pitch)
        self._cache[ck] = d
        self._cache[key] = d
        return d

    def summary(self) -> str:
        return (f"voicebank: {self.dir}\n  sr={self.sr} Hz  f0={self.f0:.2f} Hz  "
                f"pitches={', '.join(f'{p:g}' for p in self.pitches)}\n"
                f"  finals({len(self.finals)}): {' '.join(self.finals)}\n"
                f"  initials({len(self.initials)}): {' '.join(self.initials)}")


def _read_mono(path: str):
    from .dsp import read_wav
    x, sr = read_wav(path)
    return x.mean(axis=1), sr
