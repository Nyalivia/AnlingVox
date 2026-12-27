"""TD-PSOLA：按基音标记重排 Hann 窗颗粒，实现任意音高轨迹 + 任意时长（含循环）。"""
from __future__ import annotations

import numpy as np

from .dsp import SR


def make_time_map(dur: float, length: float, loop_start: float, loop_end: float):
    """返回 u(t)：把输出时间 t∈[0,dur] 映射到源采样时间 u∈[0,length]。

    - 开头 [0, loop_start] 与结尾 [loop_end, length] 原速播放（保留韵头/韵尾过渡）；
    - 中间主元音段：dur 不够长就压缩，太长就循环（采样器 loop，循环长度取整数个周期）；
    - dur 太短（连头尾都放不下）就整体线性压缩。
    """
    head = loop_start
    tail = length - loop_end
    loop_len = loop_end - loop_start

    if dur < head + tail + 0.03:
        def u_lin(t):
            return np.clip(np.asarray(t, dtype=float) / dur, 0.0, 1.0) * length
        return u_lin

    nuc = dur - head - tail
    n_cycles = nuc / loop_len
    m_full = np.floor(n_cycles)
    rem = nuc - m_full * loop_len

    def u(t):
        t = np.asarray(t, dtype=float)
        out = np.empty_like(t)
        m_head = t < head
        m_tail = t >= dur - tail
        m_nuc = ~(m_head | m_tail)
        out[m_head] = t[m_head]
        out[m_tail] = loop_end + (t[m_tail] - (dur - tail))
        off = t[m_nuc] - head
        if n_cycles <= 1.0:
            out[m_nuc] = loop_start + off * (loop_len / nuc)
        else:
            uu = np.empty_like(off)
            full = off < m_full * loop_len
            uu[full] = loop_start + (off[full] % loop_len)
            rest = off[~full]
            if len(rest):
                if rem > 1e-6:
                    # 最后一个不完整的循环：从 loop_end-rem 线性走到 loop_end
                    uu[~full] = (loop_end - rem) + rest * (rem / max(rem, 1e-9))
                else:
                    uu[~full] = loop_end
            out[m_nuc] = uu
        return np.clip(out, 0.0, length)

    return u


def psola(x: np.ndarray, f0_src: float, dur: float, f0_fn, u_fn, sr: int = SR):
    """把源信号 x 渲染成时长 dur 秒的输出。

    f0_fn(t) -> Hz   目标音高轨迹（t 为输出时间）
    u_fn(t)  -> 秒   输出时间 → 源时间 的映射（见 make_time_map）
    """
    P = sr / f0_src                         # 源基音周期（采样）
    Lw = int(round(2 * P))                  # 2 个周期的 Hann 窗
    win = np.hanning(Lw)
    half = Lw // 2
    pad = Lw
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad)])

    n_out = int(round(dur * sr)) + Lw + 4
    out = np.zeros(n_out)

    # 输出颗粒中心：间隔 = 目标周期
    centers = []
    t = 0.0
    n_src = len(xp)
    while t < dur:
        centers.append(t)
        step = 1.0 / float(f0_fn(t))        # 目标周期（秒）
        t += max(step, 24.0 / sr)            # 1 个周期至少 24 采样，防呆
    centers = np.asarray(centers)
    if len(centers) == 0:
        return np.zeros(int(round(dur * sr)))

    us = u_fn(centers)
    marks = np.round(us * sr / P).astype(int)        # 取最近的源基音标记

    for tc, k in zip(centers, marks):
        c = k * P + pad
        i0 = int(round(c - half))
        if i0 < 0 or i0 + Lw > n_src:
            continue
        j0 = int(round(tc * sr)) - half
        a = max(j0, 0)
        b = min(j0 + Lw, n_out)
        if b <= a:
            continue
        out[a:b] += xp[i0:i0 + Lw][a - j0:b - j0] * win[a - j0:b - j0]

    # 重叠补偿：Hann 窗在间隔 Δ 上的叠加增益 ≈ P/Δ
    if len(centers) > 1:
        avg_step = (centers[-1] - centers[0]) / (len(centers) - 1) * sr
        out *= avg_step / P
    return out[: int(round(dur * sr))]


def identity_map(length: float, dur: float):
    """原速映射（用于辅音等短样本）：u(t)=t，超出长度则截断。"""
    def u(t):
        return np.clip(np.asarray(t, dtype=float), 0.0, max(0.0, length - 1e-4))
    return u
