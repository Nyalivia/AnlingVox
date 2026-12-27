"""TD-PSOLA：按基音标记重排 Hann 窗颗粒，实现任意音高轨迹 + 任意时长（含循环）。"""
from __future__ import annotations

import numpy as np

from .dsp import SR, rms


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
        # 短音符：整体压缩。但采样自带的首尾淡入淡出段必须原速保留，
        # 否则 30 ms 的淡出会被压到 2–3 ms = 一下子切断 = 每字末尾“呲”的爆音。
        h = min(0.012, head)                 # 采样开头淡入段
        t_end = min(0.035, tail)             # 采样结尾淡出段
        if dur > h + t_end + 0.01:
            mid_out = dur - h - t_end
            mid_src = length - h - t_end

            def u_short(t):
                t = np.asarray(t, dtype=float)
                out = np.empty_like(t)
                m1 = t < h
                m3 = t > dur - t_end
                m2 = ~(m1 | m3)
                out[m1] = t[m1]
                out[m2] = h + (t[m2] - h) * (mid_src / mid_out)
                out[m3] = (length - t_end) + (t[m3] - (dur - t_end))
                return np.clip(out, 0.0, length)

            return u_short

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
                    rel = rest - m_full * loop_len   # rest 是相对 head 的偏移，先减掉前面的整数个循环
                    uu[~full] = (loop_end - rem) + rel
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

    # 输出颗粒中心：间隔 = 目标周期
    centers = []
    t = 0.0
    while t < dur:
        centers.append(t)
        step = 1.0 / float(f0_fn(t))
        t += max(step, 24.0 / sr)            # 1 个周期至少 24 采样，防呆
    centers = np.asarray(centers)
    if len(centers) == 0:
        return np.zeros(int(round(dur * sr)))

    # 颗粒窗固定 2 个源周期（经典 TD-PSOLA）：
    # 窗太长（之前按间距自适应加到 3–4 个周期）会让窗谱主瓣变窄，降调时输出的一些谐波正好落在谱零点上
    # （实测 220 Hz 的基波掉到 −28 dB → 听起来高八度）；所以窗长不放大，
    # 降调时 Hann 窗叠加不匀（f0 频率的幅度纹波）改成用窗和归一（wsum）来校正。
    if len(centers) > 1:
        avg_step0 = (centers[-1] - centers[0]) / (len(centers) - 1) * sr
    else:
        avg_step0 = sr / float(f0_fn(0.0))
    Lw = int(round(2 * P))
    half = Lw // 2
    win = np.hanning(Lw)
    pad = Lw
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad)])

    n_out = int(round(dur * sr)) + Lw + 4
    out = np.zeros(n_out)
    wsum = np.zeros(n_out)                          # 窗叠加之和，用来校平幅度纹波

    us = u_fn(centers)
    marks = np.round(us * sr / P).astype(int)        # 取最近的源基音标记

    for tc, k in zip(centers, marks):
        c = k * P + pad - half                      # 颗粒在 xp 里的起点（浮点，做亚采样插值）
        if c < 0 or c + Lw >= len(xp) - 1:
            continue
        base = int(np.floor(c))
        frac = c - base
        grain = ((1.0 - frac) * xp[base:base + Lw] + frac * xp[base + 1:base + Lw + 1]) * win
        # 输出位置也按亚采样精度放置（线性插值到相邻整数采样）：
        # 如果四舍五入到整数采样，颗粒位置 ±0.5 采样的抖动会在每个谐波周围产生宽带边带 = "呲呲" 底噪。
        jf = tc * sr - half
        b = int(np.floor(jf))
        f = jf - b
        for off, wgt in ((b, 1.0 - f), (b + 1, f)):
            if wgt <= 0.0:
                continue
            a = max(off, 0)
            e = min(off + Lw, n_out)
            if e > a:
                out[a:e] += wgt * grain[a - off:e - off]
                wsum[a:e] += wgt * win[a - off:e - off]

    # 重叠补偿（Hann 窗在间隔 Δ 上的叠加增益 ≈ (Lw/2)/Δ），再用窗和 wsum 校平（下限 0.4 防止放大边缘）
    out *= 2.0 * avg_step0 / Lw
    out /= np.maximum(wsum, 0.4)
    out = out[: int(round(dur * sr))]
    r = rms(out)
    if r > 1e-9:
        out *= rms(x) / r
    return out


def identity_map(length: float, dur: float):
    """原速映射（用于辅音等短样本）：u(t)=t，超出长度则截断。"""
    def u(t):
        return np.clip(np.asarray(t, dtype=float), 0.0, max(0.0, length - 1e-4))
    return u
