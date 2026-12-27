"""后期处理链：EQ → 共振峰偏移 → 压缩 → 饱和 → 合唱 → 混响 → 归一化；以及与伴奏混音。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .dsp import (SR, biquad, chorus, compressor, db_to_lin, de_esser, filt, formant_shift, limiter, make_reverb_ir,
                  normalize_peak, normalize_rms, read_wav, reverb, rms)


@dataclass
class PostParams:
    eq: bool = True
    comp: bool = True
    saturate: bool = True
    drive: float = 1.6            # 饱和驱动
    chorus_mix: float = 0.18
    reverb_mix: float = 0.22
    reverb_t60: float = 1.8
    formant_shift: float = 1.0    # >1 共振峰上移（更“嫩”），<1 下移（更“熟”）
    vocal_rms_in: float = -20.0   # 进链前的 RMS 归一化电平
    chorus_on: bool = True
    deess: bool = True            # 动态齿音抑制（6–9 kHz 突发压掉 8–12 dB）
    deess_threshold_db: float = -28.0


def post_chain(mono: np.ndarray, sr: int = SR, p: PostParams | None = None) -> np.ndarray:
    """单声道干声 → 立体声处理结果（float64，[n, 2]，峰值归一到 -1 dBFS）。"""
    p = p or PostParams()
    x = normalize_rms(np.asarray(mono, dtype=np.float64), p.vocal_rms_in)

    # 1) 高通（两级）
    x = filt(x, *biquad("highpass", sr, 70.0, 0.707))
    x = filt(x, *biquad("highpass", sr, 70.0, 0.707))

    # 2) EQ
    if p.eq:
        x = filt(x, *biquad("lowshelf", sr, 200.0, 0.707, 2.0))
        x = filt(x, *biquad("peak", sr, 400.0, 1.0, -2.0))
        x = filt(x, *biquad("peak", sr, 3200.0, 1.2, 3.0))
        x = filt(x, *biquad("highshelf", sr, 9000.0, 0.707, 4.0))

    # 3) 共振峰偏移（角色化）
    if abs(p.formant_shift - 1.0) > 1e-4:
        x = formant_shift(x, sr, p.formant_shift)

    # 4) 压缩
    if p.comp:
        x = compressor(x, sr, threshold_db=-24.0, ratio=3.0, attack_ms=5.0, release_ms=120.0, makeup_db=4.0)

    # 5) 饱和
    if p.saturate and p.drive > 0:
        x = np.tanh(p.drive * x) / p.drive
        x = normalize_rms(x, -18.0)

    # 5.5) 去齿音：s/sh/c/ch/z/zh/x/j/q 的噪声突发原本只比元音低 ~10 dB，
    #      经压缩（把元音压下去、补偿再抬起来）和 9 kHz 高架提升后几乎和元音一样响 → 每个字一声"呲"。
    if p.deess:
        x = de_esser(x, sr, threshold_db=p.deess_threshold_db)

    # 6) 立体声合唱
    if p.chorus_on and p.chorus_mix > 0:
        st = chorus(x, sr, mix=p.chorus_mix)
    else:
        st = np.stack([x, x], axis=1)

    # 7) 卷积混响
    if p.reverb_mix > 0:
        ir = make_reverb_ir(sr, t60=p.reverb_t60)
        wet = reverb(st, ir)
        pre = rms(st)
        post = rms(wet)
        if post > 1e-9:
            wet *= pre / post
        st = st + p.reverb_mix * wet

    return normalize_peak(st, -1.0)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = np.gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    return signal.resample_poly(x, up, down, axis=0)


def mix_with_accompaniment(vocal_st: np.ndarray, sr: int, acc: np.ndarray, acc_sr: int,
                           vocal_gain_db: float = -3.0, acc_gain_db: float = 0.0,
                           out_peak_db: float = -1.0, master_drive_db: float = 2.0) -> np.ndarray:
    """把处理后的人声（立体声）和伴奏相加：人声 RMS 相对伴奏 RMS 设一个增益，前视限幅前先推 master_drive_db。"""
    if acc_sr != sr:
        acc = resample(acc, acc_sr, sr)
    if acc.ndim == 1:
        acc = acc[:, None]
    if acc.shape[1] == 1:
        acc = np.repeat(acc, 2, axis=1)
    n = max(len(vocal_st), len(acc))
    out = np.zeros((n, 2))
    out[: len(acc)] += acc * db_to_lin(acc_gain_db)
    nv = len(vocal_st)
    acc_r = rms(acc[:nv]) if len(acc) >= nv else rms(acc)
    v_r = rms(vocal_st)
    gain = (acc_r * db_to_lin(vocal_gain_db)) / max(v_r, 1e-9)
    out[:nv] += vocal_st * gain
    return limiter(out * db_to_lin(master_drive_db), sr, ceiling_db=out_peak_db, release_ms=30.0)
