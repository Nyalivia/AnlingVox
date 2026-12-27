#!/usr/bin/env python3
"""渲染结果自检：用自相关（抛物线插值）逐音符测音高，和乐谱对比。

用法：
    python tools/check_render.py 乐谱.txt 人声.wav
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anlingvox.dsp import midi_to_name, read_wav, rms  # noqa: E402
from anlingvox.score import song_from_file  # noqa: E402


def f0_est(seg, sr, fmin=110.0, fmax=1100.0):
    """归一化自相关 + 抛物线插值，返回 (f0 Hz, 置信度)。"""
    seg = np.asarray(seg, dtype=float)
    seg = seg - seg.mean()
    n = len(seg)
    if n < 256 or rms(seg) < 1e-5:
        return 0.0, 0.0
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(seg * np.hanning(n), nfft)
    ac = np.fft.irfft(np.abs(F) ** 2)[:n]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(sr / fmax), int(sr / fmin)
    k = lo + int(np.argmax(ac[lo:hi]))
    dk = 0.0
    if 0 < k < n - 1:
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        dk = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    return sr / (k + dk), float(ac[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("wav")
    ap.add_argument("--tol", type=float, default=50.0, help="容忍误差（音分）")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    x, sr = read_wav(args.wav)
    x = x.mean(axis=1)
    song = song_from_file(args.score)
    notes = [n for n in song.notes if not n.rest]

    errs, confs = [], []
    n_ok = 0
    scored = 0   # 参与统计的音符（≥ 0.3 s，避开滑音/辅音占比过大的短音）
    for n in notes:
        seg = x[int(n.start * sr): int((n.start + n.dur) * sr)]
        if len(seg) < 2048:
            continue
        # 取后半段（避开起音滑音/辅音）；长音受颤音影响取中段平均
        if n.dur > 0.6:
            a, b = int(0.30 * len(seg)), int(0.90 * len(seg))
        else:
            a, b = int(0.55 * len(seg)), len(seg)
        w = seg[a:b]
        if len(w) > 9600:
            w = w[len(w) // 2 - 4800: len(w) // 2 + 4800]
        if n.dur < 0.3:
            continue
        scored += 1
        f0, conf = f0_est(w, sr)
        if conf < 0.6 or f0 <= 0:
            errs.append((n, None, conf))
            continue
        cents = (69 + 12 * np.log2(f0 / 440.0) - n.midi) * 100.0
        errs.append((n, cents, conf))
        confs.append(conf)
        if abs(cents) <= args.tol:
            n_ok += 1
    valid = [(n, c, k) for n, c, k in errs if c is not None]
    ac = np.array([c for _, c, _ in valid])
    print(f"音符 {len(notes)} 个，其中 ≥0.3s 参与音高统计的 {scored} 个，有效测得 {len(valid)} 个；"
          f"误差 ≤ {args.tol:g} 音分：{n_ok}/{scored} ({100.0*n_ok/max(scored,1):.1f}%)")
    if len(ac):
        print(f"误差统计: 中位 |err| = {np.median(np.abs(ac)):.1f} 音分, "
              f"|err| ≤ 25c: {np.mean(np.abs(ac) <= 25)*100:.1f}%, 均值 = {ac.mean():+.1f} 音分")
    print(f"信号: 时长 {len(x)/sr:.2f}s, RMS={rms(x):.4f}, 峰值={20*np.log10(np.abs(x).max()+1e-12):.2f} dBFS, "
          f"削波采样数={int(np.sum(np.abs(x) >= 0.999))}")
    if args.verbose:
        bad = [(n, c, k) for n, c, k in errs if c is None or abs(c) > args.tol]
        for n, c, k in bad[:40]:
            cs = "  --  " if c is None else f"{c:+7.1f}c"
            print(f"  {n.start:7.2f}s {midi_to_name(n.midi):4s} {n.lyric:6s} dur={n.dur:.3f} err={cs} conf={k:.2f}")


if __name__ == "__main__":
    main()
