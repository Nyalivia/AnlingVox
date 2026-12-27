#!/usr/bin/env python3
"""把渲染结果拉成图：振幅直方图 + 频谱图（全曲概览 + 局部放大）+ 高频能量曲线。

用 PIL 直接画（matplotlib 在这台机器上会 Illegal instruction 崩掉）。

用法：
    python tools/analyze_audio.py out/群星下的游荡者_vocal.wav \
        --score scores/群星下的游荡者.txt --outdir out/analysis --name vocal
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy import signal
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anlingvox.dsp import read_wav  # noqa: E402


def font(sz=13):
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:  # 老版本 Pillow
        return ImageFont.load_default()


# 近似 inferno 的色带
_ANCHORS = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                     [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]], float)


def colorize(v01, anchors=_ANCHORS):
    pos = np.linspace(0.0, 1.0, len(anchors))
    r = np.interp(v01, pos, anchors[:, 0])
    g = np.interp(v01, pos, anchors[:, 1])
    b = np.interp(v01, pos, anchors[:, 2])
    return np.stack([r, g, b], -1).astype(np.uint8)


# ----------------------------------------------------------------------------
def plot_histograms(mono, sr, path, title="vocal"):
    W, H = 1500, 520
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f13, f11 = font(15), font(11)

    # 左：振幅直方图（对数 y）
    x0, y0, x1, y1 = 70, 50, 720, 450
    d.rectangle([x0, y0, x1, y1], outline="black")
    cnt, edges = np.histogram(mono, bins=500, range=(-0.6, 0.6))
    h = np.log1p(cnt)
    h = h / max(h.max(), 1)
    for i in range(len(cnt)):
        if cnt[i] == 0:
            continue
        xa = x0 + (x1 - x0) * i / len(cnt)
        xb = x0 + (x1 - x0) * (i + 1) / len(cnt)
        yt = y1 - (y1 - y0) * h[i]
        d.rectangle([xa, yt, xb, y1], fill=(59, 110, 165))
    rms = float(np.sqrt((mono ** 2).mean()))
    pk = float(np.abs(mono).max())
    d.text((x0, 18), f"Amplitude histogram ({title}) — log count", fill="black", font=f13)
    for k in range(-6, 7):
        xv = k * 0.1
        xp = x0 + (x1 - x0) * (xv + 0.6) / 1.2
        d.line([xp, y1, xp, y1 + 5], fill="black")
        d.text((xp - 14, y1 + 8), f"{xv:.1f}", fill="black", font=f11)
    d.text((x0 + 240, y1 + 30), "sample value", fill="black", font=f11)
    info = (f"rms={rms:.4f} ({20*np.log10(rms):+.1f} dBFS)\n"
            f"peak={pk:.3f}\ncrest={20*np.log10(pk/rms):.1f} dB\n"
            f"|x|>0.5: {100*np.mean(np.abs(mono) > 0.5):.2f}%\n"
            f"|x|>=0.999: {int(np.sum(np.abs(mono) >= 0.999))}")
    d.multiline_text((x0 + 14, y0 + 12), info, fill="black", font=f11)

    # 右：10 ms 帧 RMS 直方图
    hop = sr // 100
    n = len(mono) // hop
    fr = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(1))
    db = 20 * np.log10(fr + 1e-9)
    v = db[db > -60]
    x0b, x1b = 820, 1450
    d.rectangle([x0b, y0, x1b, y1], outline="black")
    cnt2, ed2 = np.histogram(v, bins=120)
    h2 = cnt2 / max(cnt2.max(), 1)
    for i in range(len(cnt2)):
        xa = x0b + (x1b - x0b) * i / len(cnt2)
        xb = x0b + (x1b - x0b) * (i + 1) / len(cnt2)
        yt = y1 - (y1 - y0) * h2[i]
        if cnt2[i]:
            d.rectangle([xa, yt, xb, y1], fill=(160, 90, 44))
    d.text((x0b, 18), "10 ms frame RMS, dBFS (frames > -60)", fill="black", font=f13)
    for xv in range(-60, 1, 10):
        xp = x0b + (x1b - x0b) * (xv - ed2[0]) / (ed2[-1] - ed2[0])
        d.line([xp, y1, xp, y1 + 5], fill="black")
        d.text((xp - 12, y1 + 8), f"{xv}", fill="black", font=f11)
    d.text((x0b + 220, y1 + 30), "frame RMS (dBFS)", fill="black", font=f11)
    img.save(path)


# ----------------------------------------------------------------------------
def plot_spectrogram(seg, sr, t0, path, fmax=8000.0, nfft=1024, hop=128, dyn=80.0,
                     title="", notes=None):
    f, t, S = signal.spectrogram(seg, sr, nperseg=nfft, noverlap=nfft - hop, window="hann", mode="magnitude")
    Sdb = 20 * np.log10(S + 1e-9)
    Sdb -= Sdb.max()
    keep = f <= fmax
    Sdb = Sdb[keep]
    v = np.clip((Sdb + dyn) / dyn, 0.0, 1.0)          # (freq, time)
    rgb = colorize(v.T)[::-1]                          # (time, freq) 低频在下
    W, H = 1600, 520
    left, top, right, bottom = 70, 30, 1580, 470
    im = Image.fromarray(rgb).resize((right - left, bottom - top), Image.BILINEAR)
    img = Image.new("RGB", (W, H), "white")
    img.paste(im, (left, top))
    d = ImageDraw.Draw(img)
    f13, f11 = font(15), font(11)
    d.text((left, 6), title, fill="black", font=f13)
    # 轴
    dur = len(seg) / sr
    for frac in np.linspace(0, 1, 9):
        xp = left + (right - left) * frac
        d.line([xp, bottom, xp, bottom + 5], fill="black")
        d.text((xp - 15, bottom + 8), f"{t0 + fc if False else t0 + dur*frac:.1f}", fill="black", font=f11)
    for freq in range(0, int(fmax) + 1, 2000):
        yp = bottom - (bottom - top) * freq / fmax
        d.line([left - 5, yp, left, yp], fill="black")
        d.text((8, yp - 7), f"{freq}", fill="black", font=f11)
    d.text((left + 640, bottom + 30), "time (s)", fill="black", font=f11)
    d.text((8, 400), "Hz", fill="black", font=f11)
    if notes:
        for n in notes:
            if t0 <= n.start <= t0 + dur:
                xp = left + (right - left) * (n.start - t0) / dur
                d.line([xp, top, xp, bottom], fill=(0, 255, 255), width=1)
                d.text((xp + 2, top + 2), n.lyric or "R", fill=(0, 255, 255), font=f11)
    img.save(path)


def plot_hf_energy(mono, sr, t0, t1, path, band=(6000, 16000), notes=None):
    seg = mono[int(t0 * sr): int(t1 * sr)]
    sos = signal.butter(4, band, "bandpass", fs=sr, output="sos")
    hf = signal.sosfiltfilt(sos, seg)
    hop = int(0.005 * sr)
    n = len(hf) // hop
    e = 20 * np.log10(np.sqrt((hf[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    tt = t0 + np.arange(n) * hop / sr
    W, H = 1600, 360
    left, top, right, bottom = 70, 40, 1580, 320
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f13, f11 = font(15), font(11)
    lo, hi = -90.0, 0.0
    d.rectangle([left, top, right, bottom], outline="black")
    pts = []
    for t_, e_ in zip(tt, e):
        xp = left + (right - left) * (t_ - t0) / (t1 - t0)
        yp = bottom - (bottom - top) * (np.clip(e_, lo, hi) - lo) / (hi - lo)
        pts.append((xp, yp))
    if len(pts) > 1:
        d.line(pts, fill=(44, 122, 63), width=1)
    d.text((left, 12), f"HF (6-16 kHz) energy per 5 ms, {t0:.1f}-{t1:.1f}s", fill="black", font=f13)
    for frac in np.linspace(0, 1, 13):
        xp = left + (right - left) * frac
        d.line([xp, bottom, xp, bottom + 4], fill="black")
        d.text((xp - 14, bottom + 6), f"{t0 + (t1-t0)*frac:.1f}", fill="black", font=f11)
    for db in (-80, -60, -40, -20, 0):
        yp = bottom - (bottom - top) * (db - lo) / (hi - lo)
        d.text((30, yp - 7), f"{db}", fill="black", font=f11)
    if notes:
        for nn in notes:
            if t0 <= nn.start <= t1:
                xp = left + (right - left) * (nn.start - t0) / (t1 - t0)
                d.line([xp, top, xp, bottom], fill=(150, 150, 150), width=1)
                d.text((xp + 2, top + 2), nn.lyric or "R", fill=(90, 90, 90), font=f11)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--score", default=None)
    ap.add_argument("--outdir", default="out/analysis")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    name = args.name or os.path.splitext(os.path.basename(args.wav))[0]
    x, sr = read_wav(args.wav)
    mono = x.mean(axis=1)
    notes = None
    if args.score:
        from anlingvox.score import song_from_file
        notes = song_from_file(args.score).notes

    out = lambda fn: os.path.join(args.outdir, f"{name}_{fn}.png")  # noqa: E731
    plot_histograms(mono, sr, out("hist"))
    plot_spectrogram(mono, sr, 0.0, out("spec_overview"), fmax=8000, nfft=2048, hop=1024,
                     title=f"{name}: spectrogram 0-{len(mono)/sr:.0f}s")
    plot_spectrogram(mono[: int(6.0 * sr)], sr, 0.0, out("spec_0-6s"), fmax=8000, nfft=1024, hop=128,
                     title=f"{name}: 0-6 s (first phrase)", notes=notes)
    plot_hf_energy(mono, sr, 0.0, 6.0, out("hf_0-6s"), notes=notes)
    if len(mono) > 38 * sr:
        plot_spectrogram(mono[int(32 * sr): int(38 * sr)], sr, 32.0, out("spec_32-38s"), fmax=8000,
                         nfft=1024, hop=128, title=f"{name}: 32-38 s (verse, low notes)", notes=notes)
    if len(mono) > 90 * sr:
        plot_spectrogram(mono[int(84 * sr): int(90 * sr)], sr, 84.0, out("spec_84-90s"), fmax=8000,
                         nfft=1024, hop=128, title=f"{name}: 84-90 s (long notes, vibrato)", notes=notes)
    print("written to", args.outdir)


if __name__ == "__main__":
    main()
