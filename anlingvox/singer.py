"""拼接合成器：把乐谱里的每个音符渲染成「声母 + 韵母（PSOLA 到目标音高/时长）」，再拼成整首歌的干声。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pinyin as py
from .dsp import SR, midi_to_hz, rms, xcat
from .psola import identity_map, make_time_map, psola


@dataclass
class SingParams:
    sr: int = SR
    vib_depth: float = 0.35      # 颤音深度（半音）
    vib_rate: float = 5.8        # 颤音频率（Hz）
    vib_min_dur: float = 0.45    # 音符短于此不颤音（秒）
    drift_cents: float = 3.0     # 音高慢漂移（音分）
    scoop_semi: float = 0.20     # 句首起音上滑（半音），0 关闭
    cons_scale: float = 1.0      # 声母时长缩放
    min_vowel: float = 0.055     # 声母之后至少留多少秒韵母
    legato_overlap: float = 0.012  # 音符间等功率交叉淡化时长
    seed: int = 1234


def _pitch_fn(midi: float, dur: float, prev_midi, p: SingParams, rng):
    """返回 f0(t)（Hz）：滑音 + 颤音 + 微漂移 + 句首上滑。"""
    base = float(midi_to_hz(midi))
    dv = 0.0 if prev_midi is None else float(prev_midi - midi)
    # 滑音时间常数：音程越大越长，但不超过 40 ms，也不能超过音符时长的 22%（快歌短音里要很快到位）
    tau = min(0.012 * (1.0 + 0.3 * abs(dv)), 0.040, 0.22 * dur)
    vib_ok = dur >= p.vib_min_dur
    rate = p.vib_rate * (1.0 + rng.uniform(-0.04, 0.04))
    depth = p.vib_depth * (1.0 + rng.uniform(-0.10, 0.10)) * 100.0
    delay = min(0.16, 0.3 * dur)
    vphase = rng.uniform(0.0, 2.0 * np.pi)
    dphase = rng.uniform(0.0, 2.0 * np.pi)
    scoop = p.scoop_semi * 100.0 if prev_midi is None else 0.0

    def fn(t):
        t = np.asarray(t, dtype=float)
        cents = np.zeros_like(t)
        if dv != 0.0:
            cents += dv * 100.0 * np.exp(-t / tau)
        if scoop:
            cents -= scoop * np.exp(-t / 0.035)
        if vib_ok:
            ramp = np.clip((t - delay) / 0.18, 0.0, 1.0)
            cents += depth * ramp * np.sin(2.0 * np.pi * rate * (t - delay) + vphase)
        cents += p.drift_cents * np.sin(2.0 * np.pi * 0.55 * t + dphase)
        return base * 2.0 ** (cents / 1200.0)

    return fn


def _fade(x, n_in=0, n_out=0):
    if n_in > 0:
        n_in = min(int(n_in), len(x))
        x[:n_in] *= np.sin(np.linspace(0, np.pi / 2, n_in)) ** 2
    if n_out > 0:
        n_out = min(int(n_out), len(x))
        x[-n_out:] *= np.cos(np.linspace(0, np.pi / 2, n_out)) ** 2
    return x


def render_note(note, vb, p: SingParams, prev_midi, rng):
    """渲染单个音符，返回长度 = 音符时长 + 交叉淡化尾巴 的波形。"""
    sr = p.sr
    D = note.dur
    OV = p.legato_overlap if D > 0.08 else 0.004
    ini_name, fin_name = py.parse(note.lyric)
    if fin_name not in vb.finals:
        raise KeyError(f"韵母 '{fin_name}' 不在声库里（歌词 {note.lyric!r}）")
    fin = vb.finals[fin_name]
    ini = vb.initials.get(ini_name) if ini_name else None
    if ini is not None:
        # 每个清声母有多个噪声变体（3 个），每次随机挑一个，再随机做 ±6% 的时间伸缩，
        # 避免所有字都是逐样本相同的同一段“嘶”（真人每次发的齿音都不会一模一样）
        xs = ini.get("xs") or [ini["x"]]
        cx = xs[int(rng.integers(len(xs)))]
        if not ini.get("voiced"):
            st = float(rng.uniform(0.94, 1.06))
            cx = np.interp(np.arange(int(len(cx) * st)) / st, np.arange(len(cx)), cx)
        ini = dict(ini, x=cx)

    # 声母时长
    cons = 0.0
    if ini is not None:
        cons = min(ini["dur"] * p.cons_scale, max(0.0, D - p.min_vowel))
        if cons < 0.015:
            cons, ini = 0.0, None

    f0_fn = _pitch_fn(note.midi, D, prev_midi, p, rng)

    # ---- 韵母（PSOLA 到目标音高 / 时长） ----
    vowel_dur = D - cons + OV
    u_fn = make_time_map(vowel_dur, fin["dur"], fin["loop_start"], fin["loop_end"])
    vowel = psola(fin["x"], vb.f0, vowel_dur, lambda t: f0_fn(np.asarray(t) + cons), u_fn, sr)

    # ---- 声母 ----
    if ini is not None and ini["voiced"]:
        n_c = int(round(cons * sr))
        c = psola(ini["x"], vb.f0, cons, f0_fn, identity_map(ini["dur"], cons), sr)
        c = c[:n_c] if len(c) >= n_c else np.pad(c, (0, n_c - len(c)))
        sig = xcat([_fade(c, 0, int(0.004 * sr)), vowel], xfade=int(0.008 * sr))
    elif ini is not None:  # 清辅音：不参与变调，直接截取
        n_c = int(round(cons * sr))
        c = np.array(ini["x"][:n_c], copy=True)
        if len(c) < n_c:
            c = np.pad(c, (0, n_c - len(c)))
        _fade(c, int(0.001 * sr), int(0.006 * sr))
        sig = xcat([c, vowel], xfade=int(0.004 * sr))
    else:
        sig = vowel

    n_total = int(round((D + OV) * sr))
    if len(sig) < n_total:
        sig = np.pad(sig, (0, n_total - len(sig)))
    sig = sig[:n_total]
    _fade(sig, int(0.004 * sr), int(OV * sr))
    return sig * note.velocity


def render_song(notes, vb, p: SingParams | None = None, total_dur: float | None = None):
    """把音符序列渲染成单声道干声（float64，长度 ≈ total_dur + 0.5 s）。"""
    p = p or SingParams(sr=vb.sr)
    sr = p.sr
    rng = np.random.default_rng(p.seed)
    if total_dur is None:
        total_dur = max(n.start + n.dur for n in notes) if notes else 0.0
    out = np.zeros(int(round(total_dur * sr)) + sr // 2)

    prev_end = None
    prev_midi = None
    for n in notes:
        if n.rest or n.midi is None:
            prev_end, prev_midi = None, None
            continue
        legato = prev_end is not None and (n.start - prev_end) < 0.05
        pm = prev_midi if legato else None
        sig = render_note(n, vb, p, pm, rng)
        i0 = int(round(n.start * sr))
        i1 = min(len(out), i0 + len(sig))
        if i1 > i0:
            out[i0:i1] += sig[: i1 - i0]
        prev_end = n.start + n.dur
        prev_midi = n.midi
    return out
