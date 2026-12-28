"""拼接合成器：把乐谱里的每个音符渲染成「声母 + 韵母（PSOLA 到目标音高/时长）」，再拼成整首歌的干声。

真人化处理（v0.3）：
- 声母提前：清/浊声母都放在拍点**之前**，韵母（元音）正好从拍点开始——真人唱歌就是这样，
  辅音抢在拍前，元音落在拍上。
- 乐句力度：每个乐句有一条很浅的力度弧线，音高越高略响一点；长音后半段自然渐弱。
- 颤音：延迟进入、深度渐强、速率缓慢摆动，同时音量随颤音有 ±0.4 dB 的起伏。
- 吸气：休止符之后、乐句起点之前有一小口很轻的吸气声。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pinyin as py
from .dsp import SR, biquad, db_to_lin, filt, midi_to_hz, rms, xcat
from .psola import identity_map, make_time_map, psola
from .voicebank import COART_INITIAL_CLASS, final_end_class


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
    lead_consonant: bool = True  # 声母提前到拍点之前，韵母（元音）正好落在拍点上
    humanize: bool = True        # 真人化：力度弧线、音高相关响度、颤音音量起伏、长音渐弱
    coarticulation: bool = True  # 协同发音：元音开头按前一个音（声母部位 / 上一个韵母收尾）的共振峰过渡
    phrase_breath: bool = True   # 休止之后的乐句起点前加一小口吸气声
    breath_level_db: float = -26.0  # 吸气声电平（相对整轨 RMS）
    seed: int = 1234


def _voice_curve(midi: float, dur: float, prev_midi, p: SingParams, rng):
    """返回 (f0(t), amp(t))。

    f0：滑音 + 颤音（延迟进入 / 渐强 / 速率缓慢摆动）+ 微漂移 + 句首上滑。
    amp：与颤音同步的音量起伏（±0.4 dB）+ 长音后半段的自然渐弱。
    """
    base = float(midi_to_hz(midi))
    dv = 0.0 if prev_midi is None else float(prev_midi - midi)
    # 滑音时间常数：音程越大越长，但不超过 40 ms，也不能超过音符时长的 22%
    tau = min(0.012 * (1.0 + 0.3 * abs(dv)), 0.040, 0.22 * dur)
    vib_ok = dur >= p.vib_min_dur
    rate = p.vib_rate * (1.0 + rng.uniform(-0.05, 0.05))
    depth = p.vib_depth * (1.0 + rng.uniform(-0.12, 0.12)) * 100.0
    delay = min(0.22, 0.35 * dur)
    vphase = rng.uniform(0.0, 2.0 * np.pi)
    dphase = rng.uniform(0.0, 2.0 * np.pi)
    rphase = rng.uniform(0.0, 2.0 * np.pi)
    scoop = p.scoop_semi * 100.0 if prev_midi is None else 0.0
    w1, w2 = rng.uniform(0.3, 0.8), rng.uniform(0.9, 1.7)      # 两个缓慢的音量起伏频率（Hz）
    wph1, wph2 = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(0.0, 2.0 * np.pi)

    def f0(t):
        t = np.asarray(t, dtype=float)
        cents = np.zeros_like(t)
        if dv != 0.0:
            cents += dv * 100.0 * np.exp(-t / tau)
        if scoop:
            cents -= scoop * np.exp(-t / 0.035)
        if vib_ok:
            ramp = np.clip((t - delay) / 0.22, 0.0, 1.0) ** 0.8
            wob = 0.5 * np.sin(2.0 * np.pi * 0.33 * (t - delay) + rphase)   # 速率缓慢摆动 ±0.15 Hz
            cents += depth * ramp * np.sin(2.0 * np.pi * rate * (t - delay) + wob + vphase)
        cents += p.drift_cents * np.sin(2.0 * np.pi * 0.55 * t + dphase)
        return base * 2.0 ** (cents / 1200.0)

    def amp(t):
        t = np.asarray(t, dtype=float)
        g = np.ones_like(t)
        if p.humanize:
            if vib_ok:
                ramp = np.clip((t - delay) / 0.22, 0.0, 1.0)
                g = g * (1.0 + 0.040 * ramp * np.sin(2.0 * np.pi * rate * (t - delay) + vphase + 0.9))
            tail = np.clip((t - 0.55 * dur) / max(1e-3, 0.45 * dur), 0.0, 1.0)
            g = g * (1.0 - 0.10 * tail)
            g = g * (1.0 + 0.025 * np.sin(2.0 * np.pi * w1 * t + wph1)
                     + 0.015 * np.sin(2.0 * np.pi * w2 * t + wph2))     # 缓慢的音量微起伏（±0.3 dB）
        return g

    return f0, amp


def _consonant_dur(ini, D, p: SingParams) -> float:
    """这个音符的声母时长（秒）；放不下或太短就当作没有声母（返回 0）。"""
    if ini is None:
        return 0.0
    cons = min(ini["dur"] * p.cons_scale, max(0.0, D - p.min_vowel))
    return cons if cons >= 0.015 else 0.0


def _fade(x, n_in=0, n_out=0):
    if n_in > 0:
        n_in = min(int(n_in), len(x))
        x[:n_in] *= np.sin(np.linspace(0, np.pi / 2, n_in)) ** 2
    if n_out > 0:
        n_out = min(int(n_out), len(x))
        x[-n_out:] *= np.cos(np.linspace(0, np.pi / 2, n_out)) ** 2
    return x


def render_note(note, vb, p: SingParams, prev_midi, rng, cut: float = 0.0, gain: float = 1.0,
                prev_final: str | None = None):
    """渲染单个音符。返回的波形从「声母起点」开始：先是声母（若提前了就在拍点之前），
    韵母从拍点开始，长度 = 音符时长 - cut + 交叉淡化尾巴。

    prev_final：连音时上一个音符的韵母名（用来选协同发音变体）。"""
    sr = p.sr
    D = note.dur
    OV = p.legato_overlap if D > 0.08 else 0.004
    ini_name, fin_name = py.parse(note.lyric)
    if fin_name not in vb.finals:
        raise KeyError(f"韵母 '{fin_name}' 不在声库里（歌词 {note.lyric!r}）")
    fin = vb.final(fin_name, note.midi)      # 多音高声库：取这个音符音高附近的样本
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

    cons = _consonant_dur(ini, D, p)
    if cons <= 0.0:
        ini = None

    # 拍点上的韵母长度：下一个字的声母会提前进来（cut），所以这里少唱 cut
    Dv = max(0.02, D - cut)
    f0_fn, amp_fn = _voice_curve(note.midi, Dv + OV, prev_midi, p, rng)

    # ---- 协同发音：选一个开头带「过渡」的韵母变体 ----
    # 有声母时从声母的构音部位滑进来；零声母连音时从上一个韵母的收尾滑过来。
    x_fin = fin["x"]
    if p.coarticulation and fin.get("heads"):
        if ini is not None:
            cls = COART_INITIAL_CLASS.get(ini_name)
        elif prev_final is not None:
            cls = final_end_class(prev_final)
        else:
            cls = None
        if cls and fin["heads"].get(cls) is not None:
            x_fin = fin["heads"][cls]

    # ---- 韵母（PSOLA 到目标音高 / 时长） ----
    vowel_dur = Dv + OV
    u_fn = make_time_map(vowel_dur, fin["dur"], fin["loop_start"], fin["loop_end"])
    vowel = psola(x_fin, fin["f0"], vowel_dur, f0_fn, u_fn, sr)
    vowel = vowel * amp_fn(np.arange(len(vowel)) / sr)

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

    n_total = int(round((cons + Dv + OV) * sr))
    if len(sig) < n_total:
        sig = np.pad(sig, (0, n_total - len(sig)))
    sig = sig[:n_total]
    # 起音：声母之后是元音起音，4 ms 就够；零声母（直接元音起唱）给 16 ms 的软起音
    _fade(sig, int((0.004 if cons > 0 else 0.016) * sr), int(OV * sr))
    return sig * note.velocity * gain


def _phrase_gains(items, p: SingParams):
    """乐句内的小幅力度弧线 + 音高越高略响一点（真人唱高音自然更用力）。返回 {音符下标: 增益}。"""
    if not p.humanize or not items:
        return {}
    phrases = [[items[0]]]
    for a, b in zip(items, items[1:]):
        if b[1].start - (a[1].start + a[1].dur) > 0.18:
            phrases.append([b])
        else:
            phrases[-1].append(b)
    gains = {}
    for ph in phrases:
        mean = float(np.mean([n.midi for _, n in ph]))
        L = len(ph)
        for k, (i, n) in enumerate(ph):
            pos = k / max(1, L - 1)
            arc = 0.05 * np.sin(np.pi * pos)                                  # 乐句中段略强 ≈ +0.4 dB
            pitch_db = float(np.clip(0.8 * (n.midi - mean) / 12.0, -1.2, 1.2))  # 每高八度 +0.8 dB
            gains[i] = float(np.clip((1.0 + arc) * db_to_lin(pitch_db), 0.80, 1.25))
    return gains


def _add_phrase_breaths(out, items, lead, p: SingParams, sr: int, rng):
    """休止之后、乐句起点前的一小口吸气声（真人歌手开口前都会吸气）。"""
    overall = rms(out)
    if overall <= 1e-9:
        return
    for k, (i, n) in enumerate(items):
        if k == 0:
            gap = n.start
        else:
            prev = items[k - 1][1]
            gap = n.start - (prev.start + prev.dur)
        if gap < 0.55 or n.start < 0.3:
            continue
        end = n.start - lead.get(i, 0.0) - 0.02
        dur = min(0.45, max(0.18, 0.6 * gap))
        t0 = max(0.0, end - dur)
        d = end - t0
        if d < 0.12:
            continue
        m = int(d * sr)
        nz = rng.standard_normal(m)
        # 吸气声：主要是 200–2600 Hz 的气流摩擦，慢起快收
        nz = filt(nz, *biquad("bandpass", sr, 700.0, 0.9))
        nz = filt(nz, *biquad("lowpass", sr, 2600.0, 0.707))
        tt = np.linspace(0.0, 1.0, m)
        env = np.sin(np.pi / 2 * np.minimum(tt / 0.65, 1.0)) ** 2 \
            * np.cos(np.pi / 2 * np.clip((tt - 0.65) / 0.35, 0.0, 1.0)) ** 2
        nz = nz / (rms(nz) + 1e-12) * env * overall * db_to_lin(p.breath_level_db)
        i0 = int(t0 * sr)
        i1 = min(len(out), i0 + m)
        if i1 > i0:
            out[i0:i1] += nz[: i1 - i0]


def render_song(notes, vb, p: SingParams | None = None, total_dur: float | None = None):
    """把音符序列渲染成单声道干声（float64，长度 ≈ total_dur + 0.5 s）。"""
    p = p or SingParams(sr=vb.sr)
    sr = p.sr
    rng = np.random.default_rng(p.seed)
    if total_dur is None:
        total_dur = max(n.start + n.dur for n in notes) if notes else 0.0
    out = np.zeros(int(round(total_dur * sr)) + sr // 2)

    items = [(i, n) for i, n in enumerate(notes) if not n.rest and n.midi is not None]
    if not items:
        return out

    # 声母提前量：声母在拍点之前，韵母正好从拍点开始
    lead = {}
    for i, n in items:
        ini_name, _ = py.parse(n.lyric)
        ini = vb.initials.get(ini_name) if ini_name else None
        c = _consonant_dur(ini, n.dur, p) if (ini is not None and p.lead_consonant) else 0.0
        c = min(c, max(0.0, n.start))
        lead[i] = c if c >= 0.015 else 0.0

    gains = _phrase_gains(items, p)

    prev_end = None
    prev_midi = None
    prev_final = None
    for k, (i, n) in enumerate(items):
        legato = prev_end is not None and (n.start - prev_end) < 0.05
        pm = prev_midi if legato else None
        pf = prev_final if legato else None
        cut = 0.0
        if k + 1 < len(items):
            j, nn = items[k + 1]
            if nn.start - (n.start + n.dur) < 0.05:
                cut = min(lead.get(j, 0.0), max(0.0, n.dur - p.min_vowel))
        sig = render_note(n, vb, p, pm, rng, cut=cut, gain=gains.get(i, 1.0), prev_final=pf)
        i0 = int(round((n.start - lead.get(i, 0.0)) * sr))
        start = max(i0, 0)
        end = min(len(out), i0 + len(sig))
        if end > start:
            off = start - i0
            out[start:end] += sig[off: off + (end - start)]
        prev_end = n.start + n.dur
        prev_midi = n.midi
        prev_final = py.parse(n.lyric)[1]

    if p.phrase_breath:
        _add_phrase_breaths(out, items, lead, p, sr, rng)
    return out
