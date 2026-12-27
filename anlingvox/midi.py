"""最小 MIDI（SMF 0/1）读取工具：tempo、ppq、单声部音符、内嵌歌词事件，以及生成 AnlingVox 乐谱文本。"""
from __future__ import annotations

import struct

from .dsp import midi_to_name


# ----------------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------------
def _vlq(b, i):
    v = 0
    while True:
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i


def _decode(data: bytes) -> str:
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", "replace")


def _split_tracks(data: bytes):
    if data[:4] != b"MThd":
        raise ValueError("不是 MIDI 文件（缺少 MThd）")
    _fmt, _ntrk, ppq = struct.unpack(">HHH", data[8:14])
    pos = 14
    tracks = []
    while pos + 8 <= len(data):
        if data[pos:pos + 4] != b"MTrk":
            break
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tracks.append(data[pos + 8:pos + 8 + ln])
        pos += 8 + ln
    return ppq, tracks


def _scan_track(tr, on_meta, on_note_on, on_note_off):
    """通用轨道事件扫描。回调参数：meta -> (tick, type, data|None)；note -> (tick, pitch)"""
    i = 0
    t = 0
    run = None
    while i < len(tr):
        dt, i = _vlq(tr, i)
        t += dt
        st = tr[i]
        if st & 0x80:
            i += 1
        else:
            st = run
        if st == 0xFF:
            typ = tr[i]
            i += 1
            ln, i = _vlq(tr, i)
            payload = tr[i:i + ln]
            i += ln
            if typ == 0x2F:
                break
            on_meta(t, typ, payload)
        elif st in (0xC0, 0xD0):
            i += 1
            run = st
        else:
            a, b = tr[i], tr[i + 1]
            i += 2
            run = st
            kind = st & 0xF0
            if kind == 0x90 and b > 0:
                on_note_on(t, a)
            elif kind == 0x80 or (kind == 0x90 and b == 0):
                on_note_off(t, a)


def parse_midi(path):
    """返回 (ppq, tempo_bpm, notes=[(start_tick, end_tick, pitch), ...])，包含所有轨道上的音符。"""
    data = open(path, "rb").read()
    ppq, tracks = _split_tracks(data)
    state = {"tempo_us": 500000, "notes": []}
    for tr in tracks:
        active = {}

        def meta(t, typ, payload):
            if typ == 0x51 and len(payload) == 3:
                state["tempo_us"] = (payload[0] << 16) | (payload[1] << 8) | payload[2]

        def note_on(t, pitch):
            if pitch in active:                       # 同音高重复触发：先结束上一个
                state["notes"].append((active.pop(pitch), t, pitch))
            active[pitch] = t

        def note_off(t, pitch):
            if pitch in active:
                state["notes"].append((active.pop(pitch), t, pitch))

        _scan_track(tr, meta, note_on, note_off)
        for pitch, s in active.items():
            state["notes"].append((s, t, pitch))
    state["notes"].sort()
    return ppq, 60_000_000.0 / state["tempo_us"], state["notes"]


def read_lyric_events(path):
    """MIDI 内嵌歌词（meta 0x05；没有就退回 0x01 文本事件），每个事件算一个（或多个）音节。"""
    data = open(path, "rb").read()
    _ppq, tracks = _split_tracks(data)
    ev5, ev1 = [], []
    for tr in tracks:

        def meta(t, typ, payload):
            txt = _decode(payload).strip()
            if not txt:
                return
            if typ == 0x05:
                ev5.append((t, txt))
            elif typ == 0x01:
                ev1.append((t, txt))

        _scan_track(tr, meta, lambda *a: None, lambda *a: None)
    ev = ev5 if ev5 else ev1
    ev.sort(key=lambda x: x[0])
    out = []
    for _t, txt in ev:
        out.extend(txt.replace("/", " ").replace("_", " ").split())
    return out


def monophonic(notes):
    """把重音/和弦过滤成单声部旋律：同 tick 取最高音；重叠则截断前一个音。"""
    out = []
    for s, e, p in sorted(notes, key=lambda n: (n[0], -n[2])):
        if out and s < out[-1][1]:
            ps, pe, pp = out[-1]
            if s <= ps:
                continue                              # 同起点，保留先到的最高音
            out[-1] = (ps, s, pp)                     # 截断前一个音
        out.append((s, max(e, s + 1), p))
    return out


# ----------------------------------------------------------------------------
# 生成乐谱文本
# ----------------------------------------------------------------------------
def build_score(ppq, tempo, notes, syllables, comment=None):
    """音符 + 歌词 → AnlingVox 乐谱文本。syllables: [(pinyin, 显示文字或 None), ...]"""
    if len(notes) != len(syllables):
        raise ValueError(f"音符 {len(notes)} 个 != 歌词 {len(syllables)} 个音节")
    lines = []
    if comment:
        lines.append(f"# {comment}")
    lines += [f"!tempo {tempo:g}", "!vibrato 0.35", ""]
    prev_end = 0
    for (s, e, p), (py_, zh) in zip(notes, syllables):
        gap = (s - prev_end) / ppq
        if gap > 1e-6:
            lines.append(f"R/{gap:g}")
        dur = (e - s) / ppq
        tag = f"  # {zh}" if zh else ""
        lines.append(f"{midi_to_name(p)}/{dur:g} {py_}{tag}")
        prev_end = e
    return "\n".join(lines) + "\n"
