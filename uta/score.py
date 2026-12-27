"""纯文本乐谱解析。

格式（每行一个音符，`#` 后为注释）：
    !tempo 180
    !vibrato 0.35
    E4/0.5 yue   # 越
    R/1

- `音名/拍数 拼音`：一个音符；歌词写成拼音（可带声调数字），零声母音节如 ai / yue / wu 直接写。
- `R/拍数`：休止符。
- `!键 值`：全局指令（tempo、vibrato 等），可由命令行覆盖。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .dsp import name_to_midi


@dataclass
class Note:
    start: float           # 秒
    dur: float             # 秒
    midi: int | None
    lyric: str | None
    rest: bool = False
    velocity: float = 1.0


@dataclass
class Song:
    notes: list = field(default_factory=list)
    directives: dict = field(default_factory=dict)
    tempo: float = 120.0
    total: float = 0.0    # 秒（含末尾休止）


def parse_score(text: str) -> Song:
    directives = {"tempo": 120.0}
    raw = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        # 注释要求前面有空白，避免把音名里的升号（F#4）当注释
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("!"):
            parts = line[1:].split()
            if len(parts) < 2:
                raise ValueError(f"line {line_no}: bad directive {line!r}")
            key, val = parts[0].lower(), parts[1]
            try:
                directives[key] = float(val)
            except ValueError:
                directives[key] = val
            continue
        parts = line.split()
        if len(parts) < 1 or "/" not in parts[0]:
            raise ValueError(f"line {line_no}: cannot parse note {line!r}")
        pitch_str, beats_str = parts[0].split("/", 1)
        beats = float(beats_str)
        if beats <= 0:
            raise ValueError(f"line {line_no}: bad duration {beats}")
        lyric = parts[1].lower() if len(parts) > 1 else ""
        raw.append((pitch_str, beats, lyric, line_no))

    tempo = float(directives["tempo"])
    beat_sec = 60.0 / tempo
    song = Song(directives=directives, tempo=tempo)
    cursor = 0.0
    for pitch_str, beats, lyric, line_no in raw:
        dur = beats * beat_sec
        if pitch_str.upper() == "R":
            song.notes.append(Note(cursor, dur, None, None, rest=True))
        else:
            try:
                midi = name_to_midi(pitch_str)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"line {line_no}: bad pitch {pitch_str!r}") from exc
            if not lyric:
                raise ValueError(f"line {line_no}: note {pitch_str} has no lyric")
            song.notes.append(Note(cursor, dur, midi, lyric))
        cursor += dur
    song.total = cursor
    return song


def song_from_file(path: str) -> Song:
    with open(path, "r", encoding="utf-8") as fh:
        return parse_score(fh.read())
