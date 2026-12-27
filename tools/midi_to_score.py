#!/usr/bin/env python3
"""把主旋律 MIDI + 歌词拼音文件转成 AnlingVox 乐谱文本。

用法：
    python tools/midi_to_score.py "演示歌曲/群星下的游荡者 MIDI人声.mid" \
        scores/群星下的游荡者.lyrics.txt scores/群星下的游荡者.txt

（如果只是想出成品，直接用 `python -m anlingvox sing 歌曲.mid -l 歌词.txt -a 伴奏.wav` 即可。）
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anlingvox import midi as midi_mod  # noqa: E402
from anlingvox.cli import load_lyrics_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi")
    ap.add_argument("lyrics")
    ap.add_argument("out")
    ap.add_argument("--tempo", type=float, default=None, help="覆盖 MIDI 里的 tempo")
    args = ap.parse_args()

    ppq, tempo, notes = midi_mod.parse_midi(args.midi)
    notes = midi_mod.monophonic(notes)
    if args.tempo:
        tempo = args.tempo
    sylls = load_lyrics_file(args.lyrics)
    print(f"MIDI: {len(notes)} 个音符, tempo={tempo:.2f} BPM, ppq={ppq}")
    print(f"歌词: {len(sylls)} 个音节")
    if len(notes) != len(sylls):
        raise SystemExit(f"数量不一致：音符 {len(notes)} vs 歌词 {len(sylls)}")

    text = midi_mod.build_score(ppq, tempo, notes, sylls, comment="由 MIDI 自动转写（tools/midi_to_score.py）")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"已写出 {args.out}: {len(notes)} 个音符")


if __name__ == "__main__":
    main()
