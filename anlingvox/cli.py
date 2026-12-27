"""命令行入口：python -m anlingvox <build-voicebank|info|render|sing> ..."""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

from . import midi as midi_mod
from .dsp import SR, normalize_peak, read_wav, rms, write_wav
from .post import PostParams, mix_with_accompaniment, post_chain
from .score import parse_score
from .singer import SingParams, render_song
from .voicebank import BREATH_NOISE_DB, DEFAULT_F0, Voicebank, build_voicebank, spec_signature

DEFAULT_VOICEBANK = "voicebank"
DEFAULT_OUTDIR = "out"
_CJK = re.compile(r"[\u3400-\u9fff]")


# ----------------------------------------------------------------------------
# 声库
# ----------------------------------------------------------------------------
def cmd_build_voicebank(args):
    t0 = time.time()
    m = build_voicebank(args.out, f0=args.f0, breath_db=args.breath_db)
    print(f"声库已生成：{args.out}/  (finals={len(m['finals'])}, initials={len(m['initials'])}, "
          f"音高={','.join(f'{p:g}' for p in m.get('pitches', [m['f0']]))} Hz, "
          f"气声={m['breath_db']:g} dB, {time.time()-t0:.1f}s)")


def cmd_info(args):
    _ensure_voicebank(args.voicebank, quiet=args.quiet)
    print(Voicebank(args.voicebank).summary())


def _ensure_voicebank(path: str, quiet: bool = False, f0: float = DEFAULT_F0):
    """声库不存在就自动生成；内置声库和当前合成器参数对不上（旧版本生成的）也会自动重建。"""
    mf = os.path.join(path, "manifest.json")
    if not os.path.exists(mf):
        if not quiet:
            print(f"[AnlingVox] 没找到声库 {path}/，自动生成内置声库…")
        build_voicebank(path, f0=f0)
        return
    try:
        with open(mf, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError):
        return
    if manifest.get("source", "builtin") == "builtin":   # 自己的录音声库请在 manifest 里写 "source": "custom"
        bank_f0 = float(manifest.get("f0", f0))
        bank_breath = float(manifest.get("breath_db", BREATH_NOISE_DB))
        if manifest.get("signature") != spec_signature(bank_f0, bank_breath):
            if not quiet:
                print(f"[AnlingVox] 声库 {path}/ 是旧版合成器生成的（参数已更新），自动重建…")
            build_voicebank(path, f0=bank_f0, breath_db=bank_breath)


# ----------------------------------------------------------------------------
# 歌词 → 音节
# ----------------------------------------------------------------------------
def _tokens_to_syllables(tokens):
    """拼音/汉字混合的音节列表 → [(pinyin, 汉字或 None)]。汉字需要 pypinyin。"""
    out = []
    for tk in tokens:
        if _CJK.search(tk):
            try:
                from pypinyin import Style, lazy_pinyin
            except ImportError as exc:  # pragma: no cover
                raise SystemExit("歌词里有汉字，但没装 pypinyin（pip install pypinyin）；也可以直接写拼音") from exc
            out.extend((p, None) for p in lazy_pinyin(tk, style=Style.TONE3))
        elif re.search(r"[a-zA-Z]", tk):
            out.append((tk.lower(), None))
    return out


def load_lyrics_file(path):
    """读取歌词文件：每行 `拼音 | 汉字`（字数须一致），或直接一行拼音。"""
    pairs = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln_no, raw in enumerate(fh, 1):
            line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
            if not line:
                continue
            if "|" in line:
                py_part, zh_part = line.split("|", 1)
                pys, zhs = py_part.split(), zh_part.split()
                if len(pys) != len(zhs):
                    raise SystemExit(f"{path}:{ln_no}: 拼音 {len(pys)} 个 != 汉字 {len(zhs)} 个")
                pairs.extend(zip((p.lower() for p in pys), zhs))
            else:
                pairs.extend(_tokens_to_syllables(line.split()))
    return pairs


# ----------------------------------------------------------------------------
# 渲染
# ----------------------------------------------------------------------------
def _apply_tempo(text: str, tempo: float) -> str:
    lines = [l for l in text.splitlines() if not l.strip().lower().startswith("!tempo")]
    return f"!tempo {tempo}\n" + "\n".join(lines)


def _run_render(text: str, args, out_path: str):
    """乐谱文本 → 干声 → 后期 →（可选）混伴奏 → 写文件。render / sing 共用。"""
    t0 = time.time()
    song = parse_score(text)
    n_notes = sum(1 for n in song.notes if not n.rest)
    _ensure_voicebank(args.voicebank)
    vb = Voicebank(args.voicebank)
    print(f"[AnlingVox] {n_notes} 音符, {song.total:.2f} s, tempo={song.tempo:g}, 声库 {args.voicebank} (f0={vb.f0:.1f} Hz)")

    sp = SingParams(sr=vb.sr, vib_depth=args.vibrato,
                    lead_consonant=not args.no_lead, humanize=not args.no_humanize,
                    coarticulation=not args.no_coart,
                    phrase_breath=not args.no_phrase_breath, breath_level_db=args.breath_level_db)
    mono = render_song(song.notes, vb, sp, total_dur=song.total)

    if args.no_post:
        st = normalize_peak(np.stack([mono, mono], axis=1), -1.0)
    else:
        pp = PostParams(drive=args.drive, chorus_mix=args.chorus, reverb_mix=args.reverb,
                        formant_shift=args.formant_shift, deess=not args.no_deess)
        st = post_chain(mono, vb.sr, pp)

    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(out_path))[0]
    if stem.endswith("_mix"):
        stem = stem[:-4]
    vocal_path = args.vocal_stem or os.path.join(out_dir, stem + "_vocal.wav")
    write_wav(vocal_path, st, vb.sr, bits=16)
    print(f"[AnlingVox] 人声轨 → {vocal_path}")

    if args.accompaniment:
        acc, acc_sr = read_wav(args.accompaniment)
        mix = mix_with_accompaniment(st, vb.sr, acc, acc_sr, vocal_gain_db=args.vocal_gain_db,
                                     acc_gain_db=args.acc_gain_db, master_drive_db=args.master_drive_db)
        write_wav(out_path, mix, vb.sr, bits=16)
        print(f"[AnlingVox] 混音 → {out_path}  ({len(mix)/vb.sr:.2f} s, "
              f"peak={20*np.log10(np.abs(mix).max()+1e-12):.2f} dBFS)")
    else:
        write_wav(out_path, st, vb.sr, bits=16)
        print(f"[AnlingVox] 输出 → {out_path}  (peak={20*np.log10(np.abs(st).max()+1e-12):.2f} dBFS)")
    print(f"[AnlingVox] 完成，用时 {time.time()-t0:.1f}s")


def cmd_render(args):
    """渲染 AnlingVox 乐谱文本（.txt）。"""
    with open(args.score, "r", encoding="utf-8") as fh:
        text = fh.read()
    if args.tempo:
        text = _apply_tempo(text, args.tempo)
    out = args.out or os.path.join(DEFAULT_OUTDIR, os.path.splitext(os.path.basename(args.score))[0] + ".wav")
    _run_render(text, args, out)


def cmd_sing(args):
    """一条命令出成品：输入 MIDI（.mid）或乐谱（.txt），自动转写、自动建声库、自动后期混音。"""
    inp = args.input
    ext = os.path.splitext(inp)[1].lower()
    stem = os.path.splitext(os.path.basename(inp))[0]

    if ext in (".mid", ".midi"):
        ppq, tempo, notes = midi_mod.parse_midi(inp)
        if args.tempo:
            tempo = args.tempo
        if len(midi_mod.monophonic(notes)) != len(notes) or any(
                notes[i + 1][0] < notes[i][1] for i in range(len(notes) - 1)):
            print(f"[AnlingVox] 检测到多声部/重叠音符，按单声部旋律处理（{len(notes)} → {len(midi_mod.monophonic(notes))} 个音符）")
            notes = midi_mod.monophonic(notes)
        if args.lyrics:
            syllables = load_lyrics_file(args.lyrics)
        else:
            toks = midi_mod.read_lyric_events(inp)
            if not toks:
                raise SystemExit("MIDI 里没有内嵌歌词：请用 -l/--lyrics 提供歌词文件（拼音，或 `拼音 | 汉字`）")
            syllables = _tokens_to_syllables(toks)
        if len(notes) != len(syllables):
            raise SystemExit(f"音符 {len(notes)} 个 != 歌词 {len(syllables)} 个音节，请检查歌词文件")
        text = midi_mod.build_score(ppq, tempo, notes, syllables, comment=f"由 {os.path.basename(inp)} 自动转写")
        if args.save_score:
            os.makedirs(os.path.dirname(args.save_score) or ".", exist_ok=True)
            with open(args.save_score, "w", encoding="utf-8") as fh:
                fh.write(text)
            print(f"[AnlingVox] 转写的乐谱 → {args.save_score}")
    elif ext == ".txt":
        with open(inp, "r", encoding="utf-8") as fh:
            text = fh.read()
        if args.tempo:
            text = _apply_tempo(text, args.tempo)
    else:
        raise SystemExit(f"不支持的输入类型：{ext}（支持 .mid / .midi / .txt）")

    if args.out:
        out = args.out
    else:
        suffix = "_mix" if args.accompaniment else ""
        out = os.path.join(DEFAULT_OUTDIR, stem + suffix + ".wav")
    _run_render(text, args, out)


# ----------------------------------------------------------------------------
# 参数解析
# ----------------------------------------------------------------------------
def _add_render_opts(p):
    p.add_argument("--voicebank", default=DEFAULT_VOICEBANK, help="声库目录（不存在会自动生成）")
    p.add_argument("--accompaniment", default=None, help="伴奏 wav；给出就混音，否则只出人声")
    p.add_argument("--vocal-gain-db", type=float, default=-3.0, help="人声 RMS 相对伴奏 RMS（dB）")
    p.add_argument("--acc-gain-db", type=float, default=0.0)
    p.add_argument("--master-drive-db", type=float, default=2.0, help="混音进限幅器前的推量")
    p.add_argument("--vocal-stem", default=None, help="处理后的人声轨另存到这个路径")
    p.add_argument("--no-post", action="store_true", help="跳过后期处理链")
    p.add_argument("--no-deess", action="store_true", help="关掉动态齿音抑制（去齿音）")
    p.add_argument("--tempo", type=float, default=None, help="覆盖乐谱/MIDI 的 tempo")
    p.add_argument("--vibrato", type=float, default=0.35, help="颤音深度（半音）")
    p.add_argument("--formant-shift", type=float, default=1.0, help="共振峰偏移系数（>1 更嫩，<1 更熟）")
    p.add_argument("--reverb", type=float, default=0.22)
    p.add_argument("--chorus", type=float, default=0.18)
    p.add_argument("--drive", type=float, default=1.6)
    p.add_argument("--no-lead", action="store_true", help="不让声母提前（韵母不在拍点上，旧版行为）")
    p.add_argument("--no-coart", action="store_true", help="关掉协同发音（元音开头不做共振峰过渡）")
    p.add_argument("--no-humanize", action="store_true", help="关掉真人化：力度弧线 / 颤音音量起伏 / 长音渐弱")
    p.add_argument("--no-phrase-breath", action="store_true", help="不要乐句前的吸气声")
    p.add_argument("--breath-level-db", type=float, default=-26.0, help="乐句前吸气声电平（相对整轨 RMS，默认 -26）")


def build_parser():
    ap = argparse.ArgumentParser(prog="anlingvox", description="AnlingVox（安陵声库）— 拼接式虚拟歌姬合成器（预录采样 + 拼接 + 后期处理链）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-voicebank", help="用内置共振峰合成器生成声库")
    b.add_argument("--out", default=DEFAULT_VOICEBANK)
    b.add_argument("--f0", type=float, default=DEFAULT_F0, help="声库基频 Hz（默认 G4=392）")
    b.add_argument("--breath-db", type=float, default=BREATH_NOISE_DB,
                   help=f"元音里混入的气声电平 dB（相对发出声，默认 {BREATH_NOISE_DB:g}；越小越干净，-50 几乎无气声）")
    b.set_defaults(func=cmd_build_voicebank)

    i = sub.add_parser("info", help="查看声库内容")
    i.add_argument("--voicebank", default=DEFAULT_VOICEBANK)
    i.add_argument("--quiet", action="store_true")
    i.set_defaults(func=cmd_info)

    r = sub.add_parser("render", help="渲染 AnlingVox 乐谱文本（.txt）")
    r.add_argument("score")
    r.add_argument("-o", "--out", default=None, help="输出 wav（默认 out/<乐谱名>.wav）")
    _add_render_opts(r)
    r.set_defaults(func=cmd_render)

    s = sub.add_parser("sing", help="一条命令出成品：MIDI（或乐谱）+ 歌词 + 伴奏 → 混音 wav")
    s.add_argument("input", help="主旋律 .mid / .midi，或 AnlingVox 乐谱 .txt")
    s.add_argument("-l", "--lyrics", default=None, help="歌词文件（每行 `拼音 | 汉字` 或一行拼音）；MIDI 内嵌歌词时可不给")
    s.add_argument("-o", "--out", default=None, help="输出 wav（默认 out/<名字>_mix.wav 或 out/<名字>.wav）")
    s.add_argument("--save-score", default=None, help="把自动转写的乐谱也存一份到这个路径")
    _add_render_opts(s)
    s.set_defaults(func=cmd_sing)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
