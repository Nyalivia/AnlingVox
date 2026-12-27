# uta-lite

用「预录采样 + 拼接 + 后期算法」做虚拟歌姬的小型合成器。输入一份文本乐谱，输出一段能唱的 WAV。

- **拼接式合成**：声库是一堆「声母 / 韵母」采样（wav + manifest.json），唱一句就是把声母和韵母拼起来。
- **TD-PSOLA 变调变速**：韵母采样按目标音高轨迹重排颗粒，任意音高、任意时长，共振峰保持不变（升调不花栗鼠）。
- **人声化音高曲线**：滑音（portamento）、颤音（vibrato）、句首上滑（scoop）、微漂移。
- **后期处理链**：高通 → EQ → 共振峰偏移（角色化）→ 压缩 → 饱和 → 立体声合唱 → 卷积混响 → 前视限幅 → 与伴奏混音。
- **纯 numpy + scipy**，48 kHz。

## 快速开始（开箱即用）

```bash
source /workspace/venv/bin/activate      # numpy + scipy 已装在这里
cd /workspace/virtual-singer

# 一条命令出成品：MIDI（内嵌歌词）或乐谱 +（可选）歌词文件 +（可选）伴奏
python -m uta sing 你的歌.mid -a 伴奏.wav -o out/我的歌.wav
python -m uta sing 你的歌.mid -l 歌词.txt -a 伴奏.wav      # 歌词在外部文件里
python -m uta sing scores/群星下的游荡者.txt --accompaniment "演示歌曲/群星下的游荡者 伴奏.wav"
```

`sing` 会自动完成：MIDI→乐谱转写（歌词可来自 MIDI 内嵌的 lyric 事件或 `-l` 文件，格式为每行 `拼音 | 汉字` 或一行拼音）→ 声库不存在就自动生成 → 拼接渲染 → 后期处理 → 与伴奏混音 → 写出 `out/<名字>.wav` 和 `out/<名字>_vocal.wav`。不需要任何按歌调参。

其他命令：

```bash
python -m uta build-voicebank            # 手动生成声库（voicebank/）
python -m uta info                       # 看看声库里有什么
python -m uta render 乐谱.txt -o out/x.wav [-a 伴奏.wav] [选项]   # 渲染 / 调角色参数
python tools/check_render.py 乐谱.txt 人声.wav                  # 音高自检
```

整首歌（448 个音符、202.7 s）渲染 + 后期 + 混音全流程约 5 秒。

## 目录结构

```
virtual-singer/
├── uta/
│   ├── dsp.py        # WAV 读写、biquad、谐振器、压缩、限幅、合唱、混响 IR、倒谱共振峰偏移
│   ├── pinyin.py     # 拼音音节 → (声母, 韵母)；y/w/ju/qu/xu 等拼写规范化
│   ├── voicebank.py  # 共振峰合成器：生成中文声母/韵母采样 + manifest；Voicebank 加载器
│   ├── psola.py      # TD-PSOLA 渲染；make_time_map（采样器式循环时间映射）
│   ├── midi.py       # 最小 MIDI 读取（tempo/音符/内嵌歌词）+ 生成乐谱文本
│   ├── score.py      # 纯文本乐谱解析
│   ├── singer.py     # 音符渲染：声母拼接 + 韵母 PSOLA + 音高曲线 + 连音交叉淡化
│   ├── post.py       # 后期链 + 与伴奏混音
│   └── cli.py        # python -m uta ...
├── tools/
│   ├── midi_to_score.py   # 主旋律 MIDI + 歌词拼音 → 乐谱文本
│   └── check_render.py    # 自相关音高自检
├── scores/
│   ├── 群星下的游荡者.txt          # 演示歌曲乐谱（448 音符，由 MIDI 自动转写）
│   └── 群星下的游荡者.lyrics.txt   # 歌词拼音对照（448 音节）
├── 演示歌曲/          # 上传的原始素材（不入库）：MIDI / 歌词 PDF / 伴奏 / 原混音
├── voicebank/        # build-voicebank 的输出（不入库，可随时重建）
├── out/              # 渲染输出（不入库）
├── PLAN.md           # 项目计划与实现记录
└── requirements.txt
```

## 乐谱格式

逐行 `音名/拍数 拼音`，`#` 注释（前面要有空格），`!` 指令，`R` 休止符：

```
!tempo 180
!vibrato 0.35

E4/0.5 yue  # 越
D4/1 guo    # 过
R/1
```

- 音名 `C4`–`C6`，支持 `#` / `b`。
- 歌词写拼音（带声调数字也行：`yue4`），一个音节一个音符；`yue / wu / yi / yuan` 等零声母直接写；`ju/qu/xu` 自动按 `jü/qü/xü` 处理。
- `!tempo` 拍/分钟；其余指令见 `uta/cli.py` 的 render 选项。

## 声库

`python -m uta build-voicebank [--f0 392] [--out voicebank]`

- **37 个韵母**：`a o e i u v er ii ai ei ao ou an en ang eng ong ia ie iao iu ian in iang ing iong ua uo uai ui uan un uang ueng ve van vn`
  （`v` = ü，`ii` = 舌尖元音）。复韵母用一组元音目标按时间滑动（时变级联共振峰），带入声门脉冲源 + 气声，整段合成一个采样；每个采样带一个稳态循环区（整数个周期，循环无缝）。
- **21 个声母**：`b p m f d t n l g k h j q x zh ch sh r z c s`。塞音/塞擦音/擦音用带通噪声 + 爆破/送气包络区分不送气/送气；`m n l r` 是浊辅音，用共振峰合成。
- 所有采样按同一个基频合成（默认 G4 = 392 Hz），`manifest.json` 记录 `f0 / dur / loop_start / loop_end / voiced`。
- **换成自己的录音**：只要 wav 和 manifest 结构一致（`finals/<韵母>.wav`、`initials/<声母>.wav`），改 `manifest.json` 里对应的 `f0` / 循环区间即可，合成器只读 manifest。

## 渲染参数（常用）

```bash
python -m uta render 乐谱.txt -o out/x.wav [选项]
  --voicebank DIR          声库目录（默认 voicebank）
  --accompaniment WAV      伴奏；给出就混音，否则只出人声
  --vocal-gain-db -3       人声 RMS 相对伴奏 RMS
  --vocal-stem PATH        另存人声轨
  --no-post                跳过后期链
  --vibrato 0.35           颤音深度（半音）
  --formant-shift 1.0      >1 共振峰上移（更嫩），<1 下移（更熟）
  --reverb 0.22 --chorus 0.18 --drive 1.6
  --master-drive-db 2      混音进限幅器前的推量
```

## 演示歌曲：《群星下的游荡者》

- 素材：`演示歌曲/` 下的主旋律 MIDI（448 音符，180 BPM，G3–E5）、歌词 PDF、伴奏 WAV（48 kHz/24-bit）。
- 歌词 448 个汉字与 MIDI 448 个音符一一对应（按休止切分的四段 61 / 156=95+61 / 155=94+61 / 76=61+15 全部吻合），所以 `tools/midi_to_score.py` 可以直接逐个对齐生成乐谱。
- 音频与 MIDI 的时间对齐：实测混音的人声从 0 s 开始、180 BPM，与 MIDI 逐音一致（见 PLAN.md 的检查记录）。

## 一首新歌需要做什么？

1. 主旋律 MIDI（单声部，歌词写在 MIDI 的 lyric 事件里，或者另给 `-l 歌词.txt`）；
2. 可选：伴奏 wav；
3. `python -m uta sing 歌.mid -a 伴奏.wav`。

不需要改代码、不需要按歌调参数。验证：用一首完全独立的新歌《小星星》（新写的 42 音符 MIDI，歌词内嵌在 MIDI 里）
跑 `python -m uta sing twinkle.mid -o twinkle.wav`，0.4 秒出结果，自检 42/42 音符在 ±50 音分内（中位 11 音分）。

## 自检

`python tools/check_render.py 乐谱.txt 人声.wav [--verbose]`

- 对 ≥0.3 s 的音符取后半段做自相关（抛物线插值）测音高，与乐谱比较；同时报告 RMS / 峰值 / 削波数。
- v0.1 在整首歌上的结果：258/258 在 ±50 音分内，中位误差 13.1 音分，98.1% 在 ±25 音分内，无削波；混音峰值 −1.0 dBFS。

## 已知限制

- 内置声库是共振峰合成的「电子歌姬」音色（预期如此）；想更真实就替换成真人录音采样。
- 180 BPM 下 0.5 拍 = 167 ms，带声母的音节韵母只剩 ~80 ms，会比较赶；这是原曲速度决定的。
- PSOLA 建议变调比 0.5×–2×（本曲 G3–E5 相对 392 Hz 声库是 0.5×–1.68×）。
- v1 只支持中文拼音歌词（日文假名以后可以照 `pinyin.py` 的方式加表）。

## 版本管理

- 仓库只入库源码 / 乐谱文本 / 工具 / 文档；`voicebank/`、`out/`、`演示歌曲/`（原素材，体积大且有版权）、任何密钥都写进了 `.gitignore`。
- 提交按模块拆分（dsp → pinyin → voicebank → psola → score → singer → post → cli → scores/tools → docs）。
