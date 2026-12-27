# AnlingVox（安陵声库）

用「预录采样 + 拼接 + 后期算法」做虚拟歌姬的小型合成器。输入一份文本乐谱，输出一段能唱的 WAV。

- **拼接式合成**：声库是一堆「声母 / 韵母」采样（wav + manifest.json），唱一句就是把声母和韵母拼起来。
- **TD-PSOLA 变调变速**：韵母采样按目标音高轨迹重排颗粒，任意音高、任意时长，共振峰保持不变（升调不花栗鼠）。
- **人声化音高曲线**：滑音（portamento）、颤音（vibrato）、句首上滑（scoop）、微漂移。
- **后期处理链**：高通 → EQ → 共振峰偏移（角色化）→ 压缩 → 饱和 → **去齿音（de-esser）** → 立体声合唱 → 卷积混响 → 前视限幅 → 与伴奏混音。
- **纯 numpy + scipy**，48 kHz。

## 快速开始（开箱即用）

```bash
pip install -r requirements.txt           # numpy + scipy

# 一条命令出成品：MIDI（内嵌歌词）或乐谱 +（可选）歌词文件 +（可选）伴奏
python -m anlingvox sing 你的歌.mid -a 伴奏.wav -o out/我的歌.wav
python -m anlingvox sing 你的歌.mid -l 歌词.txt -a 伴奏.wav      # 歌词在外部文件里

# 仓库自带的示例（公有领域旋律《小星星》，用 la 演唱）
python -m anlingvox sing scores/xiaoxingxing.txt -o out/xiaoxingxing.wav
```

`sing` 会自动完成：MIDI→乐谱转写（歌词可来自 MIDI 内嵌的 lyric 事件或 `-l` 文件，格式为每行 `拼音 | 汉字` 或一行拼音）→ 声库不存在就自动生成 → 拼接渲染 → 后期处理 → 与伴奏混音 → 写出 `out/<名字>.wav` 和 `out/<名字>_vocal.wav`。不需要任何按歌调参。

其他命令：

```bash
python -m anlingvox build-voicebank            # 手动生成声库（voicebank/）
python -m anlingvox info                       # 看看声库里有什么
python -m anlingvox render 乐谱.txt -o out/x.wav [-a 伴奏.wav] [选项]   # 渲染 / 调角色参数
```

渲染速度：42 个音符的示例约 0.4 秒；448 个音符、202.7 s 的整曲约 5 秒。

默认开启的「真人化」处理（都可用选项关掉）：

- 声母提前到拍点之前、元音正好落在拍点上（`--no-lead` 关）；
- 乐句力度弧线、音高越高略响、长音自然渐弱、颤音延迟进入/渐强/速率微摆并带音量起伏（`--no-humanize` 关）；
- 休止后的乐句起点前有一小口吸气声（`--no-phrase-breath` 关，`--breath-level-db` 调电平）；
- 声库里元音带 5 个共振峰（含 ~4.8 kHz 的 F5），ie / ian / üe / üan 用 ê [ɛ] 而不是 [ɤ]，zhi/chi/shi/ri 用舌尖后元音 [ʅ]，
  声门源倾斜 1/k^1.75，气声噪声随声门开合调制，5 个音高各一套样本；
- 协同发音：元音开头按前一个音（声母部位 / 上一个韵母的收尾）做 30 ms 的共振峰过渡（`--no-coart` 关）。

## 目录结构

```
AnlingVox/
├── anlingvox/
│   ├── dsp.py        # WAV 读写、biquad、谐振器、压缩、限幅、合唱、混响 IR、倒谱共振峰偏移
│   ├── pinyin.py     # 拼音音节 → (声母, 韵母)；y/w/ju/qu/xu 等拼写规范化
│   ├── voicebank.py  # 共振峰合成器：生成中文声母/韵母采样 + manifest；Voicebank 加载器
│   ├── psola.py      # TD-PSOLA 渲染；make_time_map（采样器式循环时间映射）
│   ├── midi.py       # 最小 MIDI 读取（tempo/音符/内嵌歌词）+ 生成乐谱文本
│   ├── score.py      # 纯文本乐谱解析
│   ├── singer.py     # 音符渲染：声母拼接 + 韵母 PSOLA + 音高曲线 + 连音交叉淡化
│   ├── post.py       # 后期链 + 与伴奏混音
│   └── cli.py        # python -m anlingvox ...
├── tools/
│   └── midi_to_score.py   # 主旋律 MIDI + 歌词拼音 → 乐谱文本
├── scores/
│   └── xiaoxingxing.txt   # 示例乐谱：公有领域旋律《小星星》（42 音符，la 演唱）
├── LICENSE            # MIT + No Capture License (MITNC-1.1，source-available，非 OSI 开源)
├── PLAN.md            # 项目计划与实现记录（含开发期验证数据）
├── requirements.txt
├── voicebank/         # build-voicebank 的输出（不入库，可随时重建）
└── out/               # 渲染输出（不入库）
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
- `!tempo` 拍/分钟；其余指令见 `anlingvox/cli.py` 的 render 选项。

## 声库

`python -m anlingvox build-voicebank [--f0 392] [--breath-db -36] [--out voicebank]`

- **37 个韵母**：`a o e i u v er ii ai ei ao ou an en ang eng ong ia ie iao iu ian in iang ing iong ua uo uai ui uan un uang ueng ve van vn`
  （`v` = ü，`ii` = 舌尖元音）。复韵母用一组元音目标按时间滑动（时变级联共振峰），带入声门脉冲源 + 气声，整段合成一个采样；每个采样带一个稳态循环区（整数个周期，循环无缝）。
- **21 个声母**：`b p m f d t n l g k h j q x zh ch sh r z c s`。塞音/塞擦音/擦音用带通噪声 + 爆破/送气包络区分不送气/送气；`m n l r` 是浊辅音，用共振峰合成。每个清声母有 3 个噪声变体（`initials/<声母>_1/_2.wav`），渲染时随机选一个并做 ±6% 时间伸缩，避免每个字都是同一段噪声。
- 所有韵母在 5 个音高上各合成一套（默认 196 / 265 / 359 / 486 / 659 Hz，约隔 5 个半音，覆盖 G3–E5），
  渲染时按音符音高取最近的样本（PSOLA 最多变调 2.6 个半音）；`manifest.json` 的 `pitches` 和
  `finals[name]["pitches"]` 记录每套的 `file / dur / loop_start / loop_end / heads`，声母 `initials` 仍是单套（392 Hz 合成）。
- 元音里的**气声**（呼吸噪声层）：白噪声经同一套共振峰后，再做 4 阶 3.5 kHz 低通整形（让气声集中在元音音色附近、高频滚降），电平由 `--breath-db` 控制（默认 −36 dB 相对发出声；−50 几乎无气声，−30 更沙哑）。
- **换成自己的录音**：只要 wav 和 manifest 结构一致（`finals/<韵母>.wav`、`initials/<声母>.wav`），改 `manifest.json` 里对应的 `f0` / 循环区间即可，合成器只读 manifest；并在 manifest 里写 `"source": "custom"`，防止内置声库的参数签名检查把它当成旧版内置声库自动重建。
- **参数签名**：内置声库的 manifest 记有生成参数签名（`signature`），合成器参数更新后旧声库会被自动识别并重建。

## 渲染参数（常用）

```bash
python -m anlingvox render 乐谱.txt -o out/x.wav [选项]
  --voicebank DIR          声库目录（默认 voicebank）
  --accompaniment WAV      伴奏；给出就混音，否则只出人声
  --vocal-gain-db -3       人声 RMS 相对伴奏 RMS
  --vocal-stem PATH        另存人声轨
  --no-post                跳过后期链
  --no-deess               关掉动态齿音抑制（去齿音）
  --vibrato 0.35           颤音深度（半音）
  --formant-shift 1.0      >1 共振峰上移（更嫩），<1 下移（更熟）
  --reverb 0.22 --chorus 0.18 --drive 1.6
  --master-drive-db 2      混音进限幅器前的推量
```

## 示例与开发期验证

- 仓库自带 `scores/xiaoxingxing.txt`：公有领域旋律《小星星》，42 个音符，全部用 `la` 演唱，拿来就能跑。
- 开发期还用一首有版权的中文歌（主旋律 MIDI 448 音符 + 歌词 + 伴奏）做过整曲验证：自动转写乐谱 → 渲染 → 后期 → 混音，
  全流程约 5 秒（详见 PLAN.md 第 14 节的检查记录）。**那首歌的词曲、伴奏和转写结果版权归原作者，只留在本地，不入库。**

## 一首新歌需要做什么？

1. 主旋律 MIDI（单声部，歌词写在 MIDI 的 lyric 事件里，或者另给 `-l 歌词.txt`）；
2. 可选：伴奏 wav；
3. `python -m anlingvox sing 歌.mid -a 伴奏.wav`。

不需要改代码、不需要按歌调参数。验证：用一首完全独立的新歌《小星星》（新写的 42 音符 MIDI，歌词内嵌在 MIDI 里）
跑 `python -m anlingvox sing twinkle.mid -o twinkle.wav`，0.4 秒出结果，自检 42/42 音符在 ±50 音分内（中位 11 音分）。

## 已知限制

- 内置声库是共振峰合成的「电子歌姬」音色（预期如此）；想更真实就替换成真人录音采样。
- 180 BPM 下 0.5 拍 = 167 ms，带声母的音节韵母只剩 ~80 ms，会比较赶；这是原曲速度决定的。
- 多音高声库让 PSOLA 的变调比控制在 ±2.6 个半音以内（音域超出 G3–E5 很远时会重新变大）。
- v1 只支持中文拼音歌词（日文假名以后可以照 `pinyin.py` 的方式加表）。

## 许可与版本管理

- 代码以 **MIT + No Capture License（MITNC-1.1）** 发布（见 `LICENSE`，SPDX: `LicenseRef-MITNC-1.1`）。
  它等价于 MIT（可自由使用、修改、分发、商用），但对「训练了公开数据、又对公众做不对称研究限制或 VIP 分级」的 AI 实验室（Excluded Party）不授予任何权利；
  `NC` = No Capture，**不是** NonCommercial。注意：这是 source-available 许可，不是 OSI 开源许可（GitHub 会显示 Other）。
  v0.6.0 及以前发布的版本仍是 MIT。- 仓库只入库源码 / 公有领域示例乐谱 / 工具 / 文档；`voicebank/`、`out/`、`*.wav`、第三方歌曲的乐谱与歌词、任何密钥都在 `.gitignore` 里。
- 提交按模块拆分（dsp → pinyin → voicebank → psola → midi/score → singer → post → cli → tools/demo → docs）。
