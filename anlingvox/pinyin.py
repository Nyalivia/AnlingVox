"""拼音 → (声母, 韵母) 规范化。

支持带声调数字的拼音（yue4）或无声调拼音（yue），把 y/w 开头的拼写还原成
韵母（yi→i, yue→ve, wu→u ...），并处理 ju/qu/xu → jv/qv/xv 之类的省略写法。
"""
from __future__ import annotations

import re

# 声母（按最长前缀匹配）
INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
            "g", "k", "h", "j", "q", "x", "r", "z", "c", "s"]

# y / w 开头的零声母音节 → 实际韵母
Y_MAP = {
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iu", "yan": "ian",
    "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
}
W_MAP = {
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui",
    "wan": "uan", "wen": "un", "wang": "uang", "weng": "ueng",
}

# 声库里的全部韵母
FINALS = [
    "a", "o", "e", "i", "u", "v", "er", "ii", "iir",
    "ai", "ei", "ao", "ou",
    "an", "en", "ang", "eng", "ong",
    "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "ui", "uan", "un", "uang", "ueng",
    "ve", "van", "vn",
]


def strip_tone(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[0-9]", "", s)
    s = s.replace("ü", "v").replace("u:", "v")
    return s


def parse(syllable: str):
    """拼音音节 → (initial, final)。initial 为空字符串表示零声母。"""
    s = strip_tone(syllable)
    if not s:
        raise ValueError("empty syllable")
    if s in Y_MAP:
        return "", Y_MAP[s]
    if s in W_MAP:
        return "", W_MAP[s]

    ini = ""
    rest = s
    for cand in INITIALS:
        if s.startswith(cand):
            ini, rest = cand, s[len(cand):]
            break

    # ju/qu/xu 里的 u 实际是 ü
    if ini in ("j", "q", "x") and rest.startswith("u"):
        rest = "v" + rest[1:]
    # bo po mo fo 实际读作 buo puo muo fuo
    if ini in ("b", "p", "m", "f") and rest == "o":
        rest = "uo"
    # zhi chi shi ri 的舌尖后元音 [ʅ]（卷舌）；zi ci si 的舌尖前元音 [ɿ]
    if ini in ("zh", "ch", "sh", "r") and rest == "i":
        rest = "iir"
    if ini in ("z", "c", "s") and rest == "i":
        rest = "ii"
    if ini == "" and rest == "i":
        return "", "i"
    if rest not in FINALS:
        raise ValueError(f"unknown final '{rest}' in syllable '{syllable}'")
    return ini, rest
