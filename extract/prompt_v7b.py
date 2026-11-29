"""v7b 프롬프트 (2026-11-18): v7 + 대상 이름을 스키마의 필수 칸으로 고정.

v7(대상 목록을 배열로 받음)을 gpt-4.1-mini로 돌리니 80분 영상에서 대상 30개 중 2개만 쓰고 멈췄다.
→ targets를 {대상 이름: [발언...]} 객체로 바꾸고 이름을 모두 required로 둬서, 형식상 전부 채워야 끝나게 한다.
영상마다 스키마가 달라진다. 발언 형식은 $defs에 한 번만 정의해 참조한다.
"""
import copy

import prompt_v7 as v7

PROMPT_VERSION = "v7b"
TARGET_TYPES = v7.TARGET_TYPES
USER_TMPL = v7.USER_TMPL
is_call = v7.is_call
SCHEMA = None  # 영상마다 prepare()가 만든다

SYSTEM = v7.SYSTEM.replace(
    "targets에 대상 목록의 **모든 대상을 목록 순서대로 한 번씩** 쓴다. 하나도 건너뛰지 않는다.\n"
    "target에는 목록 줄 맨 앞의 이름만 그대로 쓴다 (괄호·[문맥 확인]·— 뒤 메모는 쓰지 않는다).",
    "targets에는 대상 목록의 이름마다 칸이 하나씩 있다. **모든 칸을 목록 순서대로** 채운다.")
assert SYSTEM != v7.SYSTEM

# gpt-4.1-mini 첫 시험(2026-11-18): 금리·유가·환율 수준 전망을 is_price_view false로 보고 걸렀고,
# 반대로 점유율·수익성·이미 오른 주가 이야기를 true로 남겼다 → 대상 종류별 기준과 확인 질문을 덧붙인다.
_ANCHOR = '   - "경기가 좋아지니까 지금 주식 비중을 늘리세요" → true\n'
assert _ANCHOR in SYSTEM
SYSTEM = SYSTEM.replace(_ANCHOR, _ANCHOR + """   대상 종류별 기준:
   - 금리·환율·원자재·암호화폐: 그 **수준이 오르거나 내린다는 전망 자체가 가격 발언**이다 (true).
     - "국채 금리가 정점을 찍고 내려갈 것 같아요" → true
     - "환율은 결국 1,300원대로 내려올 겁니다" → true
     - "유가가 40불대까지 갈 수도 있어요" → true
   - 주식·지수·업종: 주가·지수·사고팔기·비중에 대한 말이어야 true. 회사의 점유율·수익성·실적이 좋아진다는 말만으로는 false.
     - "고금리가 길어질수록 빅테크 점유율이 더 커질 거예요" → false
     - "AI 기업들 수익성 증가율이 엄청나요" → false
   확인 질문: quote 안에 '주가·지수·금리·환율·유가가 오른다/내린다' 또는 '사라·팔아라·비중' 같은 말이 직접 있는가? 없으면 false.
""")

_CALL = copy.deepcopy(v7.SCHEMA["schema"]["properties"]["targets"]["items"]["properties"]["calls"]["items"])


def _schema(names):
    return {
        "name": "target_calls",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["targets"],
            "$defs": {"call": _CALL},
            "properties": {
                "targets": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(names),
                    "properties": {n: {"type": "array", "items": {"$ref": "#/$defs/call"}} for n in names},
                }
            },
        },
    }


def prepare(text):
    fields, info = v7.prepare(text)
    info["schema"] = _schema(info["targets"])
    return fields, info


def flatten(out, info):
    calls = []
    for name, cs in out["targets"].items():
        for c in cs:
            calls.append({**c, "target": name, "target_type": info["types"].get(name, "other"),
                          "in_list": name in info["types"]})
    skipped = [k for k in info["targets"] if k not in out["targets"]]
    return calls, skipped, []
