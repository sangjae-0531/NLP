"""v6a 프롬프트 (2026-11-18): v5 + 같은 호출 안에서 '목차(outline)'를 먼저 쓰게 함.

노리는 것
1. 긴 영상(30분+) 뒷부분 발언 누락 → 처음부터 끝까지 구간 목차를 먼저 쓰게 해서 뒷부분도 훑게 함
2. 사업 설명 vs 주가 발언 혼동 → 구간마다 핵심 주장과 '누구 의견인지'를 먼저 정리

호출 수는 v5와 같은 1번. calls 칸은 v5와 똑같아서 compare.py·뷰어·is_call 그대로 쓴다.
outline의 anchor는 코드가 자막에서 찾아 시각(anchor_time)을 붙인다 → 목차가 영상 끝까지 갔는지 확인용.
"""
import copy

import prompt_v5 as v5

PROMPT_VERSION = "v6a"
TARGET_TYPES = v5.TARGET_TYPES
USER_TMPL = v5.USER_TMPL
is_call = v5.is_call

_OUTLINE = """## 먼저 목차를 쓴다 (outline)
calls를 쓰기 전에, 자막을 **처음부터 끝까지** 읽으며 영상을 내용이 바뀌는 곳마다 구간으로 나눠 목차를 쓴다.
영상 길이에 따라 4~20개 구간. 뒷부분을 건너뛰지 말고 마지막 구간까지 쓴다.
각 구간:
- anchor: 그 구간이 시작되는 자막을 글자 그대로 10~30자 복사 (위치 확인용)
- topic: 무엇을 이야기하는지 한 줄
- targets: 그 구간에서 가격 방향이나 사고팔기가 언급된 투자 대상 이름 (없으면 빈 목록). 근거 지표·제품·정책은 넣지 않는다.
- whose: own(화자 본인 생각) | relayed(증권사·기관·언론·경영진 전망을 옮김) | mixed | none(전망 없음)

## 그다음 calls를 쓴다
목차의 targets에 나온 대상은 하나도 빠뜨리지 말고 해당 구간에서 발언을 찾아 calls에 옮긴다.
목차에 없던 발언을 찾으면 그것도 넣는다. whose가 relayed인 구간이라도 화자가 동의를 밝혔으면 is_own_view는 true다.

"""

_END = "발언이 없는 영상이면 빈 목록을 낸다."
assert _END in v5.SYSTEM
SYSTEM = v5.SYSTEM.replace(_END, _OUTLINE + _END)

SCHEMA = copy.deepcopy(v5.SCHEMA)
_s = SCHEMA["schema"]
_s["required"] = ["outline", "calls"]
# 속성 순서 = 생성 순서: outline을 먼저 쓰게 한다
_s["properties"] = {
    "outline": {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["anchor", "topic", "targets", "whose"],
            "properties": {
                "anchor": {"type": "string"},
                "topic": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "whose": {"type": "string", "enum": ["own", "relayed", "mixed", "none"]},
            },
        },
    },
    "calls": _s["properties"]["calls"],
}
SCHEMA["name"] = "outline_calls"
