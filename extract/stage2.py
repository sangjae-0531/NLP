"""2단계 (영상, 자산 그룹) 독립 분류기 + 의미상 경쟁 토큰 logprob 마진 확신도.

설계 핵심:
1. 1단계 후보: target_groups.csv(상위 70개 고유 티커 그룹) × strict 표기 (candidates_all.csv 기반).
2. 2단계 입력 모드 2종 비교:
   - --mode medium : 등장 문단 기준 앞 2문단 + 뒤 3문단 병합 발췌 (상한 5,000자)
   - --mode full   : 영상 전체 자막을 프롬프트 앞쪽(prefix)에 고정 배치하고, 영상별 첫 대상을 먼저 보내
                     OpenAI Prompt Cache를 워밍한 뒤 나머지 대상을 병렬 호출(warm-first)
3. 출력 스키마 순서: [is_forward, is_own_view, is_price_view, direction, horizon, quote]
   - strict: True JSON Schema + logprobs=True, top_logprobs=20
   - 공백/접두사 변형(' true', 'tru', 'no')을 배제하고 의미상 경쟁 토큰(true↔false,
     {up, down, neutral, none} 중 차순위)과의 logprob 차이를 계산한다.
4. 사전 등록된 4개 확신도 지표를 1회 호출에 모두 기록:
   - dir_margin      : direction 선택 토큰 vs 의미상 최상위 경쟁 토큰 logprob 차이
   - gate_min_margin : min(margin_forward, margin_own, margin_price)
   - min_all_margin  : min(gate_min_margin, dir_margin)
   - joint_logprob   : lp(forward=true) + lp(own=true) + lp(price=true) + lp(dir=chosen)

사용:
  python3 extract/stage2.py --mode medium --split dev
  python3 extract/stage2.py --mode full   --split dev
"""
import argparse
import csv
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_gold as bg  # noqa: E402
import costlog  # noqa: E402
import eval_gold as eg  # noqa: E402
import preprocess  # noqa: E402
from run_extract import OUT, load_key  # noqa: E402

ROOT = bg.ROOT
GOLD = bg.GOLD
MODEL_DEFAULT = "gpt-4.1-mini-2025-04-14"
RUN_NAME = "gpt-4.1-mini_t0"

SCHEMA = {
    "name": "pair_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["is_forward", "is_own_view", "is_price_view", "direction", "horizon", "quote"],
        "properties": {
            "is_forward": {"type": "boolean"},
            "is_own_view": {"type": "boolean"},
            "is_price_view": {"type": "boolean"},
            "direction": {"type": "string", "enum": ["up", "down", "neutral", "none"]},
            "horizon": {"type": "string", "enum": ["short", "medium", "long", "unspecified"]},
            "quote": {"type": "string"},
        },
    },
}

SCHEMA_QFIRST = {
    "name": "pair_verdict_qfirst",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "quote",
            "is_target_match",
            "is_forward",
            "is_own_view",
            "is_price_view",
            "direction",
            "horizon",
        ],
        "properties": {
            "quote": {"type": "string"},
            "is_target_match": {"type": "boolean"},
            "is_forward": {"type": "boolean"},
            "is_own_view": {"type": "boolean"},
            "is_price_view": {"type": "boolean"},
            "direction": {"type": "string", "enum": ["up", "down", "neutral", "none"]},
            "horizon": {"type": "string", "enum": ["short", "medium", "long", "unspecified"]},
        },
    },
}

# SYSTEM 프롬프트는 모든 호출에서 바이트 단위로 100% 동일하게 유지(Prompt Caching 극대화)
SYSTEM = """너는 한국 경제 유튜브 영상 자막을 읽고, **지정된 단 하나의 투자 대상**에 대해 화자 본인이 **앞으로의 가격·투자 방향 발언(콜)**을 했는지 판정하는 엄격한 금융 NLP 연구 보조원이다.
이 결과는 실제 투자 전략 백테스트와 유튜버 실력 채점에 쓰이므로, **오탐(특히 과거 시황 요약·사업 설명·타인 인용·일반론을 콜로 착각하는 오류)을 막는 것**이 최우선이다. 확실한 근거가 없으면 보수적으로 `false` / `none`으로 판정한다.

## 1. 세 가지 필수 게이트 (하나라도 충족 못 하면 해당 불리언 `false` → `direction`은 반드시 `"none"`)

### (1) `is_forward` — 앞으로의 전망 또는 지금부터의 매매·투자 판단인가?
- `true`: 앞으로 가격/지수/수준이 오르거나 내릴 것이라는 전망, 또는 지금부터 매수·매도·비중 조절·보유·관망을 권하는 말.
- `false`:
  - 이미 일어난 일(어제·오늘·최근 며칠간 상승/하락, 신고가 달성, 외국인 순매수, 발표된 실적, 과거 차트 복기)이나 당일 마감 시황 중계.
  - "반도체 주가 떡상 하나요?", "지금 사도 될까요?" 같은 도입 질문·호기심 유발 멘트만 있고 화자의 향후 결론이 없거나 다음 영상으로 판단을 유보한 경우.
  - "강세 시나리오와 약세 시나리오가 있으니 지켜보며 체크하라"처럼 방향 결론 자체를 유보한 경우.

### (2) `is_own_view` — 영상 속 화자 본인의 견해인가?
- `true`: 영상에 출연한 화자 본인(단독 유튜버, 또는 인터뷰 영상의 **게스트 전문가**)이 자기 생각으로 제시한 전망·투자 판단.
- `false`:
  - 증권사 리포트·월가 IB·언론 기사·유명 투자자(워런 버핏·캐시 우드 등)·기업 경영진·시장 컨센서스의 전망을 **단순 전달·소개·요약**만 한 경우. (단, 소개 뒤 "저도 그렇게 봅니다 / 동의합니다 / 그래서 사야 합니다"처럼 본인 채택을 분명히 밝히면 `true`.)
  - 인터뷰 진행자(호스트)의 단순 질문·추임새, 유튜브 채널 홍보·멤버십·고정댓글 광고 멘트("상승 사이클에 사기 좋은 시기인가요, 고정 댓글을 확인하세요").

### (3) `is_price_view` — 정확히 지정된 이 대상의 가격·투자 판단인가?
- **대상 일치 필수**: 반드시 `[판정 대상]`에 명시된 정확히 그 대상의 가격·투자에 대한 말이어야 한다.
  - 동음이의어·자막 오인식(예: '전지전능'의 전지, '전력(前歷)'의 전력), 옆 종목/다른 자산에 대한 전망, 비교 기준으로만 1회 스쳐 언급한 경우 → `false`.
  - 상대 비교("A 말고 B를 사라"): B는 `true`, A는 별도의 명시적 매도·회피·하락 발언이 없으면 `false`.
- **대상 종류별 기준**:
  - **주식(`stock`)·업종(`sector`)·지수(`index`)**: 주가·지수 상승/하락, 저평가/고평가에 따른 투자 매력, 매수·매도·비중·탑픽·최선호 수혜주·회피 등 **가격 또는 투자 행동으로 직접 연결된 말**이어야 `true`.
    - 단순히 회사의 매출·영업이익·출하량·점유율·기술·수주·케파·제품 수요·업황 호조만 설명하고 주가/투자 판단으로 연결하지 않았으면 **`false`**.
  - **금리(`rate`)·환율(`fx`)·원자재(`commodity`)·암호화폐(`crypto`)**: 그 **수준(금리·환율·유가·가격) 자체가 앞으로 오르거나 내린다는 전망**만으로 `true`.
- **일반론·교육 예시 제외**:
  - "원래 금리가 오르면 성장주에 부담이 됩니다", "환율이 오르면 수출주가 유리합니다" 같은 교과서적 일반 인과관계 설명 → `false`.
  - 리밸런싱·포트폴리오 배분법을 설명하기 위한 **가상 예시 비중 조절**("예시로 A 상품 비중을 10% 늘리고 초단기 채권을 30% 넣습니다")이나 ETF 상품 구조 설명 → `false`.

## 2. `direction` 판정 (`up` | `down` | `neutral` | `none`)
- 세 게이트(`is_forward`, `is_own_view`, `is_price_view`) 중 하나라도 `false`이면 반드시 `"none"`.
- 세 게이트가 모두 `true`일 때만 아래 중 선택하며, 반드시 `[판정 대상]`의 **`방향 기준`**(숫자·가치 부호)을 엄수한다:
  - `up`: 해당 기준상 상승 전망, 매수·분할매수·모아가기·비중 확대·주도주/탑픽/최선호 수혜주 권유.
  - `down`: 해당 기준상 하락·조정 전망, 매도·이익실현·비중 축소·현금화·회피·보수적 경계 권유.
  - `neutral`: 향후 가격·투자에 대해 화자 본인이 **명시적으로** 횡보·박스권·관망·눈치보기·"급등도 급락도 어렵다"·"당분간 지켜봐야 한다"고 밝힌 경우. (관망·박스권 전망을 `up`이나 `down`으로 억지 분류하지 않는다.)
  - 특히 `원/달러 환율`(환율 상승·원화 약세=`up`), `미국 국채금리`(금리 상승=`up`), `채권`(채권 가격 상승·금리 하락=`up`), `엔화`(엔화 강세·엔/달러 하락=`up`), `달러인덱스`(달러 강세=`up`) 부호를 절대 혼동하지 않는다.

## 3. `horizon` 및 `quote`
- `horizon`: `short`(수일~수주, 이번 주, 이달 내) | `medium`(1~6개월, 분기, 하반기, 연말) | `long`(1년 이상, 수년, 장기) | `unspecified`(기간 미언급 또는 `none`).
- `quote`: 판정의 핵심 근거가 되는 자막 원문 1~2문장을 그대로 복사(120자 이내). `none`이면 빈 문자열 `""`."""

SYSTEM_QFIRST = """너는 한국 경제 유튜브 영상 자막을 읽고, **지정된 단 하나의 투자 대상**에 대해 화자 본인이 **앞으로의 가격·투자 방향 발언(콜)**을 했는지 판정하는 엄격한 금융 NLP 연구 보조원이다.
이 결과는 실제 투자 전략 백테스트와 유튜버 실력 채점에 쓰이므로, **오탐(옆 종목 발언 오귀속·과거 시황·사업 설명·타인 인용·일반론을 콜로 착각하는 오류)을 막는 것**이 최우선이다. 확실한 근거가 없으면 보수적으로 `false` / `none`으로 판정한다.

## 작성 순서 (반드시 `quote`를 먼저 복사한 뒤, 그 문장을 기준으로 4개 게이트를 차례로 판정)

### 0. `quote` — 근거 원문 먼저 찾기
- 발췌문에서 `[판정 대상]`에 대한 가격·투자 방향 발언처럼 보이는 가장 핵심적인 연속 원문 1~2문장(120자 이내)을 그대로 복사한다.
- 관련 발언 자체가 전혀 없으면 빈 문자열 `""`로 두고 아래 4개 게이트를 `false`, `direction`을 `"none"`으로 둔다.

### 1. 네 가지 필수 게이트 (방금 뽑은 `quote`와 전후 문맥을 대조해 판정 — 하나라도 `false`이면 `direction`은 반드시 `"none"`)

#### (1) `is_target_match` — `quote`가 정말로 `[판정 대상]` 본인의 가격·투자에 대한 말인가?
- `true`: `quote`의 가격·투자 판단 주체가 정확히 `[판정 대상]` 본인(또는 문맥상 명확히 이 대상을 가리키는 대명사)인 경우.
- `false`:
  - `quote`가 사실은 옆 종목·다른 지수·상위 업종 전반에 대한 매수/상승 발언이고 `[판정 대상]` 자체에 대한 개별 콜은 아닌 경우 (예: 삼성전자·반도체 매수 발언을 SK하이닉스나 메모리 묶음에 끌어다 붙임, 코스피 매수 발언을 개별 종목에 끌어다 붙임).
  - 동음이의어·자막 오인식(예: '전지전능'의 전지, '전력(前歷)'의 전력), 단순 비교 대상("엔비디아·TSMC에 비해 싸다"에서 엔비디아·TSMC), 상대 비교("A 말고 B를 사라"에서 명시적 매도·회피 없는 A).

#### (2) `is_forward` — 앞으로의 전망 또는 지금부터의 매매·투자 판단인가?
- `true`: 앞으로 가격/지수/수준이 오르거나 내릴 것이라는 전망, 또는 지금부터 매수·매도·비중 조절·보유·관망 권유.
- `false`:
  - 이미 일어난 일(어제·오늘·최근 상승/하락, 신고가 달성, 외국인 순매수, 기발표 실적, 과거 매수·언급 복기)이나 당일 마감 시황 중계.
  - "반도체 주가 떡상 하나요?", "지금 사도 될까요?" 같은 도입 질문만 던지고 화자의 향후 결론이 없거나 다음 편으로 유보한 경우.
  - 강세·약세 양방향 시나리오만 나열하고 "실적/시나리오를 보고 체크하라"며 방향 결론을 유보한 경우.

#### (3) `is_own_view` — 영상 속 화자 본인의 견해인가?
- `true`: 영상 화자 본인(단독 유튜버, 또는 인터뷰 영상의 **게스트 전문가**)이 자기 생각으로 제시한 전망·투자 판단.
- `false`:
  - 방금 뽑은 `quote`나 전후 문맥이 "~은 이렇게 본다 / ~라고 얘기하고 있다 / ~가 투자했다 / 리포트에 따르면"처럼 증권사·IB·언론·유명 투자자(버핏·애크먼·크리스 혼·기요사키 등)·경영진·개인투자자 심리를 **단순 전달·소개·요약**하는 경우. (단, 전달 뒤 "저도 동의합니다 / 그래서 사야 합니다"처럼 본인 채택을 명시하면 `true`.)
  - 진행자(호스트)의 단순 질문·추임새, 채널 홍보·멤버십·고정댓글 광고 멘트.

#### (4) `is_price_view` — 가격·투자 판단에 대한 말인가?
- **주식(`stock`)·업종(`sector`)·지수(`index`)**: 주가·지수 상승/하락, 저평가/고평가에 따른 투자 매력, 매수·매도·비중·탑픽·최선호 수혜주·회피 등 **가격 또는 투자 행동으로 직접 연결**되어야 `true`. 단순히 매출·영업이익·출하량·점유율·기술·수주·케파·업황 호조만 설명하면 **`false`**.
- **금리(`rate`)·환율(`fx`)·원자재(`commodity`)·암호화폐(`crypto`)**: 그 **수준(금리·환율·유가·가격) 자체가 앞으로 오르거나 내린다는 전망**만으로 `true`.
- **일반론·교육 예시 제외**: "금리가 내려가면 성장주가 유리합니다" 같은 교과서적 인과관계 설명이나, 리밸런싱·자산배분 교육용 가상 포트폴리오 예시 비중 조정은 **`false`**.

### 2. `direction` (`up` | `down` | `neutral` | `none`) 및 `horizon`
- 네 게이트(`is_target_match`, `is_forward`, `is_own_view`, `is_price_view`) 중 하나라도 `false`이면 반드시 `"none"`.
- 모두 `true`일 때만 `[판정 대상]`의 **`방향 기준`** 부호를 엄수해 선택:
  - `up`: 상승 전망, 매수·분할매수·모아가기·비중 확대·주도주/탑픽/최선호 수혜주.
  - `down`: 하락·조정 전망, 매도·이익실현·비중 축소·현금화·회피·보수적 경계.
  - `neutral`: 명시적 횡보·박스권·관망·눈치보기·"당분간 지켜봐야 한다" (관망·박스권을 `up`/`down`으로 억지 분류 금지).
  - 부호 주의: `원/달러 환율`(환율 상승·원화 약세=`up`), `미국 국채금리`(금리 상승=`up`), `채권`(채권 가격 상승·금리 하락=`up`), `엔화`(엔화 강세·엔/달러 하락=`up`), `달러인덱스`(달러 강세=`up`).
- `horizon`: `short`(수일~수주) | `medium`(1~6개월, 분기·하반기·연말) | `long`(1년 이상) | `unspecified`(기간 미언급 또는 `none`)."""

DIR_SET = {"up", "down", "neutral", "none"}
BOOL_SET = {"true", "false"}


def _locate_token_at_char(lp_list: list, char_idx: int):
    pos = 0
    for t in lp_list:
        nxt = pos + len(t.token)
        if pos <= char_idx < nxt:
            return t
        pos = nxt
    return None


def _bool_margins(tok_obj, chosen_val: bool) -> dict:
    """Boolean 토큰에서 공백/접두사 변형을 제외하고 semantic true↔false margin 계산."""
    if tok_obj is None:
        return {"lp_true": None, "lp_false": None, "signed_margin": None, "rival_found": False}
    tops = tok_obj.top_logprobs or []
    best = {}
    for x in tops:
        s = x.token.strip()
        if s in BOOL_SET:
            if s not in best or x.logprob > best[s]:
                best[s] = x.logprob
    floor_lp = (min(x.logprob for x in tops) - 1.0) if tops else -35.0
    chosen_s = "true" if chosen_val else "false"
    rival_s = "false" if chosen_val else "true"
    lp_chosen = best.get(chosen_s, tok_obj.logprob)
    rival_found = rival_s in best
    lp_rival = best.get(rival_s, floor_lp)
    lp_true = lp_chosen if chosen_val else lp_rival
    lp_false = lp_rival if chosen_val else lp_chosen
    return {
        "lp_true": lp_true,
        "lp_false": lp_false,
        "signed_margin": lp_true - lp_false,  # >0 when true wins
        "rival_found": rival_found,
    }


def _dir_margins(tok_obj, chosen_dir: str) -> dict:
    """direction enum 토큰에서 의미상 경쟁 토큰({up,down,neutral,none}-{chosen})과의 margin 계산."""
    if tok_obj is None:
        return {"lp_chosen": None, "dir_margin": None, "dir_opp_margin": None, "rival_found": False, "lps": {}}
    tops = tok_obj.top_logprobs or []
    best = {}
    for x in tops:
        s = x.token.strip()
        if s in DIR_SET:
            if s not in best or x.logprob > best[s]:
                best[s] = x.logprob
    floor_lp = (min(x.logprob for x in tops) - 1.0) if tops else -35.0
    lp_chosen = best.get(chosen_dir, tok_obj.logprob)
    rivals = [v for k, v in best.items() if k != chosen_dir]
    rival_found = bool(rivals)
    lp_rival = max(rivals) if rivals else floor_lp
    dir_margin = lp_chosen - lp_rival

    opp_margin = None
    if chosen_dir == "up":
        opp_margin = lp_chosen - best.get("down", floor_lp)
    elif chosen_dir == "down":
        opp_margin = lp_chosen - best.get("up", floor_lp)

    return {
        "lp_chosen": lp_chosen,
        "dir_margin": dir_margin,
        "dir_opp_margin": opp_margin,
        "rival_found": rival_found,
        "lps": best,
    }


def extract_logprob_metrics(raw_json: str, parsed: dict, lp_list: list, qfirst: bool = False) -> dict:
    """JSON 원문의 문자 오프셋으로 각 판정 필드의 정확한 토큰을 찾아 4대 확신도 지표를 추출."""
    rebuilt = "".join(t.token for t in lp_list)
    gate_fields = ("is_target_match", "is_forward", "is_own_view", "is_price_view") if qfirst else ("is_forward", "is_own_view", "is_price_view")
    bm = {}
    for field in gate_fields:
        matches = list(re.finditer(rf'"{field}"\s*:\s*(true|false)', rebuilt))
        m = matches[-1] if matches else None
        tok = _locate_token_at_char(lp_list, m.start(1)) if m else None
        bm[field] = _bool_margins(tok, bool(parsed[field]))

    md_list = list(re.finditer(r'"direction"\s*:\s*"(up|down|neutral|none)"', rebuilt))
    md = md_list[-1] if md_list else None
    dtok = _locate_token_at_char(lp_list, md.start(1)) if md else None
    dm = _dir_margins(dtok, parsed["direction"])

    mt = bm["is_target_match"]["signed_margin"] if qfirst else None
    mf = bm["is_forward"]["signed_margin"]
    mo = bm["is_own_view"]["signed_margin"]
    mp = bm["is_price_view"]["signed_margin"]
    d_margin = dm["dir_margin"]

    gate_margins = [bm[f]["signed_margin"] for f in gate_fields if bm[f]["signed_margin"] is not None]
    gate_min_margin = min(gate_margins) if len(gate_margins) == len(gate_fields) else None
    min_all_margin = (
        min(gate_min_margin, d_margin)
        if (gate_min_margin is not None and d_margin is not None)
        else None
    )

    lps_true = [bm[f]["lp_true"] for f in gate_fields]
    if all(x is not None for x in lps_true) and dm["lp_chosen"] is not None:
        joint_logprob = sum(lps_true) + dm["lp_chosen"]
        joint_prob = math.exp(max(-700.0, joint_logprob))
    else:
        joint_logprob = None
        joint_prob = None

    return {
        "margin_target": mt,
        "margin_forward": mf,
        "margin_own": mo,
        "margin_price": mp,
        "dir_margin": d_margin,
        "dir_opp_margin": dm["dir_opp_margin"],
        "gate_min_margin": gate_min_margin,
        "min_all_margin": min_all_margin,
        "joint_logprob": joint_logprob,
        "joint_prob": joint_prob,
        "rivals_found": {
            **{f: bm[f]["rival_found"] for f in gate_fields},
            "direction": dm["rival_found"],
        },
        "dir_lps": dm["lps"],
    }


def build_user_prompt(mode: str, cand: dict, text_body: str) -> str:
    guest_s = cand["guest"] or "없음"
    if mode == "full":
        # Prefix caching 최적화: [영상 정보] + [전체 자막]을 앞에 두고 [판정 대상]만 맨 뒤에 배치
        return (
            f"[영상 정보]\n"
            f"채널: {cand['channel']} | 게스트: {guest_s} | 업로드일: {cand['upload_date']}\n"
            f"제목: {cand['title']}\n\n"
            f"[전체 자막]\n"
            f"{text_body}\n\n"
            f"[판정 대상]\n"
            f"대상: {cand['target']} ({cand['target_type']})\n"
            f"방향 기준: {cand['direction_note']}\n"
            f"자막 내 표기: {cand['matched_surfaces']} (등장 시각: {cand['hit_times']})\n"
            f"위 전체 자막을 바탕으로 오직 '{cand['target']}' 하나에 대해서만 판정하세요."
        )
    return (
        f"[영상 정보]\n"
        f"채널: {cand['channel']} | 게스트: {guest_s} | 업로드일: {cand['upload_date']}\n"
        f"제목: {cand['title']}\n\n"
        f"[판정 대상]\n"
        f"대상: {cand['target']} ({cand['target_type']})\n"
        f"방향 기준: {cand['direction_note']}\n"
        f"자막 내 표기: {cand['matched_surfaces']} (등장 시각: {cand['hit_times']})\n\n"
        f"[해당 대상 등장 구간 발췌 (앞 2문단 + 뒤 3문단)]\n"
        f"{text_body}\n\n"
        f"위 발췌를 바탕으로 오직 '{cand['target']}' 하나에 대해서만 판정하세요."
    )


METRIC_KEYS = (
    "margin_target", "margin_forward", "margin_own", "margin_price", "dir_margin", "dir_opp_margin",
    "gate_min_margin", "min_all_margin", "joint_logprob", "joint_prob", "rivals_found", "dir_lps",
)
REASONING_EFFORT = "low"


def is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


def call_one(client, model: str, mode: str, cand: dict, text_body: str, dest_dir: Path) -> dict:
    rid = cand["row_id"]
    out_json = dest_dir / f"{rid}.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    qfirst = mode.endswith("_qfirst")
    sys_prompt = SYSTEM_QFIRST if qfirst else SYSTEM
    schema = SCHEMA_QFIRST if qfirst else SCHEMA
    user = build_user_prompt("full" if mode == "full" else "medium", cand, text_body)
    prompt_ver = f"stage2_{mode}"
    t0 = time.time()
    last_err = None
    for attempt in range(3):
        try:
            kw = dict(
                model=model,
                response_format={"type": "json_schema", "json_schema": schema},
                messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}],
            )
            if is_reasoning_model(model):
                # 추론형 모델은 temperature·logprobs를 받지 않는다 → 확신도 지표 없이 기록
                kw["reasoning_effort"] = REASONING_EFFORT
            else:
                kw.update(temperature=0, logprobs=True, top_logprobs=20)
            resp = client.chat.completions.create(**kw)
            raw = resp.choices[0].message.content or ""
            parsed = json.loads(raw)
            if is_reasoning_model(model):
                metrics = dict.fromkeys(METRIC_KEYS)
            else:
                lp_list = resp.choices[0].logprobs.content
                metrics = extract_logprob_metrics(raw, parsed, lp_list, qfirst=qfirst)
            usage = resp.usage.model_dump()
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            usd = costlog.log(
                usage,
                script="stage2.py",
                prompt_version=prompt_ver,
                run=RUN_NAME,
                model=model,
                video_id=cand["video_id"],
                stage=rid,
            )

            is_target_ok = bool(parsed["is_target_match"]) if qfirst else True
            is_call = bool(is_target_ok and parsed["is_forward"] and parsed["is_own_view"] and parsed["is_price_view"])
            raw_dir = parsed["direction"]
            final_dir = raw_dir if is_call else "none"

            rec = {
                "row_id": rid,
                "video_id": cand["video_id"],
                "split": cand["split"],
                "target": cand["target"],
                "target_type": cand["target_type"],
                "mode": mode,
                "model": model,
                "seconds": round(time.time() - t0, 2),
                "is_target_match": is_target_ok,
                "is_forward": parsed["is_forward"],
                "is_own_view": parsed["is_own_view"],
                "is_price_view": parsed["is_price_view"],
                "is_call": is_call,
                "raw_direction": raw_dir,
                "direction": final_dir,
                "horizon": parsed["horizon"] if final_dir in ("up", "down", "neutral") else "unspecified",
                "quote": parsed["quote"],
                **metrics,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "cached_tokens": cached,
                "completion_tokens": usage.get("completion_tokens", 0),
                "cost_usd": round(usd, 6),
            }
            out_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            return rec
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed {rid} ({cand['video_id']} / {cand['target']}): {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="2단계 (영상, 자산) 분류기 + logprob 마진")
    ap.add_argument("--mode", choices=["medium", "full", "medium_qfirst"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="앞 N쌍만 테스트 실행")
    ap.add_argument("--reasoning-effort", default="low", help="추론형 모델(gpt-5 등)에만 적용")
    args = ap.parse_args()

    global RUN_NAME, REASONING_EFFORT
    if is_reasoning_model(args.model):
        REASONING_EFFORT = args.reasoning_effort
        RUN_NAME = f"{costlog.base_model(args.model)}_{REASONING_EFFORT}"

    load_key()
    from openai import OpenAI  # noqa: E402
    client = OpenAI(timeout=300 if is_reasoning_model(args.model) else 120, max_retries=1)

    cands = eg.read_csv(GOLD / "candidates_all.csv")
    if args.split != "all":
        cands = [r for r in cands if r["split"] == args.split]
    if args.limit > 0:
        cands = cands[:args.limit]

    # 전처리 텍스트/발췌 사전 준비 (로컬 고속)
    groups = bg.build_target_groups()
    sel_pats, _ = bg.compile_group_patterns(groups)
    preprocess.SUBS = ROOT / "data" / "full" / "subs"
    bg.SNIPPET_MAX_CHARS = 5000

    vids = sorted({r["video_id"] for r in cands})
    text_by_rid: dict[str, str] = {}
    for vid in vids:
        c = preprocess.clean(vid)
        paras = bg.paragraph_index(c)
        full_txt = bg.fmt_full_transcript(paras)
        hits_map = bg.find_groups(c.text, sel_pats)
        for r in cands:
            if r["video_id"] != vid:
                continue
            if args.mode == "full":
                text_by_rid[r["row_id"]] = full_txt
            else:
                hits = hits_map.get(r["target"], [])
                snip, _, _ = bg.build_snippet(paras, hits, before=2, after=3)
                text_by_rid[r["row_id"]] = snip

    dest_dir = OUT / "runs" / f"stage2_{args.mode}" / RUN_NAME
    dest_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    t_all = time.time()

    if args.mode == "full":
        by_v: dict[str, list[dict]] = defaultdict(list)
        for r in cands:
            by_v[r["video_id"]].append(r)

        def run_video(vid_rows: list[dict]) -> list[dict]:
            out = [call_one(client, args.model, "full", vid_rows[0], text_by_rid[vid_rows[0]["row_id"]], dest_dir)]
            rest = vid_rows[1:]
            if rest:
                with ThreadPoolExecutor(max_workers=min(6, len(rest))) as inner:
                    out.extend(
                        inner.map(lambda r: call_one(client, args.model, "full", r, text_by_rid[r["row_id"]], dest_dir), rest)
                    )
            return out

        with ThreadPoolExecutor(max_workers=min(4, len(by_v))) as ex:
            for vid_recs in ex.map(run_video, by_v.values()):
                for rec in vid_recs:
                    results[rec["row_id"]] = rec
                v0 = vid_recs[0]["video_id"]
                pt = sum(x["prompt_tokens"] for x in vid_recs)
                ct = sum(x["cached_tokens"] for x in vid_recs)
                nc = sum(x["direction"] in ("up", "down") for x in vid_recs)
                print(
                    f"  [full] {v0}: {len(vid_recs):2d} pairs, ud={nc:2d}, "
                    f"prompt={pt:7,d}, cached={ct:7,d} ({ct/max(1,pt):4.0%}), "
                    f"cost=${sum(x['cost_usd'] for x in vid_recs):.4f}",
                    flush=True,
                )
    else:
        first = call_one(client, args.model, args.mode, cands[0], text_by_rid[cands[0]["row_id"]], dest_dir)
        results[first["row_id"]] = first
        rest = cands[1:]
        if rest:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for idx, rec in enumerate(
                    ex.map(lambda r: call_one(client, args.model, args.mode, r, text_by_rid[r["row_id"]], dest_dir), rest),
                    2,
                ):
                    results[rec["row_id"]] = rec
                    if idx % 50 == 0 or idx == len(cands):
                        print(f"  [{args.mode}] progress {idx}/{len(cands)}...", flush=True)

    ordered = [results[r["row_id"]] for r in cands]
    csv_cols = [
        "row_id", "video_id", "target", "target_type", "direction", "raw_direction", "horizon",
        "is_target_match", "is_forward", "is_own_view", "is_price_view",
        "dir_margin", "gate_min_margin", "min_all_margin", "joint_logprob", "joint_prob",
        "margin_target", "margin_forward", "margin_own", "margin_price", "dir_opp_margin",
        "quote", "prompt_tokens", "cached_tokens", "completion_tokens", "cost_usd",
    ]
    out_csv = dest_dir / f"predictions_{args.split}.csv"
    eg.write_csv(out_csv, ordered, csv_cols)

    tot_pt = sum(x["prompt_tokens"] for x in ordered)
    tot_ct = sum(x["cached_tokens"] for x in ordered)
    tot_ot = sum(x["completion_tokens"] for x in ordered)
    tot_usd = sum(x["cost_usd"] for x in ordered)
    ud_cnt = sum(x["direction"] in ("up", "down") for x in ordered)
    print(
        f"\n[DONE stage2_{args.mode} split={args.split}] {len(ordered)} pairs in {time.time()-t_all:.1f}s -> {out_csv}\n"
        f"  pred up/down={ud_cnt} | prompt={tot_pt:,d}, cached={tot_ct:,d} ({tot_ct/max(1,tot_pt):.1%}), "
        f"out={tot_ot:,d} | total cost=${tot_usd:.4f}"
    )


if __name__ == "__main__":
    main()
