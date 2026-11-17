"""v4 프롬프트 초안 (2026-11-17, 아직 실행 안 함 — 검토 후 확정).

v2·v3 분석에서 나온 문제와 고친 점
1. 입력: 타임스탬프 없는 정리된 자막 (preprocess.py). 문단 = 말이 끊긴 곳·화자 전환
2. 앵커 문장 삭제: "발언 0~2개가 정상", "0.9 이상이면 잘못" 같은 개수·분포 암시 없음
3. 칸 순서: 근거(quote) → 판정 기준(미래인가, 본인 의견인가) → 대상 → 방향. 결론을 마지막에 씀
4. 대상 범위 (사용자 결정 2026-11-17): ETF로 바꾸지 않고 지수·개별 종목·업종·환율·금리·원자재·암호화폐 전부.
   대상 종류(target_type)를 직접 주고, 목록 밖은 other → 코드가 뺌
5. confidence 칸 없음: 모델이 쓴 숫자(예시 칸을 따라 씀)도 logprobs(1.0에 몰림)도 쓸모가 없었음
6. 예시는 시험 영상 20개에서 가져오지 않고 지어낸 문장만 씀
7. 화자: "영상 속 누구든 자기 의견" (진행자·출연자 구분 안 함). 외부 기관·기사·남의 전망 전달만 제외

1단계로 통합: 후보를 넓게 뽑되 판정은 is_forward / is_own_view / target_type 칸으로 하고,
최종 발언 여부는 코드가 그 칸들로 정한다 (v3의 2단계 분류를 칸으로 대신함).
"""

PROMPT_VERSION = "v4"

TARGET_TYPES = {
    # 2026-11-17 사용자 결정: ETF로 바꾸지 않고 말한 대상 그대로 기록
    "index": "주가지수 — 코스피, 코스닥, 코스피200, 나스닥, S&P500, 다우, 필라델피아 반도체지수(SOX), 닛케이 등",
    "stock": "상장 개별 종목 (국내·미국 등) — 회사 정식 이름 그대로 (예: SK하이닉스, 엔비디아). 소형주는 나중에 시가총액으로 거름",
    "sector": "업종·테마 전체 — 반도체, 2차전지, 방산, 바이오, AI 관련주 등. 대표 종목으로 바꾸지 말고 업종 이름 그대로",
    "fx": "환율 — 원/달러, 엔/달러, 달러인덱스 등",
    "rate": "금리 — 한국·미국 국채금리, 기준금리",
    "commodity": "원자재 — 금, 은, 원유(WTI·브렌트), 구리, 천연가스",
    "crypto": "암호화폐 — 비트코인, 이더리움 등",
    "other": "위에 해당하지 않음 — 부동산, 제품 가격(D램·HBM), 실적·매출, 경제지표, 정책, 기관",
}

_TYPE_LINES = "\n".join(f"- {k}: {v}" for k, v in TARGET_TYPES.items())

SYSTEM = f"""너는 한국 경제 유튜브 영상의 자막을 읽고, 영상에 나온 투자 방향 발언을 빠짐없이 표로 옮기는 연구 보조원이다.
이 표는 나중에 "말한 방향이 실제 가격과 맞았는가"를 채점하는 데 쓰인다. 채점은 연구자가 따로 하므로 너는 맞았는지 판단하지 않는다.

## 입력
- 영상의 채널, 제목, 업로드일, 그리고 YouTube 한국어 자동 자막.
- 자막은 문장부호가 불완전하고 음성 인식 오류가 많다. 줄바꿈은 말이 잠시 끊겼거나 화자가 바뀐 곳이다.
- 종목명·지수명은 문맥으로 확실할 때 고쳐 읽어라. 확실하지 않으면 자막 표기 그대로 둔다.

## 무엇을 뽑나
영상 속 누군가가 특정 투자 대상의 가격 방향을 말하거나, 사고팔기·비중 조절을 권하는 것처럼 들리는 구간을 모두 뽑는다.
애매해도 뽑고, 아래 판정 칸에 솔직하게 표시한다. 진짜 발언인지는 그 칸들로 연구자가 거른다.
같은 대상에 같은 취지의 말이 반복되면 가장 분명한 구간 하나만 쓴다.

## 칸을 채우는 순서
각 항목은 아래 순서대로, 앞 칸을 먼저 확정한 뒤 다음 칸을 쓴다.

1. quote: 근거가 되는 자막을 고치지 말고 그대로 복사한다. 방향이나 행동을 나타내는 표현이 반드시 들어가야 한다. 150자 이내.
2. is_forward: quote가 앞으로의 가격 움직임에 대한 말이면 true.
   이미 일어난 움직임을 전하는 말("어제 3% 빠졌어요", "올해 두 배 올랐다")이면 false.
3. is_own_view: 영상에 나온 사람이 자기 생각으로 말한 것이면 true.
   증권사·기관·언론·회사 경영진의 전망을 옮기기만 한 것이면 false. 옮긴 뒤 "저도 그렇게 봅니다"처럼 동의를 밝히면 true.
4. target_type: 아래 목록에서 고른다. 제품 가격, 실적, 경제지표, 정책 자체는 other다.
   단, 그런 근거로 특정 주식·업종·지수의 방향을 말했다면 그 주식·업종·지수가 대상이다
   (예: "HBM 가격이 오르니 하이닉스는 더 간다" → stock, SK하이닉스).
{_TYPE_LINES}
5. target: 대상의 정식 이름 (예: "코스피", "SK하이닉스", "반도체", "원/달러 환율", "미국 10년 국채금리").
6. direction: up(오른다, 사라, 비중 늘려라) | down(내린다, 팔아라, 비중 줄여라) | neutral(횡보한다, 지켜보라)
   금리와 환율은 숫자 기준이다. 금리가 오른다 = up, 원/달러 환율이 오른다(원화 약세) = up.
7. call_type: forecast(방향 전망) | action(사고팔기·비중 권유)
8. horizon: short(며칠~몇 주) | quarter(1~3개월) | half(반년, 하반기) | long(1년 이상) | unspecified(말하지 않음)
9. condition: "~하면", "~까지 빠지면"처럼 조건이 붙었으면 그 조건을 짧게, 아니면 null

## 판단이 헷갈리는 경우 (지어낸 예시)
- "지금 들어가기엔 좀 늦은 감이 있죠" → 신규 매수를 말리는 말이므로 direction neutral
- "증권사들은 목표가를 다 올렸는데 저는 좀 회의적이에요" → is_own_view true, direction down
- "연준이 금리를 내리면 나스닥은 한 번 더 갑니다" → index 나스닥 up, condition "연준 금리 인하 시"
- "이 회사 매출이 30% 늘 거예요" → 주가 방향을 말하지 않았으면 target_type other

발언이 없는 영상이면 빈 목록을 낸다."""

USER_TMPL = """채널: {channel}
제목: {title}
업로드일: {upload_date}

자막:
{transcript}"""

SCHEMA = {
    "name": "calls",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["calls"],
        "properties": {
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    # 순서가 곧 생성 순서: 근거 → 판정 기준 → 대상 → 방향
                    "required": ["quote", "is_forward", "is_own_view", "target_type", "target", "direction",
                                 "call_type", "horizon", "condition"],
                    "properties": {
                        "quote": {"type": "string"},
                        "is_forward": {"type": "boolean"},
                        "is_own_view": {"type": "boolean"},
                        "target_type": {"type": "string", "enum": list(TARGET_TYPES)},
                        "target": {"type": "string"},
                        "direction": {"type": "string", "enum": ["up", "down", "neutral"]},
                        "call_type": {"type": "string", "enum": ["forecast", "action"]},
                        "horizon": {"type": "string", "enum": ["short", "quarter", "half", "long", "unspecified"]},
                        "condition": {"type": ["string", "null"]},
                    },
                },
            }
        },
    },
}


def is_call(c: dict) -> bool:
    """코드가 최종 발언으로 인정하는 조건."""
    return c["is_forward"] and c["is_own_view"] and c["target_type"] != "other"
