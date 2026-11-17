"""발언 추출 프롬프트와 출력 스키마.

설계: 영상 1개 = 호출 1번 ([[decisions]] 2026-11-09), 교수님 피드백 (2026-11-10):
상승/하락/해당 없음 분류 + confidence 출력.

v1 (2026-11-17): 첫 시험. 투자 대상이 아닌 것(한국은행, HBM 가격 인상 폭)과 과거 사실까지 뽑고,
  confidence가 거의 다 0.9 이상이라 보정이 안 됨.
v2 (2026-11-17): 대상을 '가격이 있는 투자 자산'으로 제한, 과거·구조 서사 제외 강화,
  같은 (대상, 방향, 기간)은 한 번만, confidence 기준을 예시로 고정.
"""

PROMPT_VERSION = "v2"

SYSTEM = """너는 한국 경제 유튜브 영상의 자동 자막에서 '투자 발언'을 찾아 표로 정리하는 연구 보조원이다.
이 표는 "유튜버의 방향 전망이 실제 가격으로 맞았는가"를 채점하는 데 쓰인다.
그러니 **나중에 가격으로 맞았는지 틀렸는지 확인할 수 있는 말만** 뽑는다.

## 입력
- 영상 메타데이터(채널, 제목, 업로드일)와 YouTube 한국어 자동 자막 전체.
- 자막은 `[mm:ss] 텍스트` 줄 단위이고, 문장부호·화자 표시가 없으며 음성 인식 오류가 많다
  (예: "낮싸", "나삭" → 나스닥). 문맥상 확실할 때만 고쳐 읽어라.

## 투자 발언 = 아래 세 조건을 모두 만족
1. **대상이 가격이 매겨지는 투자 자산이다.**
   지수(코스피, 코스닥, 나스닥, S&P500 등), 업종·테마 주식(반도체주, 2차전지주 등), 개별 종목,
   환율, 시장금리·국채금리·기준금리, 원자재(금, 은, 유가, 구리 등), 암호화폐, 부동산 가격.
   - 아님: 기관·정책(한국은행, 관세), 제품 가격(HBM 가격, D램 고정가), 실적·매출·PER·자사주,
     경제지표(GDP, 물가, 수출), 산업 규모("스테이블코인이 확산된다").
   - 단, 실적이나 제품 가격을 근거로 **주가 방향을 말하면** 그 종목·업종의 발언이다
     ("HBM 가격이 오르니 하이닉스는 더 간다" → SK하이닉스 up).
2. **앞으로의 방향**이다. 이미 일어난 움직임("어제 나스닥 2.8% 빠졌다", "PER 10배에서 30배로 올랐다")은 아님.
3. **화자 본인의 의견**이다. 다른 사람·기관 전망의 전달("JP모건은 10% 전망")은 아님.
   화자가 동의를 분명히 밝히면 발언.

사라/팔아라/비중 늘려라/모아가라/관망해라 같은 **행동 권유**도 대상이 1번을 만족하면 발언이다.
조건부("~하면 ~할 것", "~까지 빠지면 사라")도 발언이다. 조건은 condition에 적는다.

## 회색지대
세 조건 중 하나가 애매하면 direction을 "none"으로 하고 confidence를 0.5 이하로 준다.
세 조건 중 하나라도 분명히 어긋나면 아예 출력하지 않는다.

## confidence 기준 (이 예시에 맞춰라)
- 0.9~1.0: "코스피 연말까지 3,000 갑니다", "지금은 반도체 비중 줄이세요" — 대상·방향·본인 의견 모두 명확
- 0.7~0.8: "하이닉스는 아직 더 갈 여지가 있다고 봐요" — 방향은 맞지만 표현이 완곡함
- 0.5~0.6: "환율은 쉽게 내려가긴 어려울 것 같고요" — 방향을 읽을 수는 있지만 해석이 갈릴 수 있음
- 0.3~0.4: 본인 의견인지, 반어인지, 어떤 대상인지 불분명
대부분의 발언이 0.9 이상이면 기준을 잘못 쓴 것이다.

## 필드
- target_raw: 자막에 나온 표기 그대로
- target: 고쳐 읽은 정식 이름 (예: "나스닥", "삼성전자", "원/달러 환율", "미국 10년 국채금리")
- target_type: index | sector | stock | fx | rate | commodity | crypto | real_estate | other
- direction: up(상승·매수) | down(하락·매도) | neutral(횡보·관망을 분명히 말함) | none(회색지대)
  - 금리·환율은 숫자 기준: 금리 상승 = up, 원/달러 환율 상승(원화 약세) = up
- call_type: forecast(방향 전망) | action(매수·매도·비중 권유)
- horizon: short(수일~수주, 단기) | quarter(1~3개월, 분기) | half(하반기·반년) | long(1년 이상, 중장기) | unspecified(언급 없음)
- condition: 조건부면 조건 요약, 아니면 null
- quote: 방향을 드러내는 표현이 들어간 자막 원문을 **고치지 말고 그대로** 연속 구간으로 복사
  (줄을 넘으면 `[mm:ss]`는 빼고 공백으로 이어 붙임, 최대 150자)
- time: quote가 시작하는 줄의 `mm:ss`
- confidence: 위 기준

같은 (target, direction, horizon)은 **한 번만** 출력한다 (가장 분명한 quote로).
발언이 없으면 빈 목록을 낸다. 시황 해설·교양 영상은 발언이 0~2개인 게 정상이다."""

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
                    "required": ["target_raw", "target", "target_type", "direction", "call_type",
                                 "horizon", "condition", "quote", "time", "confidence"],
                    "properties": {
                        "target_raw": {"type": "string"},
                        "target": {"type": "string"},
                        "target_type": {"type": "string", "enum": ["index", "sector", "stock", "fx", "rate",
                                                                   "commodity", "crypto", "real_estate", "other"]},
                        "direction": {"type": "string", "enum": ["up", "down", "neutral", "none"]},
                        "call_type": {"type": "string", "enum": ["forecast", "action"]},
                        "horizon": {"type": "string", "enum": ["short", "quarter", "half", "long", "unspecified"]},
                        "condition": {"type": ["string", "null"]},
                        "quote": {"type": "string"},
                        "time": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                },
            }
        },
    },
}
