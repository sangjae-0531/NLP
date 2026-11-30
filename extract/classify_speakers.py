"""전체 수집 영상(meta_main.tsv + meta_guest.tsv) 화자 귀속 분류 스크립트 (v3.2).

설계 원칙:
1. 메타데이터·제목 규칙 + 결정론적 자막 오프닝 검수(LLM 미사용, 100% 재현 가능)로
   전체 자막 보유 영상(>=60초)에 단일 개인 화자(speaker)와 유형(kind)을 부여한다.
2. 추적 대상 개인 화자 39명(메인 14 + 인터뷰 추적 게스트 25)의 개인 점수를 오염시키는
   비추적 외부 게스트(main_guest_other), 타 진행자(other_host), 다자토론·공동출연(multi_panel),
   동명이인(homonym), 장기 합본(compilation)을 본 추출 전에 분리한다.
3. 같은 (speaker, channel)의 ±30일 내 포함 영상 전체를 대상으로, 제목의 풀버전/통합본 표기 여부와
   무관하게 긴 영상을 묶음 후보로 보고 짧은 영상과의 자막 단어 2-gram 포함률(>=75%)을 비교한다.
   짧은 영상 합집합이 긴 영상의 >=80%를 채우면 긴 영상을 duplicate_full_version으로 제외하고
   (더 이른 업로드일 보존), 80% 미만이면 긴 영상을 유지하고 포함된 짧은 영상만
   duplicate_part_of_fv로 제외한다 (고유 분량 손실 방지).
4. 3의 두 번째 경우, 남긴 긴 영상이 흡수한 짧은 영상보다 늦게 올라오는 일이 대부분이다.
   콜 날짜가 처음 공개된 날보다 늦어지지 않도록 다음 열을 남긴다.
   - absorbed_clips: 남긴 긴 영상이 흡수한(제외된) 짧은 영상 ID 목록 (;로 구분)
   - absorbed_into: 제외된 짧은 영상이 흡수된 긴 영상 ID
   - first_seen_date: 자기 업로드일과 absorbed_clips 업로드일 중 가장 이른 날
   추출 후에는 콜의 quote를 absorbed_clips 자막에서 찾아(preprocess.locate),
   찾히면 그 클립 중 가장 이른 업로드일을 콜 날짜로 쓴다. first_seen_date는 영상 단위 하한일 뿐이다.

출력:
- data/full/video_speakers.csv (전체 자막 보유 영상 마스터 화자표)
- data/full/speaker_audit_log.csv (동명이인·공동출연·숨은게스트·중복풀버전 검수 기록)

사용:
  python3 extract/classify_speakers.py [--audit]
"""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "full"
CH_DIR = ROOT / "data" / "channels"
GOLD = ROOT / "data" / "gold"

BAR_CHARS = r"|ㅣ┃⎮│｜"
BAR_SPLIT_RE = re.compile(rf"[{BAR_CHARS}]")

# 직함 목록 ('국장' 제외, '님' 접미사 허용; 비표준 직함 부대표·법사·무극선생·중개사·부장판사 등 보강)
TITLES = sorted(
    """수석연구위원 수석연구원 책임연구원 선임연구원 선임매니저 투자전략가 펀드매니저 영업이사
    경제평론가 감정평가사 국회의원 미국변호사 부장판사 무극선생
    부대표 센터장 본부장 부서장 연구위원 연구원 애널리스트 이코노미스트 대표이사 공동대표 대표 이사장 이사
    상무 전무 부사장 사장 회장 부부장 부장 차장 과장 팀장 파트장 실장 단장 원장 소장 위원
    교수 박사 기자 특파원 작가 저자 평론가 세무사 회계사 변호사 변리사 관세사 노무사 중개사 판사 검사
    법사 PB PM 매니저 전략가 전문가 운용역 CIO CEO CTO CFO 파트너 VC 편집장 선생 고문 의장 의원
    엔지니어 프로 마스터 우승자 애널""".split(),
    key=len,
    reverse=True,
)
TITLE_RE = "|".join(map(re.escape, TITLES))

GUEST_RE = re.compile(
    rf"(?<![가-힣])([가-힣]{{2,4}})(?:\s+(?:[A-Za-z0-9가-힣·&()]+\s+){{0,2}}?|\s*)({TITLE_RE})(?:님)?(?![가-힣])"
)
REV_GUEST_RE = re.compile(
    rf"(?<![가-힣])({TITLE_RE})(?:님)?\s+([가-힣]{{2,4}})(?![가-힣])"
)
STRICT_DELIM_GUEST_RE = re.compile(
    rf"(?:[{BAR_CHARS}]|[-–—]\s*|\()\s*(?:[A-Za-z0-9가-힣·&,\s]{{0,45}}?)([가-힣]{{2,4}})\s+(?:[A-Za-z0-9가-힣·&()]+\s+){{0,2}}?({TITLE_RE})(?:님)?(?![가-힣])"
)

COMPILATION_RE = re.compile(r"몰아보기|모아보기")
FULL_VERSION_RE = re.compile(r"풀버전|풀영상|통합본|톻합본")
EXPLICIT_MULTI_PANEL_RE = re.compile(
    r"3자\s*토론|3인\s*토론|다자\s*토론|100분\s*토론|특집\s*토론|심층\s*토론"
)
TAIL_PERSON_X_RE = re.compile(r"(?<![가-힣A-Za-z])([가-힣]{2,3})\s*[xX×]\s*([가-힣]{2,3})(?![가-힣])")

# 괄호 직후 공백 허용 ('( ft.이선엽 이사 1부)' 버그 수정)
FT_PAREN_RE = re.compile(r"\(\s*(?:ft\.|feat\.|f\.)\s*([^)]+)\)", re.I)
ENG_PERSON_ROLE_RE = re.compile(
    r"\b(?:CEO|CIO|CTO|CFO|COO|VP|SVP|EVP|MD|Head|Founder|Co-?Founder|Partner|Professor|Prof\.|Dr\.|Chairman|Director|Analyst|Economist|Manager|Strategist)\b"
    r"|\b[A-Z][a-z]{2,}\s+[A-Z][A-Za-z']{2,}\b"
)
PART_CUE_RE = re.compile(r"[1-5]\s*부|풀버전|풀영상")

MAIN_CHANNEL_SPEAKER = {
    "AP투자연구소 김용재소장": "김용재(AP투자연구소)",
    "경제 읽어주는 남자(김광석TV)": "김광석(경읽남)",
    "이효석아카데미": "이효석(이효석아카데미)",
    "Jun's economy lab": "Jun(Jun's economy lab)",
    "오선의 미국 증시 라이브": "오선(미증시라이브)",
    "와조스키": "와조스키",
    "경제왕 김피비": "김피비(경제왕)",
    "가치남TV": "가치남TV",
    "웅덩이매매법 디벨롭몽 - 미국주식": "디벨롭몽",
    "소수몽키": "소수몽키",
    "내일은 투자왕 - 김단테": "김단테",
    "월텍남 - 월스트리트 테크남": "월텍남",
    "수페TV": "수페TV",
    "달팽이주식": "달팽이주식",
}
CHANNEL_SELF_NAMES = {
    "AP투자연구소 김용재소장": {"김용재"},
    "경제 읽어주는 남자(김광석TV)": {"김광석", "경읽남"},
    "이효석아카데미": {"이효석"},
    "Jun's economy lab": {"준", "전인구"},
    "오선의 미국 증시 라이브": {"오선"},
    "와조스키": {"와조스키"},
    "경제왕 김피비": {"김피비"},
    "가치남TV": {"가치남"},
    "웅덩이매매법 디벨롭몽 - 미국주식": {"디벨롭몽"},
    "소수몽키": {"소수몽키"},
    "내일은 투자왕 - 김단테": {"김단테"},
    "월텍남 - 월스트리트 테크남": {"월텍남"},
    "수페TV": {"수페"},
    "달팽이주식": {"달팽이"},
}
OTHER_MAIN_SPEAKER_BY_NAME = {
    "김광석": "김광석(경읽남)",
    "이효석": "이효석(이효석아카데미)",
    "김용재": "김용재(AP투자연구소)",
    "김단테": "김단테",
    "김피비": "김피비(경제왕)",
    "소수몽키": "소수몽키",
    "오선": "오선(미증시라이브)",
}

KEEP25_ALIAS_MAP = {
    "김두언": "빈센트",
    "빈센트": "빈센트",
    "양베리": "조규원",
    "조규원": "조규원",
    "염블리": "염승환",
    "염승환": "염승환",
    "이형수": "이형수",
    "월간아신": "이형수",
}
# 전수 소속·자막 검증으로 확인된 동명이인 차단 규칙
# - 이영훈(iM증권 영업이사) ≠ 이영훈 변호사(전 남부지검 검사)
# - 김지훈(빌리언스캠퍼스/훈훈한주식 대표) ≠ 김지훈 작가(ETF/비트코인 저자)
# - 김동엽(김동엽 대표) ≠ 김동엽 상무(미래에셋 투자와연금센터)
KEEP25_FORBIDDEN_ROLES = {
    "이영훈": ("변호사", "검사"),
    "김지훈": ("작가",),
    "김동엽": ("상무",),
}

NOT_NAMES = set(
    """삼성전자 하이닉스 코스피 코스닥 나스닥 반도체 이번 지금 미국 한국 중국 일본 유럽 증권 투자 시장 주식 경제
    삼프로 신사임당 머니 김작가 와이스트릿 오늘 내일 진짜 결국 전문 글로벌 테크 유안타증권 하나증권 키움증권
    연준 파월 트럼프 바이든 해리스 머스크 시진핑 푸틴 젤렌스키 버핏 알트만 젠슨황 좋은 바뀐 못한 강제
    빨아들일 무섭다 터트리는 가장 최고 대표 국내 해외 개인 기관 외인 외국인 정부 국회 대통령 한국은행
    우리나라 빅테크 자동차 배터리 원전 방산 조선 바이오 금리 환율 달러 물가 고용 경기 실적 주가
    스페이스X 스페이스 엔비디아 테슬라 애플 구글 아마존 메타 마이크로소프트 월가 뉴욕 월스트리트
    와튼스쿨 하버드 스탠포드 골드만삭스 모건스탠리 블랙록 버크셔 연합뉴스 조세일보 재정경제부 국민연금
    보잉 인텔 퀄컴 오픈AI 앤트로픽 팔란티어 마이크론 브로드컴 오라클 TSMC
    월러 보우먼 쿠팡 케빈워시 워시 옐런 베센트 철강산업 운영중이신 자영업 부동산 프랜차이즈
    경읽남 경제학교 북리뷰 클로즈업 콜라보 취중전망 책인싸 한접시 특집 토론 즉시분석 먼데이픽
    월간특강 경제강의 칠판강의 본인등판 기자재 소부장""".split()
)
BAD_TITLE_FOLLOW = re.compile(r"^(?:수혜주|종목|주식|기업|주|섹터|테마|지표|사례|AI|ai|의|가|는|은|를|을|로|에|도|까지|재)")

FT_TOPIC_WORDS = {
    "트럼프", "중국", "미국", "한국", "일본", "금리", "환율", "달러", "비트코인", "부동산",
    "월세", "전세", "번호이동", "관세", "전쟁", "연준", "파월", "엔비디아", "테슬라", "삼성전자",
    "AI", "버블", "채무보증", "반도체", "주식", "증시", "코스피", "나스닥", "인플레", "경기침체",
}
JUN_KNOWN_GUEST_HANDLES = re.compile(
    r"미국주식인사이더|터보832|drive\s*tech\s*odyssey|가을바람월드|세포언니|테미녀|모나드|"
    r"SOL.*ETF|solsol한\s*ETF|아이온큐|제네시스\s*박|강황맨|존청|Bob\s*O'?Donnell|한화에어로스페이스\s*창원",
    re.I,
)

# meta_guest 공동 출연 탐지 시 무시할 검증된 진행자(항상 무시) vs 순수 소속사/코너(인명 없을 때만 무시)
INTERVIEW_HOST_ONLY_RE = re.compile(
    r"진행|홍선애|권순우|최강천|단야쌤|^\s*주주\s*$|이슈임당|굿모닝임당|여의도\s*인사이트|심층인터뷰|"
    r"집중|오늘의\s*주식|클로징벨|인뎁스|촬영본|풀버전|풀영상|통합본|^\s*\d+\s*부\s*$|투자\s*특집|주식\s*특집|코인\s*특집",
    re.I,
)
INTERVIEW_PURE_ORG_RE = re.compile(
    r"^(?:iM증권|하이투자증권|대신증권|신영증권|LS증권|유안타증권|미래에셋|유니스토리|주머니투자자문|와이즈경제|"
    r"김선형의\s*E-클래스|E-클래스|'?김지훈의\s*훈훈한\s*주식'?|훈훈한\s*주식)$",
    re.I,
)
TOPIC_COMMA_GUARD_RE = re.compile(
    r"삼성전자|하이닉스|SK|반도체|조선|방산|전력|원전|로봇|바이오|엔터|알테오젠|LG|폭락장|급락장|"
    r"주가|금리|코스피|코스닥|나스닥|엔비디아|테슬라|비트코인|2차전지|투자\s*전략|검은금요일|소부장"
)

# 자막 오프닝(앞 2,200자) 결정론적 숨은 게스트 탐지 정규식 (일반 한국어 초대/소개 구문만 유지)
OPENING_HIDDEN_GUEST_RE = re.compile(
    r"(?:전문가\s*분|전문가님|전문가|이사님|매니저님|상무님|전무님|본부장님|부분양님|센터장님|소장님|사장님|팀장님|대표님|부장님|교수님|박사님|멘토|위원님|세무사님|변호사님|평가사님|딜러분|베테랑분|한\s*분을|(?<![0-9])두\s*분을|주실\s*분을)\s*(?:[을를]\s*)?(?:모시고|모셨|모시게|섭외|모셔왔)"
    r"|자기\s*소개\s*(?:간단하게\s*|한\s*번\s*)?부탁|소개\s*(?:간단하게\s*|한\s*번\s*)?부탁"
    r"|인사\s*(?:한\s*번\s*)?(?:같이\s*)?해\s*주시죠"
    r"|모시고서?\s*(?:한번\s*)?(?:얘기|이야기|인터뷰|말씀)"
    r"|오늘\s*(?:친구|지인)를?\s*데리고"
    r"|출연해\s*주셨을\s*때|직접\s*전화해서\s*여쭤"
    r"|주식주부\s*리나|리나님과\s*함께"
)

# 일반 초대 구문은 없으나 자막 육안 검수로 외부 게스트·대담이 확인된 개별 예외 목록 (투명하게 별도 관리)
MANUAL_AUDIT_EXCLUDE: dict[str, tuple[str, str]] = {
    "cUJZrJJJHNM": ("main_guest_other", "달팽이주식 무표기 박사님 인터뷰 (자막 검수 확인)"),
    "d8emo41vWdw": ("multi_panel", "이효석아카데미 투자 콘서트 2인 대담 (자막 검수 확인)"),
    "AMPtQAGBxe0": ("main_guest_other", "이효석아카데미 SK증권 '광 스승님' 동반 출연 (자막 검수 확인)"),
}

DUP_FULL_WINDOW_DAYS = 30
DUP_PART_CONTAIN_MIN = 0.75   # 짧은 영상 2-gram의 >=75%가 긴 영상에 포함되면 동일 세션 부분 영상으로 판정
DUP_FULL_COVERAGE_MIN = 0.80  # 짝지어진 짧은 영상 합집합이 긴 영상의 >=80%를 채우면 긴 영상 제외(미만이면 긴 영상 유지+짧은 영상 제외)


def canonicalize_guest(name: str) -> str:
    return KEEP25_ALIAS_MAP.get(name, name)


def is_valid_person_name(w: str, self_names: set[str]) -> bool:
    if not re.fullmatch(r"[가-힣]{2,4}", w):
        return False
    if w in NOT_NAMES or w in self_names:
        return False
    if w.endswith((
        "증권", "운용", "투자", "자산", "은행", "경제", "연구소", "금융", "그룹", "산업",
        "주식", "시장", "스쿨", "대학", "대학교", "연구원", "센터", "일보", "방송", "뉴스",
        "클럽", "채널", "파트너스", "캐피털", "벤처스", "컴퍼니", "자문", "특강", "강의",
    )):
        return False
    return True


def extract_clean_guests(text: str, self_names: set[str], *, strict_delim: bool = False, allow_reverse: bool = False) -> list[str]:
    found = []
    pat = STRICT_DELIM_GUEST_RE if strict_delim else GUEST_RE
    for m in pat.finditer(text):
        title_tok = m.group(2)
        tail = text[m.end():].lstrip()
        if title_tok in ("대표", "전문가", "의장", "이사", "위원", "프로", "기자") and BAD_TITLE_FOLLOW.match(tail):
            continue
        raw_match = m.group(0)
        head = raw_match[: raw_match.rfind(title_tok)]
        no_space = (len(head) > 0 and not head[-1].isspace())
        head = re.split(rf"[{BAR_CHARS}(\-–—]", head)[-1]
        tokens = [re.sub(r"[^가-힣]", "", tok) for tok in re.split(r"[\s()·&,/+]+", head) if tok]
        names = [w for w in tokens if is_valid_person_name(w, self_names)]
        if no_space:
            names = [w for w in names if len(w) in (2, 3) or w in KEEP25_ALIAS_MAP]
        if names:
            found.append(canonicalize_guest(names[-1]))
    if allow_reverse and not found:
        for m in REV_GUEST_RE.finditer(text):
            w = m.group(2)
            if is_valid_person_name(w, self_names):
                found.append(canonicalize_guest(w))
    return list(dict.fromkeys(found))


def find_tracked_direct(text: str, keep25: set[str], self_names: set[str]) -> list[str]:
    found = []
    for alias, canon in KEEP25_ALIAS_MAP.items():
        if canon in keep25 and re.search(rf"(?<![가-힣]){re.escape(alias)}(?![가-힣])", text):
            found.append(canon)
    for g in keep25:
        if re.search(rf"(?<![가-힣]){re.escape(g)}(?![가-힣])", text):
            found.append(g)
    for mname in OTHER_MAIN_SPEAKER_BY_NAME:
        if mname not in self_names and re.search(rf"(?<![가-힣]){re.escape(mname)}(?![가-힣])", text):
            found.append(mname)
    return list(dict.fromkeys(found))


def has_tail_person_x(tail: str, self_names: set[str]) -> bool:
    for m in TAIL_PERSON_X_RE.finditer(tail):
        a, b = m.group(1), m.group(2)
        if a in NOT_NAMES or b in NOT_NAMES:
            continue
        if (is_valid_person_name(a, set()) or a in self_names) and (is_valid_person_name(b, set()) or b in self_names):
            return True
    return False


def route_single_guest(g: str, title: str, keep25: set[str], reason_prefix: str) -> tuple[str, str, int, str]:
    g = canonicalize_guest(g)
    if g in keep25:
        forb = KEEP25_FORBIDDEN_ROLES.get(g, ())
        if any(w in title for w in forb):
            return g, "main_guest_other", 0, f"{reason_prefix}_homonym_excluded"
        return g, "main_guest_in25", 1, f"{reason_prefix}_in25"
    if g in OTHER_MAIN_SPEAKER_BY_NAME:
        return OTHER_MAIN_SPEAKER_BY_NAME[g], "main_guest_main14", 1, f"{reason_prefix}_main14"
    return g, "main_guest_other", 0, f"{reason_prefix}_other"


def detect_meta_guest_copanel(title: str, keep25: set[str]) -> list[str]:
    """meta_guest.tsv 제목의 괄호/바/f. 구간에서 진행자·소속사를 제외한 2인 이상 공동 출연 탐지."""
    segs = re.findall(r"\(([^)]+)\)", title)
    segs.extend(BAR_SPLIT_RE.split(title)[1:])
    m_f = re.search(r"(?:f\.|ft\.|feat\.)\s*(.+)$", title, re.I)
    if m_f:
        segs.append(m_f.group(1))

    for seg in segs:
        if "," not in seg:
            continue
        # 대괄호 태그('[클로징벨 라이브]', '[인뎁스 60]')와 슬래시 뒤 코너명('/ 투자 특집') 제거
        core = re.sub(r"\[[^\]]*\]", "", seg)
        core = core.split("/")[0].strip()
        if "," not in core or TOPIC_COMMA_GUARD_RE.search(core):
            continue
        raw_parts = [p.strip() for p in core.split(",") if p.strip()]
        # 검증된 진행자/순수 소속사/시리즈 토큰 제외 ('대신증권 이경민 부장'처럼 소속+인명이 함께 있으면 유지)
        person_parts = [
            p for p in raw_parts
            if not INTERVIEW_HOST_ONLY_RE.search(p)
            and not INTERVIEW_PURE_ORG_RE.fullmatch(p.strip())
            and re.search(r"[가-힣]{2,}", p)
        ]
        if len(person_parts) < 2:
            continue
        # 각 파트에서 인명(직함 동반 또는 keep25 또는 짧은 인명+별칭)이 2개 이상 확인되면 공동 출연
        names = []
        for p in person_parts:
            gs = extract_clean_guests(p, set())
            if gs:
                names.extend(gs)
                continue
            kd = find_tracked_direct(p, keep25, set())
            if kd:
                names.extend(kd)
                continue
            # 비표준 직함/별칭('만산월 법사', '존리대표', '강승구 부대표' 등) 보조 포착
            toks = [re.sub(r"[^가-힣]", "", x) for x in p.split()]
            toks = [x for x in toks if 2 <= len(x) <= 6 and x not in NOT_NAMES]
            if toks:
                names.append(toks[0])
        uniq = list(dict.fromkeys(names))
        if len(uniq) >= 2:
            return uniq
    return []


def classify_main_video(ch: str, title: str, keep25: set[str]) -> tuple[str, str, int, str]:
    """(speaker, kind, include_in_extract, reason) 반환."""
    t = unicodedata.normalize("NFC", title or "")
    host_sp = MAIN_CHANNEL_SPEAKER.get(ch, ch)
    self_names = CHANNEL_SELF_NAMES.get(ch, set())

    if COMPILATION_RE.search(t):
        return "", "compilation", 0, "compilation_title"

    # 1. 경제 읽어주는 남자(김광석TV)
    if ch == "경제 읽어주는 남자(김광석TV)":
        if EXPLICIT_MULTI_PANEL_RE.search(t):
            return "", "multi_panel", 0, "kks_explicit_multi_panel"
        parts = [p.strip() for p in BAR_SPLIT_RE.split(t)]
        tail = parts[-1] if len(parts) >= 2 else ""
        if tail and (
            has_tail_person_x(tail, self_names)
            or re.search(r"김광석\s*[-,]\s*[가-힣]{2,3}|[가-힣]{2,3}\s*,\s*[가-힣]{2,3}\s*,\s*김광석", tail)
        ):
            return "", "multi_panel", 0, "kks_tail_multi_panel"
        if re.search(r"고수열쩐", t):
            return "", "multi_panel", 0, "kks_gosuyeoljeon_panel"
        if re.search(r"연합뉴스TV\s*인터뷰|조세일보\s*인터뷰|책인싸\s*-\s*본인등판|칠판강의|경읽남\s*x\s*EBN", t, re.I):
            return host_sp, "solo", 1, "kks_self_interview_or_lecture"

        is_talk = bool(re.search(r"경읽남과\s*토론합시다|김광석의\s*콜라보|경제포차|특별대담|초대석|책인싸|취중전망|경제\s*한\s*접시", t))
        seg_text = " | ".join(parts[1:]) if len(parts) >= 2 else ""
        gs = extract_clean_guests(seg_text, self_names, allow_reverse=True) if seg_text else []
        if not gs and is_talk:
            gs = extract_clean_guests(t, self_names, allow_reverse=True)
        if not gs:
            for bm in re.finditer(r"\[([^\]]{3,40})\]", t):
                gs.extend(extract_clean_guests(bm.group(1), self_names, allow_reverse=True))
            gs = list(dict.fromkeys(gs))
        if not gs and seg_text:
            gs = find_tracked_direct(seg_text, keep25, self_names)

        if len(gs) >= 2:
            return ";".join(gs), "multi_panel", 0, "kks_multi_guests"
        if len(gs) == 1:
            return route_single_guest(gs[0], t, keep25, "kks_guest")
        if is_talk:
            return "", "main_guest_other", 0, "kks_talk_unspecified_guest"
        return host_sp, "solo", 1, "kks_solo"

    # 2. Jun's economy lab
    if ch == "Jun's economy lab":
        if EXPLICIT_MULTI_PANEL_RE.search(t):
            return "", "multi_panel", 0, "jun_multi_panel"
        if re.search(r"양양\s*스승님|24기\s*옥순|뉴욕상단\s*대표|한강\s*정모|\(SOL\s+[^)]*ETF\)", t, re.I):
            return "", "main_guest_other", 0, "jun_non_ft_guest"
        fts = [m.group(1).strip() for m in FT_PAREN_RE.finditer(t)]
        if fts:
            all_gs = []
            for inner in fts:
                all_gs.extend(extract_clean_guests(inner, self_names))
                all_gs.extend(find_tracked_direct(inner, keep25, self_names))
            all_gs = list(dict.fromkeys(all_gs))
            if len(all_gs) >= 2:
                return ";".join(all_gs), "multi_panel", 0, "jun_ft_multi_guests"
            if len(all_gs) == 1:
                return route_single_guest(all_gs[0], t, keep25, "jun_ft_guest")
            for inner in fts:
                if JUN_KNOWN_GUEST_HANDLES.search(inner):
                    return inner[:30], "main_guest_other", 0, "jun_ft_known_guest_or_promo"
                is_topic_joke = any(w in inner for w in FT_TOPIC_WORDS) and not ENG_PERSON_ROLE_RE.search(inner)
                if not is_topic_joke and (ENG_PERSON_ROLE_RE.search(inner) or PART_CUE_RE.search(inner)):
                    return inner[:30], "main_guest_other", 0, "jun_ft_foreign_or_part_guest"
            return host_sp, "solo", 1, "jun_solo_topic_ft"
        gs = extract_clean_guests(t, self_names, strict_delim=True)
        if len(gs) >= 2:
            return ";".join(gs), "multi_panel", 0, "jun_delim_multi_guests"
        if len(gs) == 1:
            return route_single_guest(gs[0], t, keep25, "jun_delim_guest")
        return host_sp, "solo", 1, "jun_solo"

    # 3. 이효석아카데미
    if ch == "이효석아카데미":
        if EXPLICIT_MULTI_PANEL_RE.search(t):
            return "", "multi_panel", 0, "lee_multi_panel"
        if re.search(r"월간\s*아신|IT의\s*신\s*이형수|이형수\s*대표", t):
            return "이형수", "main_guest_in25", 1, "lee_fixed_guest_leehyungsoo"
        if re.search(r"Z1\s*(?:뉴스|NEWS)", t, re.I):
            return host_sp, "solo", 1, "lee_z1_news_self"
        if re.search(
            r"주식주부\s*리나|한나\s*ETF|#한나|쇼미더\s*연수르|연수르|먼슬리\s*구루|\[구루\s*\d+월|스파클링\s*투자클럽|\[모터뷰\]|디파이\s*농부\s*조선생",
            t,
            re.I,
        ):
            return "", "other_host", 0, "lee_other_host_or_cohost_series"
        parts = [p.strip() for p in BAR_SPLIT_RE.split(t)]
        if len(parts) >= 2:
            tail = parts[-1]
            if re.search(r"모라구효|주말브리핑|속보효|그냥효|안단효|리뷰효|주간뉴스|FOMC|왕초보\s*탈출|지수투자\s*총정리", tail, re.I):
                return host_sp, "solo", 1, "lee_solo_series_tail"
            if has_tail_person_x(tail, self_names) or re.search(r"[가-힣]{2,3}\s*·\s*[가-힣]{2,3}", tail):
                return "", "multi_panel", 0, "lee_tail_multi_panel"
            tail_spaced = re.sub(r"([가-힣]{2,3})([A-Za-z])", r"\1 \2", tail)
            gs = extract_clean_guests(tail_spaced, self_names, allow_reverse=True)
            if not gs:
                gs = find_tracked_direct(tail_spaced, keep25, self_names)
            if len(gs) >= 2:
                return ";".join(gs), "multi_panel", 0, "lee_bar_multi_guests"
            if len(gs) == 1:
                return route_single_guest(gs[0], t, keep25, "lee_bar_guest")
            if re.search(
                r"VC|CIO|CEO|PM|파트너|대표|교수|박사|소장|상무|전무|이사|부장|부서장|팀장|파트장|본부장|위원|애널리스트|작가|평론가|의원|변호사|엔지니어|매니저|오리지날|선생|"
                r"박곰희|빅데이터닥터|설명왕\s*테이버|범송공자|강황맨|가을바람|에릭",
                tail,
                re.I,
            ):
                return tail[:30], "main_guest_other", 0, "lee_bar_foreign_or_title_guest"
        for bm in re.finditer(r"\[([^\]]{3,35})\]", t):
            gs = extract_clean_guests(bm.group(1), self_names, allow_reverse=True)
            if len(gs) >= 2:
                return ";".join(gs), "multi_panel", 0, "lee_bracket_multi_guests"
            if len(gs) == 1:
                return route_single_guest(gs[0], t, keep25, "lee_bracket_guest")
        return host_sp, "solo", 1, "lee_solo"

    # 4. 나머지 11개 단독 채널
    if EXPLICIT_MULTI_PANEL_RE.search(t):
        return "", "multi_panel", 0, "other11_multi_panel"
    gs = extract_clean_guests(t, self_names, strict_delim=True)
    if len(gs) >= 2:
        return ";".join(gs), "multi_panel", 0, "other11_multi_guests"
    if len(gs) == 1:
        return route_single_guest(gs[0], t, keep25, "other11_guest")
    if ch == "소수몽키" and re.search(r"\([1-5]부\)\s*$", t):
        return "", "main_guest_other", 0, "other11_sosu_unnamed_guest_part"
    if ch == "내일은 투자왕 - 김단테" and re.search(r"인터뷰\s*\([^)]+\)|with\s+@|with\s+터보|브이로그|솔로지옥|소개팅", t, re.I):
        return "", "main_guest_other", 0, "other11_dante_collab_or_vlog"
    if ch == "월텍남 - 월스트리트 테크남" and re.search(r"\[(?:술|밥)\s*친구\s*영상\]", t):
        return "", "multi_panel", 0, "other11_woltek_talk"
    return host_sp, "solo", 1, "other11_solo"


def read_sub_text(sub_path: Path) -> str:
    d = json.loads(sub_path.read_text(encoding="utf-8"))
    return " ".join(
        s.get("utf8", "").strip()
        for ev in d.get("events", [])
        for s in ev.get("segs", [])
        if s.get("utf8", "").strip()
    )


def word_bigrams(text: str) -> set[tuple[str, str]]:
    ws = re.findall(r"[가-힣A-Za-z0-9]{2,}", text)
    return set(zip(ws, ws[1:])) if len(ws) >= 2 else set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="검수 요약 상세 출력")
    args = ap.parse_args()

    sub_map = {p.name.split(".")[0]: p for p in (FULL / "subs").glob("*.json3")}
    keep25 = {
        r["guest"]
        for r in csv.DictReader(open(CH_DIR / "guest_counts.csv", encoding="utf-8-sig"))
        if int(r["solo_sessions"]) >= 20
    }
    gbv = {
        r["video_id"]: r
        for r in csv.DictReader(open(FULL / "guests_by_video.csv", encoding="utf-8-sig"))
    }

    rows = []
    audit_log = []
    seen = set()

    # 1) meta_main.tsv (제목 규칙 1차 분류)
    for line in open(FULL / "meta_main.tsv", encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 7:
            continue
        vid, _, ch, dt, dur_s, _, title = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
        if vid in seen or vid not in sub_map:
            continue
        try:
            dur = int(float(dur_s))
        except ValueError:
            continue
        if dur < 60:
            continue
        seen.add(vid)
        t_norm = unicodedata.normalize("NFC", title or "")
        sp, kind, inc, reason = classify_main_video(ch, title, keep25)
        if "homonym_excluded" in reason:
            audit_log.append({
                "category": "homonym", "video_id": vid, "channel": ch,
                "upload_date": dt, "prev_speaker": sp, "detail": reason, "title": title,
            })
        rows.append({
            "video_id": vid, "source": "main", "channel": ch, "upload_date": dt,
            "duration_sec": dur, "speaker": sp, "kind": kind,
            "include_in_extract": inc,
            "is_full_version": int(bool(FULL_VERSION_RE.search(t_norm))),
            "reason": reason, "title": title,
        })

    # 2) meta_guest.tsv (동명이인 + 괄호/바/f. 공동출연 전수 차단)
    for line in open(FULL / "meta_guest.tsv", encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 7:
            continue
        vid, _, ch, dt, dur_s, _, title = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
        if vid in seen or vid not in sub_map:
            continue
        try:
            dur = int(float(dur_s))
        except ValueError:
            continue
        if dur < 60:
            continue
        seen.add(vid)
        g = gbv.get(vid)
        t_norm = unicodedata.normalize("NFC", title or "")
        if COMPILATION_RE.search(t_norm):
            sp, kind, inc, reason = "", "compilation", 0, "guest_compilation"
        elif g and g.get("n_guests") == "1" and g.get("guests") in keep25:
            cand_sp = g["guests"]
            forb = KEEP25_FORBIDDEN_ROLES.get(cand_sp, ())
            co_guests = detect_meta_guest_copanel(t_norm, keep25)
            if any(w in t_norm for w in forb):
                sp, kind, inc, reason = cand_sp, "main_guest_other", 0, "meta_guest_homonym_excluded"
                audit_log.append({
                    "category": "homonym", "video_id": vid, "channel": ch,
                    "upload_date": dt, "prev_speaker": cand_sp, "detail": reason, "title": title,
                })
            elif len(co_guests) >= 2:
                sp, kind, inc, reason = ";".join(co_guests), "multi_panel", 0, "meta_guest_co_panel"
                audit_log.append({
                    "category": "co_panel", "video_id": vid, "channel": ch,
                    "upload_date": dt, "prev_speaker": cand_sp, "detail": f"co={';'.join(co_guests)}", "title": title,
                })
            else:
                sp, kind, inc, reason = cand_sp, "interview_guest_in25", 1, "meta_guest_in25"
        else:
            sp, kind, inc, reason = "", "multi_panel", 0, "meta_guest_non_solo"
        rows.append({
            "video_id": vid, "source": "guest", "channel": ch, "upload_date": dt,
            "duration_sec": dur, "speaker": sp, "kind": kind,
            "include_in_extract": inc,
            "is_full_version": int(bool(FULL_VERSION_RE.search(t_norm))),
            "reason": reason, "title": title,
        })

    # 3) 자막 오프닝(2,200자) 기반 숨은 게스트 차단 + 개별 육안검수 예외 반영
    n_hidden = 0
    n_manual = 0
    for r in rows:
        if r["kind"] != "solo":
            continue
        vid = r["video_id"]
        if vid in MANUAL_AUDIT_EXCLUDE:
            new_kind, note = MANUAL_AUDIT_EXCLUDE[vid]
            prev_sp = r["speaker"]
            r["speaker"] = ""
            r["kind"] = new_kind
            r["include_in_extract"] = 0
            r["reason"] = "manual_audit_exclude"
            n_manual += 1
            audit_log.append({
                "category": "manual_audit", "video_id": vid, "channel": r["channel"],
                "upload_date": r["upload_date"], "prev_speaker": prev_sp,
                "detail": note, "title": r["title"],
            })
            continue
        t_norm = unicodedata.normalize("NFC", r["title"])
        if r["reason"] in ("kks_self_interview_or_lecture", "lee_z1_news_self") or "주간뉴스" in t_norm:
            continue
        txt = read_sub_text(sub_map[vid])
        head = txt[:2200]
        m = OPENING_HIDDEN_GUEST_RE.search(head)
        if m:
            cue = m.group(0)
            if r["channel"] == "이효석아카데미" and "모라구효" in t_norm and "인사" in cue:
                continue
            prev_sp = r["speaker"]
            r["speaker"] = ""
            r["kind"] = "other_host" if ("리나" in cue and r["channel"] == "이효석아카데미") else "main_guest_other"
            r["include_in_extract"] = 0
            r["reason"] = "transcript_opening_guest"
            n_hidden += 1
            snip = head[max(0, m.start() - 25): m.end() + 55].replace("\n", " ")
            audit_log.append({
                "category": "hidden_guest", "video_id": vid, "channel": r["channel"],
                "upload_date": r["upload_date"], "prev_speaker": prev_sp,
                "detail": f"cue={cue} | {snip}", "title": r["title"],
            })

    # 4) 같은 (speaker, channel)의 ±30일 내 일반화 중복 제거 (제목 풀버전 표기 무관):
    #    - 긴 영상부터 순서대로 묶음 후보로 보고, ±30일 내 더 짧은 포함 영상 중 2-gram >=75%가 포함되는 짝들을 수집
    #    - 짝지어진 짧은 영상 합집합이 긴 영상의 >=80%를 채우면 -> 긴 영상 제외, 짧은 영상 유지 (더 이른 업로드일 보존)
    #    - 80% 미만만 채우면(일부 편이 수집 누락된 경우 등) -> 긴 영상 유지, 포함된 짧은 영상 제외 (고유 분량 손실 방지)
    inc_by_sc = defaultdict(list)
    for r in rows:
        if r["include_in_extract"] == 1:
            inc_by_sc[(r["speaker"], r["channel"])].append(r)

    bg_cache: dict[str, set[tuple[str, str]]] = {}

    def get_bg(vid: str) -> set[tuple[str, str]]:
        if vid not in bg_cache:
            bg_cache[vid] = word_bigrams(read_sub_text(sub_map[vid]))
        return bg_cache[vid]

    def parse_dt(s: str) -> datetime:
        return datetime.strptime(s, "%Y%m%d")

    n_dup_fv = 0
    n_dup_part = 0
    absorbed: dict[str, list[dict]] = defaultdict(list)  # 남긴 긴 영상 ID -> 흡수된 짧은 영상 행
    for r in rows:
        r["absorbed_clips"] = ""
        r["absorbed_into"] = ""
    for (_, _), group in inc_by_sc.items():
        if len(group) < 2:
            continue
        # 긴 영상(2-gram 수 -> 길이 -> 업로드일 내림차순)부터 묶음 후보로 검사해 동일 길이 재업로드 시 더 이른 원본 보존
        ordered = sorted(
            group,
            key=lambda r: (len(get_bg(r["video_id"])), r["duration_sec"], r["upload_date"], r["video_id"]),
            reverse=True,
        )
        dts = {r["video_id"]: parse_dt(r["upload_date"]) for r in ordered}

        for idx, r in enumerate(ordered):
            if r["include_in_extract"] != 1:
                continue
            bg0 = get_bg(r["video_id"])
            if not bg0:
                continue
            d0 = dts[r["video_id"]]
            matched_parts: list[tuple[dict, set[tuple[str, str]], float]] = []
            for c in ordered[idx + 1:]:
                if c["include_in_extract"] != 1:
                    continue
                if abs((d0 - dts[c["video_id"]]).days) > DUP_FULL_WINDOW_DAYS:
                    continue
                bgc = get_bg(c["video_id"])
                if not bgc:
                    continue
                ov = bg0 & bgc
                part_in_long = len(ov) / len(bgc)
                if part_in_long >= DUP_PART_CONTAIN_MIN:
                    matched_parts.append((c, ov, part_in_long))
            if not matched_parts:
                continue
            covered = set().union(*(ov_set for _, ov_set, _ in matched_parts))
            long_cov = len(covered) / len(bg0)
            part_ids = ",".join(c["video_id"] for c, _, _ in matched_parts)

            if long_cov >= DUP_FULL_COVERAGE_MIN:
                prev_sp = r["speaker"]
                r["kind"] = "duplicate_full_version"
                r["include_in_extract"] = 0
                r["reason"] = f"dup_full_ver_cov{long_cov:.2f}"
                n_dup_fv += 1
                audit_log.append({
                    "category": "dup_full_version", "video_id": r["video_id"], "channel": r["channel"],
                    "upload_date": r["upload_date"], "prev_speaker": prev_sp,
                    "detail": f"fv={r['is_full_version']} long_cov={long_cov:.2f} n_parts={len(matched_parts)} parts={part_ids}",
                    "title": r["title"],
                })
            else:
                # 긴 영상이 고유 분량(>20%)을 갖고 있으므로 긴 영상을 유지하고 포함된 짧은 영상만 제외
                for c, _, pin in matched_parts:
                    if c["include_in_extract"] == 1:
                        prev_sp = c["speaker"]
                        c["kind"] = "duplicate_part_of_fv"
                        c["include_in_extract"] = 0
                        c["reason"] = f"dup_part_of_fv_cov{long_cov:.2f}"
                        c["absorbed_into"] = r["video_id"]
                        absorbed[r["video_id"]].append(c)
                        n_dup_part += 1
                        audit_log.append({
                            "category": "dup_part_of_fv", "video_id": c["video_id"], "channel": c["channel"],
                            "upload_date": c["upload_date"], "prev_speaker": prev_sp,
                            "detail": f"fv={r['is_full_version']} long_cov={long_cov:.2f} part_in_long={pin:.2f} kept_long={r['video_id']}",
                            "title": c["title"],
                        })

    # 5) 첫 공개일: 남긴 긴 영상이 흡수한 짧은 영상 중 더 이른 업로드일이 있으면 그날로
    for r in rows:
        clips = sorted(absorbed.get(r["video_id"], []), key=lambda c: (c["upload_date"], c["video_id"]))
        r["absorbed_clips"] = ";".join(c["video_id"] for c in clips)
        r["first_seen_date"] = min([r["upload_date"]] + [c["upload_date"] for c in clips])
    n_redated = sum(r["first_seen_date"] < r["upload_date"] for r in rows if r["include_in_extract"] == 1)

    out_path = FULL / "video_speakers.csv"
    cols = [
        "video_id", "source", "channel", "upload_date", "first_seen_date", "duration_sec",
        "speaker", "kind", "include_in_extract", "is_full_version", "reason",
        "absorbed_clips", "absorbed_into", "title",
    ]
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    audit_path = FULL / "speaker_audit_log.csv"
    with open(audit_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "channel", "upload_date", "prev_speaker", "detail", "title"])
        w.writeheader()
        w.writerows(audit_log)

    tot = len(rows)
    inc_rows = [r for r in rows if r["include_in_extract"] == 1]
    inc_hrs = sum(r["duration_sec"] for r in inc_rows) / 3600
    fv_inc = [r for r in inc_rows if r["is_full_version"] == 1]
    fv_hrs = sum(r["duration_sec"] for r in fv_inc) / 3600
    dup_hrs = sum(r["duration_sec"] for r in rows if r["kind"] in ("duplicate_full_version", "duplicate_part_of_fv")) / 3600

    print(f"=== 화자 분류 완료 (v3.2) -> {out_path} ===")
    print(f"  검수 기록 -> {audit_path} ({dict(Counter(a['category'] for a in audit_log))})")
    print(
        f"  전체 자막 영상(>=60s): {tot:,d}편 | "
        f"추출 포함: {len(inc_rows):,d}편 ({len(inc_rows)/tot:.1%}, {inc_hrs:.0f}시간) | "
        f"제외: {tot-len(inc_rows):,d}편 ({(tot-len(inc_rows))/tot:.1%})"
    )
    print("  유형(kind) 전체 분포:", dict(Counter(r["kind"] for r in rows)))
    print(
        f"  중복 제거: 묶음/긴영상 제외(커버>=80%) {n_dup_fv}편 + 부분/짧은영상 제외(긴영상 유지, 커버<80%) {n_dup_part}편 "
        f"(총 {dup_hrs:.0f}시간 절감) | 잔여 포함 풀버전표기: {len(fv_inc)}편 ({fv_hrs:.0f}시간, 포함 분량의 {fv_hrs/inc_hrs:.1%})"
    )
    print(f"  자막 오프닝 숨은 게스트 차단: {n_hidden}편 | 개별 육안검수 예외: {n_manual}편")
    print(f"  첫 공개일이 업로드일보다 이른 포함 영상(흡수한 짧은 영상이 먼저 올라옴): {n_redated}편")

    print("\n=== 메인 14개 채널별 분류 ===")
    by_ch = defaultdict(list)
    for r in rows:
        if r["source"] == "main":
            by_ch[r["channel"]].append(r)
    print(
        f"  {'채널':28s} {'전체':>5s} {'단독':>5s} {'게25':>4s} {'타14':>4s} "
        f"{'외부게':>5s} {'타진행':>5s} {'다자':>4s} {'합본':>4s} {'중복제거':>6s} | {'포함율':>6s}"
    )
    for ch, rs in sorted(by_ch.items(), key=lambda x: -len(x[1])):
        c = Counter(r["kind"] for r in rs)
        inc_n = sum(r["include_in_extract"] for r in rs)
        dup_n = c["duplicate_full_version"] + c["duplicate_part_of_fv"]
        print(
            f"  {ch[:28]:28s} {len(rs):5d} {c['solo']:5d} {c['main_guest_in25']:4d} {c['main_guest_main14']:4d} "
            f"{c['main_guest_other']:5d} {c['other_host']:5d} {c['multi_panel']:4d} {c['compilation']:4d} "
            f"{dup_n:6d} | {inc_n/len(rs):6.1%}"
        )

    sp_cnt = Counter(r["speaker"] for r in inc_rows)
    print(f"\n=== 추출 포함 개인 화자 수: {len(sp_cnt)}명 (메인 14 + 추적 게스트 25) ===")
    for sp, cnt in sp_cnt.most_common():
        print(f"  {sp:26s}: {cnt:4d}편")

    # 60영상 정답표 정합성 체크
    by_vid = {r["video_id"]: r for r in rows}
    v60 = list(csv.DictReader(open(GOLD / "videos_60.csv", encoding="utf-8-sig")))
    excluded_g60 = []
    g60_inc_by_split = Counter()
    for v in v60:
        r = by_vid.get(v["video_id"])
        k = r["kind"] if r else "missing"
        if r and r["include_in_extract"] == 1:
            g60_inc_by_split[v["split"]] += 1
        else:
            excluded_g60.append((v["split"], v["video_id"], v["channel"], k, r["reason"] if r else "", v["title"][:50]))
    print(f"\n=== 정답지 60영상 정합성 체크 ===")
    print(f"  포함: {60 - len(excluded_g60)}/60편 (dev {g60_inc_by_split['dev']}/30, test {g60_inc_by_split['test']}/30) | 제외: {len(excluded_g60)}/60편")
    for x in excluded_g60:
        print("   제외:", x)

    if args.audit:
        for cat in ("homonym", "co_panel", "hidden_guest"):
            items = [a for a in audit_log if a["category"] == cat]
            print(f"\n--- [검수 로그: {cat} ({len(items)}편)] ---")
            for a in items:
                print(f"  [{a['channel'][:12]:12s}] {a['video_id']} ({a['prev_speaker'][:10]:10s}) | {a['title'][:46]} || {a['detail'][:55]}")


if __name__ == "__main__":
    main()
