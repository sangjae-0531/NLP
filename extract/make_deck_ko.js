// 최종 발표 덱 (한국어, 상세판) — 팀 제안서 양식(흰 바탕·검정·유튜브 빨강·파랑)을 따른다
// 실행: npm install pptxgenjs 후 node extract/make_deck_ko.js
// 그림: results/presentation/figures/ (plot_quantiles.py, make_presentation.py, simulate_inverse.py, plot_deck_extra.py)
const pptxgen = require("pptxgenjs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "results/presentation/figures");
const AS = path.join(ROOT, "results/presentation/assets"); // 팀 제안서 pptx에서 가져온 아이콘·수식 이미지
const OUT = path.join(ROOT, "results/presentation/final_deck_ko.pptx");

const F = "Pretendard";
const K = { ink: "111111", body: "333333", sub: "555555", mute: "777777", card: "F5F5F5",
  red: "DC2626", blue: "1D4ED8", white: "FFFFFF", dark2: "1C1C1C", soft: "BBBBBB" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "Team 5";
pres.title = "인간지표 팩터 — 최종 발표";
pres.theme = { headFontFace: F, bodyFontFace: F };

const W = 13.333, M = 0.6, CW = W - 2 * M;
let num = 0;

// ───────── 도우미 ─────────
function txt(s, text, o) {
  s.addText(text, Object.assign({ fontFace: F, fontSize: 14, color: K.body, margin: 0, isTextBox: true, valign: "top" }, o));
}
function pageNo(s, dark) {
  num++;
  txt(s, String(num), { x: W - 1.1, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: dark ? K.mute : K.mute, align: "right" });
}
function header(s, kicker, title) {
  s.background = { color: K.white };
  s.addImage({ path: path.join(AS, "kicker_icon.png"), x: M, y: 0.42, w: 0.17, h: 0.15 });
  txt(s, kicker, { x: M + 0.24, y: 0.36, w: 9, h: 0.27, fontSize: 11, bold: true, color: K.red });
  txt(s, title, { x: M, y: 0.68, w: CW, h: 0.6, fontSize: 28, bold: true, color: K.ink });
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.36, w: 0.55, h: 0.05, fill: { color: K.red }, line: { color: K.red, width: 0 } });
  pageNo(s);
}
function card(s, x, y, w, h, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || K.card }, line: { color: fill || K.card, width: 0 } });
}
function fig(s, file, x, y, maxW, maxH, pw, ph, dir) {
  const r = Math.min(maxW / pw, maxH / ph), w = pw * r, h = ph * r;
  s.addImage({ path: path.join(dir || FIG, file), x: x + (maxW - w) / 2, y: y + (maxH - h) / 2, w, h });
}
function takeaway(s, text, y) {
  card(s, M, y, CW, 0.62, K.ink);
  txt(s, text, { x: M + 0.3, y, w: CW - 0.6, h: 0.62, fontSize: 15, bold: true, color: K.white, valign: "middle" });
}
function statRow(s, items, y, size) {
  const cw = CW / items.length;
  items.forEach(([b, d, c], i) => {
    txt(s, b, { x: M + i * cw, y, w: cw, h: 0.6, fontSize: size || 28, bold: true, color: c || K.ink, align: "center", valign: "middle" });
    txt(s, d, { x: M + i * cw + 0.1, y: y + 0.63, w: cw - 0.2, h: 0.65, fontSize: 11, color: K.sub, align: "center" });
  });
}
function sideCards(s, x, y0, items, h, gap) {
  const cw = W - M - x;
  items.forEach(([b, d, c], i) => {
    const y = y0 + i * (h + (gap || 0.17));
    card(s, x, y, cw, h);
    txt(s, b, { x: x + 0.3, y: y + 0.18, w: cw - 0.6, h: 0.55, fontSize: 24, bold: true, color: c || K.ink });
    txt(s, d, { x: x + 0.3, y: y + 0.75, w: cw - 0.6, h: h - 0.85, fontSize: 12, color: K.sub });
  });
}
function bullets(s, arr, o) {
  const runs = arr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < arr.length - 1 } }));
  txt(s, runs, Object.assign({ fontSize: 14, paraSpaceAfter: 8 }, o));
}
const H = (t) => ({ text: t, options: { bold: true, color: K.white, fill: { color: K.ink } } });
const B = (t, c) => ({ text: t, options: { bold: true, color: c || K.ink } });
function table(s, rows, o) {
  s.addTable(rows, Object.assign({ fontFace: F, fontSize: 12, color: K.body, border: { type: "solid", pt: 0.75, color: "E5E5E5" },
    rowH: 0.4, valign: "middle", margin: [0.03, 0.08, 0.03, 0.08] }, o));
}
function divider(no, title, sub) {
  const s = pres.addSlide();
  s.background = { color: K.ink };
  txt(s, no, { x: M, y: 2.5, w: 3, h: 1.0, fontSize: 60, bold: true, color: K.red });
  txt(s, title, { x: M, y: 3.55, w: CW, h: 0.8, fontSize: 36, bold: true, color: K.white });
  txt(s, sub, { x: M, y: 4.4, w: CW, h: 0.5, fontSize: 16, color: K.soft });
  pageNo(s, true);
  return s;
}

// ═════════ 1. 표지 ═════════
{
  const s = pres.addSlide();
  s.background = { color: K.ink };
  s.addImage({ path: path.join(AS, "kicker_icon.png"), x: M, y: 2.0, w: 0.17, h: 0.15 });
  txt(s, "NLP FINAL PROJECT · 최종 발표", { x: M + 0.24, y: 1.94, w: 6, h: 0.27, fontSize: 11, bold: true, color: K.red });
  txt(s, "인간지표 팩터", { x: M, y: 2.35, w: 6.6, h: 0.9, fontSize: 44, bold: true, color: K.white });
  txt(s, "경제 유튜버의 투자 콜을 LLM으로 뽑아\n‘실력’과 ‘역지표’가 정말 있는지 검증하다", { x: M, y: 3.35, w: 6.6, h: 0.9, fontSize: 16, color: K.soft, lineSpacingMultiple: 1.2 });
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 4.45, w: 0.55, h: 0.05, fill: { color: K.red }, line: { color: K.red, width: 0 } });
  txt(s, "2026년 12월 · Team 5 · 이상재, 정선호", { x: M, y: 4.7, w: 6.6, h: 0.35, fontSize: 13, color: K.soft });
  card(s, 7.55, 1.45, 5.2, 4.6, K.dark2);
  [["13,645", "수집 영상"], ["28,619", "추출된 방향 콜"], ["39", "화자"], ["27개월", "2024-07 ~ 2026-10"]].forEach(([b, l], i) => {
    const cx = 7.85 + (i % 2) * 2.4, cy = 1.85 + Math.floor(i / 2) * 1.95;
    txt(s, b, { x: cx, y: cy, w: 2.2, h: 0.85, fontSize: 36, bold: true, color: i === 1 ? K.red : K.white, align: "center", valign: "middle" });
    txt(s, l, { x: cx, y: cy + 0.9, w: 2.2, h: 0.4, fontSize: 12, color: "999999", align: "center" });
  });
  num++;
  s.addNotes("인간지표 팩터 최종 발표. 경제 유튜버 영상 1만 3천여 편에서 LLM으로 투자 콜을 뽑고, 화자별 실력이 있는지, 따라 하거나 반대로 하면 돈이 되는지 검증했다.");
}

// ═════════ 2. 목차 ═════════
{
  const s = pres.addSlide();
  header(s, "AGENDA", "발표 순서");
  const parts = [["01", "배경과 연구 질문", "전반꿀·인버스 크레이머, 선행 연구, 세 질문"],
    ["02", "데이터와 발언 추출 (RQ1)", "13,645편 수집, LLM 게이트, dev → test 평가"],
    ["03", "인간지표 점수 (RQ2)", "초과 적중, 화자별 실력, 지속성"],
    ["04", "롱숏 포트폴리오 (RQ3)", "분위 α, 역인과, 강건성 14개 설정"],
    ["05", "해석과 결론", "‘반대로 하면 꿀’ 시뮬레이션, 한계"]];
  parts.forEach(([n, t, d], i) => {
    const y = 1.85 + i * 0.98;
    card(s, M, y, CW, 0.82);
    txt(s, n, { x: M + 0.35, y, w: 0.9, h: 0.82, fontSize: 26, bold: true, color: K.red, valign: "middle" });
    txt(s, t, { x: M + 1.35, y, w: 4.6, h: 0.82, fontSize: 19, bold: true, color: K.ink, valign: "middle" });
    txt(s, d, { x: M + 6.1, y, w: CW - 6.4, h: 0.82, fontSize: 14, color: K.sub, valign: "middle" });
  });
  s.addNotes("다섯 파트로 진행한다. 앞 절반은 NLP로 콜을 뽑는 부분, 뒤 절반은 그 콜로 실력과 알파를 검정하는 부분이다.");
}

// ═════════ PART 01 ═════════
divider("01", "배경과 연구 질문", "왜 유튜버의 ‘실력’을 재야 하나");

{ // 동기
  const s = pres.addSlide();
  header(s, "01 · 동기", "‘전반꿀’에서 ‘인버스 크레이머’까지");
  const cw = (CW - 0.6) / 3;
  const cs = [["한국 개인투자자 밈", "“전반꿀”", "‘특정 유튜버를 반대로 하면 꿀’ — 경제 유튜버를 역지표로 삼는 문화. 커뮤니티에서 반복해서 회자되지만 체계적으로 검증된 적은 없다.", K.card, K.ink],
    ["미국 방송 밈 · ETF", "“Inverse Cramer” (SJIM)", "CNBC Mad Money 짐 크레이머의 콜을 반대로 하는 ETF가 실제로 상장(2023)됐다가 청산(2024). Engelberg et al. (2012)는 그의 콜 뒤 단기 반전을 보고.", K.card, K.ink],
    ["핵심 질문", "실력인가, 소음인가?", "과거 성과로 유튜버를 줄 세워 상위는 따르고 하위는 반대로 하는 롱숏 팩터가 시장 노출을 통제한 뒤에도 알파를 내는가?", K.ink, K.white]];
  cs.forEach(([k, t, d, bg, fg], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 1.95, cw, 4.2, bg);
    txt(s, k, { x: x + 0.3, y: 2.25, w: cw - 0.6, h: 0.3, fontSize: 11, bold: true, color: K.red });
    txt(s, t, { x: x + 0.3, y: 2.65, w: cw - 0.6, h: 0.9, fontSize: 19, bold: true, color: fg });
    txt(s, d, { x: x + 0.3, y: 3.65, w: cw - 0.6, h: 2.3, fontSize: 14, color: fg === K.white ? K.soft : K.body, lineSpacingMultiple: 1.15 });
  });
  s.addNotes("'전반꿀'이라는 말처럼, 특정 유튜버를 반대로 하면 돈을 번다는 믿음이 있다. 미국에는 아예 짐 크레이머 반대 ETF가 나왔다가 1년 만에 청산됐다. 이 프로젝트는 그 믿음을 데이터로 검증한다. 발표에서 특정 유튜버의 실명 성과는 다루지 않는다.");
}

{ // 선행 연구 1
  const s = pres.addSlide();
  header(s, "01 · 선행 연구 (1) 핀플루언서의 실력", "핀플루언서는 대체로 실력이 없거나 ‘역실력’이다");
  const cw = (CW - 0.6) / 3;
  const ps = [["AFA / AEA WORKING PAPER", "Kakhbod et al. (2024)", ["StockTwits 핀플루언서 29,000+명", "56%가 역실력: 월 −2.3% α (연 −27%)", "개인 투자자는 오히려 더 못하는 쪽을 따른다", "역실력자를 반대로 하면 OOS 월 +1.2%"]],
    ["FINANCE RESEARCH LETTERS", "Kirschbaum et al. (2026)", ["인스타그램 핀플루언서 44명, 추천 1,056건 (DACH)", "30일 CAR +1.21% (t=3.33)", "그러나 캘린더 타임에서는 사라짐", "3년 누적 −12.66% (p=0.001)"]],
    ["MANAGEMENT SCIENCE", "Engelberg et al. (2012)", ["짐 크레이머 Mad Money 콜", "소형주 다음 날 +3% 급등 (관심 충격)", "15~30일 안에 완전히 되돌림", "메커니즘: 일시적 개인 수급 불균형"]]];
  ps.forEach(([k, t, b], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 1.9, cw, 3.9);
    txt(s, k, { x: x + 0.3, y: 2.15, w: cw - 0.6, h: 0.3, fontSize: 10, bold: true, color: i === 2 ? K.ink : (i === 0 ? K.red : K.blue) });
    txt(s, t, { x: x + 0.3, y: 2.5, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true, color: K.ink });
    bullets(s, b, { x: x + 0.3, y: 3.1, w: cw - 0.6, h: 2.6, fontSize: 13, paraSpaceAfter: 6 });
  });
  takeaway(s, "차이점: 텍스트 게시물이 아닌 한국어 영상 자막, 국내 시장·해외 자산 모두, 콜 추출 자체를 NLP로 검증", 6.15);
  s.addNotes("선행 연구는 핀플루언서가 실력이 없거나 오히려 반대라는 쪽. 특히 Kakhbod는 역실력자를 반대로 하면 알파가 난다고 보고했다. 우리는 이것이 한국 경제 유튜브에서도 재현되는지 본다. 차이는 데이터가 말(자막)이라는 것, 그래서 콜 추출 자체가 NLP 문제라는 것.");
}

{ // 선행 연구 2
  const s = pres.addSlide();
  header(s, "01 · 선행 연구 (2) 금융 텍스트 마이닝", "텍스트에서 투자 신호를 뽑는 고전 연구");
  const rows = [[H("연구"), H("자료와 방법"), H("핵심 결과"), H("이 프로젝트와의 관계")],
    [B("Antweiler & Frank (2004, JF)"), "Yahoo!·RagingBull 게시글 150만 건", "글의 양이 변동성을 예측, 수익률 효과는 작음", { text: "매체를 게시판에서 유튜브 음성 자막으로", options: { color: K.red, bold: true } }],
    [B("Tetlock (2007, JF)"), "WSJ ‘Abreast of the Market’ 칼럼", "비관론이 일시적 가격 압력, 이후 반전", { text: "하위 분위를 뒤집는 근거", options: { color: K.red, bold: true } }],
    [B("Chen, Hwang & Peng (2025, RFS)"), "애널리스트 보고서·Seeking Alpha 170만 건", "숏 레그 이상현상 종목 매수 추천의 55%가 ‘복권형’ 상승을 강조", { text: "개인 투기 심리와 프레이밍", options: { color: K.red, bold: true } }]];
  table(s, rows, { x: M, y: 1.95, w: CW, colW: [3.0, 3.2, 3.4, CW - 9.6], fontSize: 13, rowH: [0.5, 0.85, 0.85, 0.85] });
  bullets(s, ["기존 연구는 사전·감성 점수 중심 → 이 프로젝트는 LLM으로 (대상, 방향, 기간)을 구조화해 뽑는다",
    "추출 정확도를 사람 라벨로 따로 검증한 뒤(RQ1), 그 콜로 실력을 잰다(RQ2·3)"], { x: M, y: 5.35, w: CW, h: 1.3 });
  s.addNotes("텍스트로 수익률을 예측하는 고전 연구들. 대부분 감성 사전 점수였다. 우리는 LLM으로 누가, 무엇을, 어느 방향으로 말했는지 구조화하고, 그 추출이 맞는지부터 사람 라벨로 검증한다.");
}

{ // 질문과 답
  const s = pres.addSlide();
  header(s, "01 · 연구 질문과 답", "세 질문, 먼저 답부터");
  const rq = [["icon_rq1.png", "RQ1 · 발언 추출", "한국어 자동 자막에서 (대상, 방향, 기간) 콜을 자동으로 뽑을 수 있나?", "예", "처음 보는 영상에서 LLM F1 64.7%. 비-LLM 8종보다 +22~50%p (모두 p<0.02)", K.blue],
    ["icon_rq2.png", "RQ2 · 실력 vs 역실력", "유튜버의 방향 예측 실력이 있고, 다음 달에도 이어지나?", "아니오", "초과 적중 −0.7%p. 점수 순위가 다음 달로 이어지지 않음 (Spearman −0.04)", K.red],
    ["icon_rq3.png", "RQ3 · 롱숏 알파", "상위 분위는 따라 하고 하위 분위는 반대로 하면 알파가 나오나?", "아니오", "LS α −8.1%/년 (t=−0.92, 순열 p=0.31). 14개 설정 모두 0과 구분 안 됨", K.red]];
  const cw = (CW - 0.6) / 3;
  rq.forEach(([ic, t, q, a, d, c], i) => {
    const x = M + i * (cw + 0.3), y = 1.85;
    card(s, x, y, cw, 4.6);
    s.addImage({ path: path.join(AS, ic), x: x + 0.3, y: y + 0.3, w: 0.3, h: 0.3 });
    txt(s, t, { x: x + 0.3, y: y + 0.75, w: cw - 0.6, h: 0.35, fontSize: 16, bold: true, color: K.ink });
    txt(s, q, { x: x + 0.3, y: y + 1.2, w: cw - 0.6, h: 0.9, fontSize: 14, color: K.sub });
    txt(s, a, { x: x + 0.3, y: y + 2.2, w: cw - 0.6, h: 0.8, fontSize: 40, bold: true, color: c });
    txt(s, d, { x: x + 0.3, y: y + 3.15, w: cw - 0.6, h: 1.2, fontSize: 14, color: K.body });
  });
  s.addNotes("결론부터. NLP 쪽은 된다: LLM이 처음 보는 영상에서도 콜을 잘 뽑는다. 하지만 그렇게 뽑은 콜로 보면 유튜버의 실력은 확인되지 않고, 롱숏 팩터도 알파가 없다. 지속성이 없다는 것 자체가 '유튜버 실력은 재현되지 않는다'는 결과다.");
}

// ═════════ PART 02 ═════════
divider("02", "데이터와 발언 추출 (RQ1)", "자막에서 (대상, 방향, 기간) 콜을 얼마나 정확히 뽑을 수 있나");

{ // 데이터 수집
  const s = pres.addSlide();
  header(s, "02 · 데이터 수집", "27개월, 경제 유튜브 영상 1만 3천 편");
  statRow(s, [["27개월", "수집 기간 2024-07 ~ 2026-10", K.ink], ["13,645", "영상 (메인 10,581 · 게스트 3,064)", K.ink],
    ["39", "화자 (메인 채널 14 + 게스트 25)", K.red], ["70", "자산 그룹 (지수·섹터·종목·환율 등)", K.blue]], 1.7, 26);
  const cw = (CW - 0.6) / 3, y = 3.35;
  const cs = [["영상·메타데이터", ["yt-dlp: video_id, 채널, 제목, 업로드 날짜, 조회수", "메인 채널 영상 + 게스트가 다른 채널에 출연한 영상", "중복 풀버전·편집본·다인 패널 제외 → 10,853편"]],
    ["자막", ["유튜브 한국어 자동 자막 (ASR)", "숫자·종목명 오인식 등 노이즈 포함", "원자료 약 9GB, 라이브 방송 제외"]],
    ["화자와 가격", ["화자표(v3.1)로 영상마다 발언자 배정", "가격: 2023-06부터 일별 종가, 70개 그룹 티커", "해외 자산은 현지 통화 수익률"]]];
  cs.forEach(([t, b], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, y, cw, 3.2);
    txt(s, t, { x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: 0.4, fontSize: 17, bold: true, color: K.ink });
    bullets(s, b, { x: x + 0.3, y: y + 0.8, w: cw - 0.6, h: 2.3, fontSize: 13, paraSpaceAfter: 6 });
  });
  s.addNotes("2024년 7월부터 2026년 10월까지. 메인 채널 14곳의 진행자와, 여러 채널에 자주 나오는 게스트 25명을 화자로 삼았다. 같은 사람이 다른 채널에 나온 영상도 모았다. 자막은 유튜브 자동 자막이라 숫자나 종목명이 틀리게 들어가는 경우가 있다.");
}

{ // 깔때기
  const s = pres.addSlide();
  header(s, "02 · 데이터 깔때기", "영상 1만 3천 편에서 포지션 1만 7천 개까지");
  statRow(s, [["13,645", "수집 영상", K.ink], ["110,192", "(영상, 대상) 쌍", K.ink], ["28,619", "방향 콜 (c* ≥ 4.5)\nup 26,330 · down 2,289", K.red], ["17,161", "포지션 (보유 7거래일)", K.blue]], 1.65, 36);
  const rows = [[H("단계"), H("수"), H("내용")],
    ["수집 영상", "13,645", "2024-07-01 ~ 2026-10-01, 메인 채널 + 게스트 출연"],
    ["추출 대상 영상", "10,853", "중복 풀버전·편집본·다인 패널 등 제외"],
    ["(영상, 대상) 쌍", "110,192", "영상 10,671편 × 70개 자산 그룹 사전 매칭"],
    ["콜 아님 / neutral / 확신도 미달", "52,166 / 11,591 / 17,814", "LLM 게이트에서 탈락 (결과 없는 2쌍 제외)"],
    [B("콜 (up/down, c* ≥ 4.5)"), B("28,619", K.red), "영상 7,411편 (메인 4,726 · 게스트 2,685)"],
    [B("포지션"), B("17,161", K.blue), "같은 화자·티커가 보유 기간 안에 반복한 콜은 하나로, 방향 엇갈린 692묶음 제외"]];
  table(s, rows, { x: M, y: 3.5, w: CW, colW: [3.3, 2.5, CW - 5.8], fontSize: 13, rowH: 0.43 });
  s.addNotes("영상마다 70개 자산 그룹 중 언급된 대상을 사전으로 먼저 찾아 11만 쌍을 만들고, LLM이 그중 방향 콜을 골랐다. 절반 가까이는 '콜 아님'(설명·과거 이야기), 1만 개는 중립. 확신도 기준을 넘은 콜이 2만 8천 개. 같은 사람이 같은 종목을 며칠 안에 반복한 콜은 하나로 합쳐 포지션 1만 7천 개가 됐다.");
}

{ // 자산 70개
  const s = pres.addSlide();
  header(s, "02 · 대상 자산", "70개 자산 그룹: 반도체와 대형주에 콜이 몰린다");
  fig(s, "calls_top_targets.png", M, 1.6, 6.3, 5.4, 1200, 919);
  const x = 7.3, cw = W - M - x;
  const rows = [[H("유형"), H("그룹 수"), H("콜 수"), H("예")],
    ["개별 종목", "33", "9,529", "삼성전자, SK하이닉스, 엔비디아"],
    ["섹터", "21", "11,838", "반도체, 2차전지, 조선, 로봇"],
    ["지수", "8", "4,024", "코스피, S&P500, 나스닥"],
    ["환율·금리", "5", "2,023", "원/달러, 미국 금리"],
    ["원자재·코인", "3", "1,205", "금, 유가, 비트코인"]];
  table(s, rows, { x, y: 1.8, w: cw, colW: [1.25, 0.95, 1.0, cw - 3.2], fontSize: 12, rowH: 0.45 });
  bullets(s, ["그룹은 사전 테스트에서 언급량 상위 70개로 고정 (사전 등록)", "섹터는 대표 ETF·종목으로 직접 매매 (48개 직접, 22개 대리 티커)",
    "‘메모리 반도체’는 삼성전자·하이닉스 동일가중 바스켓"], { x, y: 4.75, w: cw, h: 2.0, fontSize: 13, paraSpaceAfter: 6 });
  s.addNotes("콜이 어디에 몰리는지. 반도체, 삼성전자, 하이닉스가 압도적이고, 코스피·S&P500 같은 지수가 뒤따른다. 70개 그룹은 사전 테스트에서 언급량 기준으로 정해 고정했다. 섹터는 대표 ETF나 대표 종목 티커로 직접 수익률을 쟀다.");
}

{ // 파이프라인
  const s = pres.addSlide();
  header(s, "02 · 발언 추출 파이프라인", "자막 → 대상 매칭 → LLM 게이트 → 확신도 필터");
  const steps = [["STEP 01", "자막 수집", "유튜브 한국어 자동 자막\n(ASR 노이즈 포함)"],
    ["STEP 02", "대상 사전 매칭", "70개 자산 그룹 표면형으로\n(영상, 대상) 쌍과\n발췌문(앞 2 + 뒤 3문단) 생성"],
    ["STEP 03", "LLM 게이트", "gpt-4.1-mini (temp 0)\n예/아니오 게이트를 차례로\n→ 방향·기간·인용문"],
    ["STEP 04", "확신도 필터", "게이트마다 1·2위 토큰의\nlogprob 차이 중 최솟값\nc* ≥ 4.5 인 것만 콜로 채택"]];
  const cw = (CW - 0.9) / 4;
  steps.forEach(([k, t, d], i) => {
    const x = M + i * (cw + 0.3), y = 1.9;
    card(s, x, y, cw, 2.9);
    txt(s, k, { x: x + 0.3, y: y + 0.3, w: cw - 0.6, h: 0.3, fontSize: 11, bold: true, color: K.red });
    txt(s, t, { x: x + 0.3, y: y + 0.65, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true, color: K.ink });
    txt(s, d, { x: x + 0.3, y: y + 1.25, w: cw - 0.6, h: 1.5, fontSize: 13, color: K.body, lineSpacingMultiple: 1.15 });
    if (i < 3) txt(s, "→", { x: x + cw, y: y + 1.1, w: 0.3, h: 0.5, fontSize: 18, bold: true, color: K.mute, align: "center" });
  });
  const hw = (CW - 0.3) / 2;
  [["왜 영상 전체가 아니라 (영상, 대상) 쌍인가", "한 영상에 여러 자산 이야기가 섞여 있다. 대상마다 주변 문단만 보여 주면 LLM이 ‘이 대상에 대해’ 판단하게 되고, 쌍 단위로 정답과 비교해 채점할 수 있다."],
    ["편향 방지", "프롬프트에 업로드 이후 시장 정보를 넣지 않는다. LLM은 방향만 뽑고 맞았는지는 판단하지 않는다. 비-LLM 베이스라인도 같은 발췌문을 받는다."]].forEach(([t, d], i) => {
    const x = M + i * (hw + 0.3), y = 5.05;
    card(s, x, y, hw, 1.65);
    txt(s, [{ text: t, options: { bold: true, color: K.ink, fontSize: 15, breakLine: true, paraSpaceAfter: 6 } }, { text: d, options: { fontSize: 13 } }],
      { x: x + 0.3, y: y + 0.22, w: hw - 0.6, h: 1.3 });
  });
  s.addNotes("영상 전체를 한 번에 넣지 않고, 먼저 사전으로 대상 후보를 찾은 뒤 대상마다 발췌문을 LLM에 준다. LLM은 예/아니오 게이트를 순서대로 답하고 마지막에 방향을 고른다. 각 답의 logprob로 1등과 2등 토큰의 차이를 재고, 가장 약한 게이트의 차이가 4.5 이상인 것만 콜로 쓴다.");
}

{ // 게이트와 확신도
  const s = pres.addSlide();
  header(s, "02 · LLM 게이트와 확신도", "‘콜’의 정의를 게이트로 쪼개고, 가장 약한 고리로 확신도를 잰다");
  const gates = [["1", "is_forward", "미래 전망인가? (과거 설명·복기는 아님)"], ["2", "is_own_view", "본인 견해인가? (남의 말 인용·질문은 아님)"],
    ["3", "is_price_view", "가격에 대한 전망인가? (실적·업황 설명만은 아님)"], ["4", "direction", "up / down / neutral"], ["5", "horizon · quote", "기간 표현과 근거 인용문"]];
  gates.forEach(([n, g, d], i) => {
    const y = 1.85 + i * 0.78;
    card(s, M, y, 5.6, 0.66);
    txt(s, n, { x: M + 0.2, y, w: 0.4, h: 0.66, fontSize: 18, bold: true, color: K.red, valign: "middle" });
    txt(s, g, { x: M + 0.65, y, w: 1.75, h: 0.66, fontSize: 13, bold: true, color: K.ink, valign: "middle" });
    txt(s, d, { x: M + 2.4, y, w: 3.1, h: 0.66, fontSize: 12, color: K.body, valign: "middle" });
  });
  txt(s, "확신도 = min(게이트별 logprob 마진, 방향 마진)\n마진 = 1위 토큰과 의미상 경쟁 토큰(true↔false 등)의 logprob 차이", { x: M, y: 5.85, w: 5.6, h: 0.8, fontSize: 12, color: K.sub });
  fig(s, "conviction_hist.png", 6.45, 1.6, W - M - 6.45, 4.3, 1280, 720);
  bullets(s, ["c*는 dev 30편 영상 단위 5-fold CV로 결정 (상위 유지 비율 1.0·0.8·0.6·0.4 중 선택)", "test에는 고정 값 4.5를 한 번만 적용 · 강건성에서 7, 10.25도 확인"],
    { x: 6.6, y: 5.95, w: W - M - 6.6, h: 1.0, fontSize: 12, paraSpaceAfter: 4 });
  s.addNotes("콜의 정의를 네 개의 질문으로 쪼갰다. 미래인가, 본인 생각인가, 가격 이야기인가, 어느 방향인가. LLM이 각 질문에 답할 때 1등 답과 2등 답의 logprob 차이를 보면 얼마나 확신하는지 알 수 있다. 가장 약한 게이트의 마진을 확신도로 쓰고, 4.5 이상만 콜로 채택했다. up/down으로 답한 4만 6천 쌍 중 62%가 남았다.");
}

{ // 평가 설계
  const s = pres.addSlide();
  header(s, "02 · 평가 설계", "dev에서 정하고, 봉인한 test에서 한 번만 잰다");
  const hw = (CW - 0.3) / 2;
  card(s, M, 1.85, hw, 2.4);
  txt(s, [B("dev 30편 (튜닝용)"), { text: "", options: { breakLine: true } }].slice(0, 1), { x: M + 0.3, y: 2.05, w: hw - 0.6, h: 0.4, fontSize: 18 });
  bullets(s, ["370쌍, 정답 방향 콜 63건 (down 12건)", "프롬프트·임계값·비-LLM 규칙과 가중치는 모두 여기서", "영상 단위 5-fold CV로 out-of-fold 성능 보고"], { x: M + 0.3, y: 2.6, w: hw - 0.6, h: 1.6, fontSize: 13, paraSpaceAfter: 6 });
  const x2 = M + hw + 0.3;
  card(s, x2, 1.85, hw, 2.4, K.ink);
  txt(s, "test 30편 (봉인)", { x: x2 + 0.3, y: 2.05, w: hw - 0.6, h: 0.4, fontSize: 18, bold: true, color: K.white });
  txt(s, [{ text: "251쌍, 정답 방향 콜 64건 (down 8건)", options: { bullet: true, breakLine: true } },
    { text: "모델마다 1회만 실행·채점, 결과가 나빠도 수정 안 함", options: { bullet: true, breakLine: true } },
    { text: "사전 등록 문서(2026-11-29)에 규칙 고정", options: { bullet: true } }], { x: x2 + 0.3, y: 2.6, w: hw - 0.6, h: 1.6, fontSize: 13, color: K.soft, paraSpaceAfter: 6 });
  const rows = [[H("지표"), H("정의"), H("왜")],
    [B("Strict F1 (주 지표)"), "대상과 방향(up/down)까지 정답과 일치해야 정답", "점수가 ‘방향을 맞혔나’로 계산되므로 방향 오류가 가장 치명적"],
    [B("Flip% < 5% (제약)"), "정답 up을 down으로(또는 반대로) 뒤집은 비율", "방향 뒤집기는 실력 점수를 정반대로 만든다"],
    [B("down 재현율"), "정답 하락 콜 중 맞힌 수", "하락 콜은 8%뿐이라 놓치기 쉽다"],
    [B("쌍대 부트스트랩"), "영상 단위 2,000회 재표본, 모델 간 차이의 CI·p", "같은 영상에서 비교해 영상 난이도 차이를 상쇄"]];
  table(s, rows, { x: M, y: 4.5, w: CW, colW: [2.6, 4.7, CW - 7.3], fontSize: 12, rowH: 0.42 });
  s.addNotes("사람이 정답을 단 영상 60편을 dev 30, test 30으로 나눴다. 모든 튜닝은 dev에서만 했고, test는 봉인했다가 모델마다 한 번만 돌렸다. 이 규칙을 test를 열기 전에 문서로 사전 등록했다. 주 지표는 대상과 방향까지 맞아야 하는 Strict F1이고, 방향을 뒤집는 오류는 5% 미만이어야 한다는 제약을 걸었다.");
}

{ // 비교 모델
  const s = pres.addSlide();
  header(s, "02 · 비교 모델", "LLM 3종 vs 비-LLM 8종, 입력은 똑같은 발췌문");
  const rows = [[H("종류"), H("모델"), H("방법")],
    [{ text: "LLM", options: { bold: true, color: K.blue } }, B("stage2 (채택)"), "게이트형 2단계 + logprob 확신도 필터 c*"],
    ["", "v5 · v7b", "1-pass JSON 추출 (게이트·확신도 없음)"],
    [{ text: "비-LLM", options: { bold: true, color: K.red } }, B("규칙·사전"), "방향어 사전 + 부정·시제 규칙"],
    ["", "TF-IDF · TF-IDF+규칙", "문자 n-gram 로지스틱 회귀 2단계, 클래스 균형"],
    ["", "hybrid+kiwi", "형태소 TF-IDF + 술어 극성 피처(부정·시제·명령형)"],
    ["", "상승 전용 hybrid · kiwi", "방향은 항상 up, 콜 여부만 판단"],
    ["", "klue/roberta · kcbert", "한국어 사전학습 인코더 미세조정 (none/up/down 3분류)"]];
  table(s, rows, { x: M, y: 1.85, w: 8.2, colW: [1.1, 2.6, 4.5], fontSize: 13, rowH: 0.52 });
  const x = 9.1, cw = W - M - x;
  card(s, x, 1.85, cw, 4.2);
  txt(s, [{ text: "공정한 비교를 위해", options: { bold: true, fontSize: 16, color: K.ink, breakLine: true, paraSpaceAfter: 8 } },
    { text: "모두 같은 발췌문(앞 2 + 뒤 3문단)을 받는다", options: { bullet: true, breakLine: true } },
    { text: "비-LLM의 가중치·임계값도 dev 5-fold CV로 선택", options: { bullet: true, breakLine: true } },
    { text: "인코더는 표준 하이퍼파라미터 고정 (lr 2e-5, 8 epoch)", options: { bullet: true, breakLine: true } },
    { text: "차이는 분류기뿐", options: { bullet: true, bold: true, color: K.blue } }], { x: x + 0.3, y: 2.1, w: cw - 0.6, h: 3.8, fontSize: 13, paraSpaceAfter: 8 });
  s.addNotes("LLM을 쓸 이유가 있는지 보려고 비-LLM을 여덟 가지 만들었다. 규칙 사전, TF-IDF, 형태소 분석기 kiwi로 부정과 시제를 잡는 모델, 한국어 BERT 계열 미세조정까지. 입력은 모두 같은 발췌문이라 차이는 분류기뿐이다.");
}

{ // 추출 성능
  const s = pres.addSlide();
  header(s, "02 · 추출 성능 (RQ1)", "새 영상까지 일반화되는 건 LLM뿐이다");
  fig(s, "extraction_dev_test.png", M, 1.65, 7.9, 5.1, 1440, 919);
  sideCards(s, 8.85, 1.75, [["+22~50%p", "test Strict F1 차이 (stage2 − 비-LLM 8종)\n쌍대 영상 부트스트랩, 모두 p < 0.02", K.blue],
    ["+12.6 vs −7.9%p", "dev → test 평균 F1 변화 (LLM vs 비-LLM)", K.ink], ["상한으로 읽기", "LLM 셋 모두 test에서 올라 test가 쉬웠을 수 있다", K.red]], 1.45);
  s.addNotes("빈 원이 dev 교차검증, 채운 원이 test. dev에서는 LLM 50%, 비-LLM 최고 47.8%로 비슷했다. 그런데 test에서 LLM은 모두 올랐고, dev를 보고 사전이나 규칙을 손으로 만든 비-LLM은 크게 떨어졌다. 규칙 사전은 46%에서 25%로. 그래서 LLM을 쓰는 근거는 '새 영상에 대한 일반화'다. 다만 LLM이 전부 오른 걸 보면 test가 쉬웠을 수 있어 격차 크기는 상한이다.");
}

{ // test 상세
  const s = pres.addSlide();
  header(s, "02 · test 30편 상세", "정밀도·재현율 모두 앞서고, 하락 콜과 방향 뒤집기에서 차이가 크다");
  const rows = [[H("모델"), H("Strict P"), H("Strict R"), H("Strict F1 [95% CI]"), H("Flip%"), H("down 재현"), H("ROC-AUC")],
    [B("stage2 (c* = 4.5)", K.blue), "61.1%", "68.8%", B("64.7% [49.5, 73.8]", K.blue), B("0.0%"), B("4/8"), B("0.735")],
    ["v5 (1-pass LLM)", "68.3%", "43.8%", "53.3% [32.5, 67.6]", "7.3%", "0/8", "—"],
    ["v7b (1-pass LLM)", "44.6%", "64.1%", "52.6% [32.4, 69.0]", "5.4%", "3/8", "0.516"],
    ["상승 전용 hybrid (비-LLM 최고)", "40.3%", "45.3%", "42.6% [28.2, 54.1]", "0.0%", "—", "0.570"],
    ["TF-IDF+규칙", "34.3%", "37.5%", "35.8% [24.3, 43.7]", { text: "7.1%", options: { color: K.red } }, "0/8", "0.546"],
    ["hybrid+kiwi", "31.0%", "34.4%", "32.6% [19.2, 42.8]", { text: "5.6%", options: { color: K.red } }, "0/8", "0.617"],
    ["규칙·사전", "29.2%", "21.9%", "25.0% [12.2, 35.7]", { text: "6.2%", options: { color: K.red } }, "0/8", "0.429"]];
  table(s, rows, { x: M, y: 1.85, w: CW, colW: [3.2, 1.3, 1.3, 2.6, 1.1, 1.3, CW - 10.8], fontSize: 13, rowH: 0.47, align: "center" });
  bullets(s, ["비-LLM은 하락 콜을 하나도 못 맞혔다. 하이브리드는 down을 17건 예측해 전부 틀림 → Flip% 제약(5%) 위반",
    "확신도 ROC-AUC 0.735: 맞는 콜과 틀린 콜을 구분한다 (비-LLM은 0.39~0.68)",
    "LLM끼리 차이(stage2가 v5·v7b보다 +11~12%p)는 30편에서 유의하지 않음"], { x: M, y: 5.75, w: CW, h: 1.4, fontSize: 13, paraSpaceAfter: 4 });
  s.addNotes("test 상세. 채택한 stage2가 정밀도와 재현율 모두 높고, 방향을 뒤집은 경우가 0건이다. 비-LLM은 하락 콜을 하나도 맞히지 못했고 몇몇은 방향 뒤집기 제약도 어겼다. LLM끼리의 차이는 표본이 작아 유의하지 않다.");
}

{ // 학습 곡선
  const s = pres.addSlide();
  header(s, "02 · 라벨을 더 모으면?", "라벨 24편까지 늘려도 비-LLM은 LLM zero-shot에 못 미친다");
  fig(s, "learning_curve.png", M, 1.65, 8.2, 5.1, 1520, 920);
  const x = 8.95, cw = W - M - x;
  card(s, x, 2.0, cw, 4.2);
  txt(s, [{ text: "아직은 아니다", options: { bold: true, fontSize: 20, color: K.ink, breakLine: true, paraSpaceAfter: 10 } },
    { text: "hybrid·klue는 12편부터 평평하다", options: { bullet: true, breakLine: true } },
    { text: "TF-IDF·kiwi는 아직 오르는 중 — 라벨이 훨씬 많으면 격차가 줄 수는 있다", options: { bullet: true, breakLine: true } },
    { text: "그 라벨링 비용 자체가 LLM을 쓰는 이유", options: { bullet: true, bold: true, color: K.blue } }],
    { x: x + 0.35, y: 2.3, w: cw - 0.7, h: 3.7, fontSize: 14, paraSpaceAfter: 10 });
  s.addNotes("라벨이 적어서 비-LLM이 진 것 아니냐는 반론에 대한 답. dev 안에서 학습 영상 수를 6, 12, 18, 24편으로 늘려 봤다. 24편까지 써도 LLM zero-shot 50%에 못 미친다. 두 모델은 이미 평평하고, 두 모델은 아직 오르고 있어서 라벨이 훨씬 많으면 달라질 수 있다. 다만 사전이 dev 전체를 보고 만들어져 곡선이 실제보다 좋게 나왔을 수도 있다.");
}

{ // gpt-5-mini
  const s = pres.addSlide();
  header(s, "02 · 모델을 바꾸면? (사후 분석)", "추론형 gpt-5-mini도 F1은 같다: 확신도 필터가 차이를 메운다");
  const rows = [[H("모델"), H("확신도 필터"), H("Strict P"), H("Strict R"), H("Strict F1 [95% CI]"), H("down 재현"), H("비용")],
    [B("gpt-4.1-mini"), "c* = 4.5 (사전 등록)", "61.1%", "68.8%", B("64.7% [49.5, 73.8]"), "4/8", "—"],
    ["gpt-4.1-mini", "없음", "47.7%", "81.2%", "60.1% [45.0, 70.4]", "5/8", "$0.35"],
    [B("gpt-5-mini (low)"), "없음 (logprob 불가)", "50.4%", "89.1%", B("64.4% [51.7, 73.7]"), B("8/8"), "$0.39"]];
  table(s, rows, { x: M, y: 1.9, w: CW, colW: [2.1, 2.4, 1.2, 1.2, 2.6, 1.3, CW - 10.8], fontSize: 13, rowH: 0.52, align: "center" });
  const hw = (CW - 0.6) / 3;
  [["p = 0.98", "gpt-5-mini vs gpt-4.1-mini + c*\nF1 차이 −0.3%p", K.ink], ["재현율 vs 정밀도", "gpt-5-mini는 재현율로,\ngpt-4.1-mini + c*는 정밀도로\n같은 F1에 도달", K.blue],
    ["본 추출은 유지", "사전 등록 절차, 임계값 조절 가능,\n속도 약 3배 (초당 3.7 vs 1.3쌍)", K.ink]].forEach(([b, d, c], i) => {
    const x = M + i * (hw + 0.3);
    card(s, x, 4.25, hw, 2.0);
    txt(s, b, { x: x + 0.3, y: 4.45, w: hw - 0.6, h: 0.55, fontSize: 22, bold: true, color: c });
    txt(s, d, { x: x + 0.3, y: 5.05, w: hw - 0.6, h: 1.1, fontSize: 13, color: K.sub });
  });
  txt(s, "※ 사전 등록에 없던 비교이고 test를 한 번 더 쓴 것이므로 모델 선택에는 쓰지 않는다. 프롬프트가 gpt-4.1-mini 기준이라 gpt-5-mini에 불리할 수 있다.", { x: M, y: 6.5, w: CW, h: 0.45, fontSize: 11, color: K.mute });
  s.addNotes("여러 모델을 비교해 보라는 요청에 따라 같은 프롬프트를 추론형 gpt-5-mini로 돌렸다. 하락 콜 8건을 모두 잡는 등 재현율이 높지만, gpt-4.1-mini에 확신도 필터를 건 것과 F1이 같다. 그래서 본 추출은 사전 등록한 gpt-4.1-mini + c*로 유지했고, 이 결과는 '모델을 바꿔도 결론이 같다'는 강건성 근거로만 쓴다.");
}

{ // 추출된 콜의 모습
  const s = pres.addSlide();
  header(s, "02 · 추출된 콜의 모습", "유튜버 콜의 92%는 ‘오른다’, 시간이 갈수록 늘었다");
  fig(s, "calls_by_month.png", M, 1.6, 7.9, 4.0, 1520, 720);
  sideCards(s, 8.85, 1.75, [["92% : 8%", "up 26,330 vs down 2,289\n→ 단순 적중률은 상승장에서 부풀려진다", K.red],
    ["55%", "기간 ‘중기’(분기·하반기) 표현\n단기 18% · 언급 없음 22% · 장기 6%", K.ink], ["55% : 45%", "게스트 출연 콜 15,877 vs\n메인 채널 콜 12,742", K.ink]], 1.28);
  takeaway(s, "이 쏠림 때문에 점수는 ‘같은 방향을 찍은 봇’ 대비 초과 적중으로 잰다 (다음 파트)", 6.1);
  s.addNotes("뽑힌 콜의 모습. 92%가 상승 콜이다. 표본 기간이 대체로 상승장이라, 그냥 적중률을 쓰면 모두 실력자로 나온다. 그래서 점수는 같은 방향을 무작정 찍는 봇 대비 얼마나 더 맞혔는지로 잰다. 2025년 하반기부터 콜이 늘어난 건 수집 영상 수와 시장 관심이 함께 늘어난 영향이다.");
}

// ═════════ PART 03 ═════════
divider("03", "인간지표 점수 (RQ2)", "유튜버에게 방향 예측 실력이 있나, 그리고 그것이 이어지나");

{ // 점수 설계
  const s = pres.addSlide();
  header(s, "03 · 점수 설계", "같은 방향을 찍은 ‘봇’보다 얼마나 더 맞혔나");
  card(s, M, 1.7, 6.6, 2.0);
  s.addImage({ path: path.join(AS, "score_formula.png"), x: M + 0.45, y: 1.85, w: 5.7, h: 5.7 * 287 / 1714 });
  txt(s, "p_j = 같은 자산이 과거에 같은 방향으로 H거래일 움직인 비율 (상승장 편향 제거)\nshrinkage k = 10 · 매월 말, 보유가 끝난 콜만으로 채점 (point-in-time)", { x: M + 0.3, y: 2.9, w: 6.0, h: 0.7, fontSize: 12, color: K.sub });
  txt(s, "예시: 적중률이 같아도 점수는 다르다", { x: M, y: 4.0, w: 6.6, h: 0.35, fontSize: 15, bold: true, color: K.ink });
  const rows = [[H(""), H("유튜버 A"), H("유튜버 B")], ["콜", "up 8 · down 2", "up 10"], ["적중", "up 6 · down 1", "up 7"], ["원 적중률", "70%", "70%"],
    ["같은 방향 봇의 기대 적중률", "59%", "65%"], [B("초과 적중 e"), B("+0.11", K.red), B("+0.05")]];
  table(s, rows, { x: M, y: 4.45, w: 6.6, colW: [2.8, 1.9, 1.9], fontSize: 12, rowH: 0.36, align: "center" });
  const x = 7.65, cw = W - M - x;
  card(s, x, 1.7, cw, 4.95);
  txt(s, [{ text: "왜 이렇게 쟀나", options: { bold: true, fontSize: 17, color: K.ink, breakLine: true, paraSpaceAfter: 10 } },
    { text: "상승장에서 up만 외치면 원 적중률이 높다 → 자산·방향별 기대 적중률 p를 뺀다", options: { bullet: true, breakLine: true } },
    { text: "하락을 맞히는 건 더 어렵다 → down 콜은 p가 낮아 맞히면 점수가 크다 (A가 B보다 높은 이유)", options: { bullet: true, breakLine: true } },
    { text: "콜이 적은 화자는 우연의 영향이 크다 → n/(n+k)로 0 쪽으로 당긴다", options: { bullet: true, breakLine: true } },
    { text: "미래 정보 차단 → 월말까지 보유가 끝난 콜만 점수에 들어간다", options: { bullet: true } }],
    { x: x + 0.3, y: 1.95, w: cw - 0.6, h: 4.5, fontSize: 14, paraSpaceAfter: 10 });
  s.addNotes("점수는 제안서 설계 그대로. 유튜버 A와 B는 원 적중률이 70%로 같지만, A는 맞히기 어려운 하락도 맞혔다. 같은 방향을 무작정 찍는 봇의 기대 적중률을 빼면 A가 더 높다. 콜이 적은 사람은 0 쪽으로 당기고, 매월 말 그때까지 결과가 확정된 콜만 쓴다.");
}

{ // 포지션 변환
  const s = pres.addSlide();
  header(s, "03 · 콜에서 포지션으로", "실행 과정에서 제안서와 달라진 규칙");
  const rows = [[H("항목"), H("제안서"), H("실제"), H("이유")],
    [B("보유 기간"), "말투로 1·20·60거래일", B("공통 7거래일 (강건성 3·5)"), "기간 표현의 77%가 중기·불명확해 말투로 나누기 어려움"],
    [B("자산"), "국내 상장 ETF로 매핑", B("대상 티커 직접 70개, 해외 포함"), "해외·개별 종목 콜을 버리지 않기 위해, 현지 통화 수익률"],
    [B("진입 시점"), "15:30 전 업로드면 당일 종가", B("업로드 날짜만 사용"), "업로드 시각이 없음 → 한국·아시아는 다음 거래일 종가, 미국·코인·환율은 업로드일 이후 첫 종가"],
    [B("반복 콜"), "—", B("같은 화자·티커, 앵커 진입 후 H일 안이면 합침"), "같은 말을 여러 영상에서 반복하면 한 콜이 과대 반영됨. 방향이 엇갈린 묶음은 제외"],
    [B("화자"), "채널 단위", B("화자표 v3.1의 발언자 단위 (39명)"), "게스트는 여러 채널에 나오므로 사람을 기준으로"]];
  table(s, rows, { x: M, y: 1.85, w: CW, colW: [1.6, 2.6, 3.6, CW - 7.8], fontSize: 12, rowH: [0.42, 0.66, 0.66, 0.85, 0.85, 0.66] });
  takeaway(s, "점수 공식·분위·포트폴리오·검정은 설계안 그대로 — 바뀐 건 실행 세부뿐", 6.3);
  s.addNotes("설계안에서 실행 과정에서 바뀐 부분. 보유 기간은 콜의 기간 표현이 대부분 모호해 7거래일로 통일하고 3일·5일로 강건성을 봤다. ETF 매핑 대신 티커를 직접 써서 해외 자산까지 포함했다. 업로드 시각이 없어 날짜 기준으로 보수적으로 진입했다. 같은 사람이 같은 종목을 반복해서 말한 건 하나로 합쳤다.");
}

{ // 실력
  const s = pres.addSlide();
  header(s, "03 · 실력은 있나 (RQ2)", "봇보다 더 맞히지 못한다: 초과 적중 ≈ 0");
  fig(s, "speaker_e.png", M, 1.6, 7.9, 4.2, 1520, 800);
  sideCards(s, 8.85, 1.75, [["54.1% vs 54.8%", "원 적중률 vs 봇 기대 적중률\n→ 초과 적중 e = −0.7%p", K.ink],
    ["0명 / 2명", "유의하게 잘 맞힘 / 틀림 (39명 중)\n39번 검정하면 우연으로 나올 만한 수", K.red], ["−0.8 / +0.4%p", "up 콜 / down 콜의 초과 적중\n하락 콜도 봇과 비슷", K.ink]], 1.28);
  takeaway(s, "39명 모두의 신뢰구간이 거의 0을 지난다 — 실력자도 역지표도 표본에서 드러나지 않는다", 6.1);
  s.addNotes("전 기간 화자별 초과 적중. 점이 e, 선이 95% 신뢰구간이다. 대부분 0을 지난다. 유의하게 음수인 사람 2명은 39번 검정하면 우연히 나올 만한 수다. 전체를 합치면 적중률 54.1%인데, 같은 방향을 찍는 봇도 54.8%를 맞힌다. 화자는 익명으로 표시했다.");
}

{ // 지속성
  const s = pres.addSlide();
  header(s, "03 · 실력이 이어지나 (RQ2)", "이번 달 순위는 다음 달 성과를 예측하지 못한다");
  const cw = (CW - 0.3) / 2;
  [["−0.041", "t = −1.03 · 26개월 중 양수 38%", "월별 Spearman 순위상관\n(t월 점수 순위 → t+1월 초과 적중)"], ["−0.145", "p = 0.38 · 화자 38명", "겹치지 않는 앞/뒤 절반\n화자 점수 순위상관 (기준 2025-08-16)"]].forEach(([b, b2, d], i) => {
    const y = 1.8 + i * 2.1;
    card(s, M, y, cw, 1.9);
    txt(s, b, { x: M + 0.3, y: y + 0.2, w: 2.8, h: 0.9, fontSize: 44, bold: true, color: K.red, valign: "middle" });
    txt(s, b2, { x: M + 0.3, y: y + 1.15, w: 2.9, h: 0.5, fontSize: 13, bold: true, color: K.sub });
    txt(s, d, { x: M + 3.3, y: y + 0.4, w: cw - 3.6, h: 1.2, fontSize: 14, color: K.body });
  });
  const x = M + cw + 0.3;
  txt(s, "분위 전이행렬 (행: 앞 기간, 열: 뒤 기간, 화자 수)", { x, y: 1.8, w: cw, h: 0.35, fontSize: 14, bold: true, color: K.ink });
  const tm = [[2, 1, 1, 2, 1], [0, 3, 1, 1, 3], [0, 1, 2, 2, 2], [2, 2, 1, 2, 1], [3, 1, 2, 1, 1]];
  const hr = [H("앞 \\ 뒤"), ...[1, 2, 3, 4, 5].map((q) => ({ text: `Q${q}`, options: { bold: true, color: K.white, fill: { color: K.ink }, align: "center" } }))];
  const rows = [hr, ...tm.map((r, i) => [B(`Q${i + 1}`), ...r.map((v, j) => ({ text: String(v), options: { align: "center", bold: i === j, color: i === j ? K.blue : K.body, fill: { color: i === j ? "E8EEFB" : K.white } } }))])];
  table(s, rows, { x, y: 2.25, w: cw, colW: [1.2, ...Array(5).fill((cw - 1.2) / 5)], fontSize: 14, rowH: 0.42 });
  txt(s, "같은 분위에 머문 화자 10명 / 38명 — 무작위라면 기대 7.6명\n상위 Q1 → 하위 Q5로 간 화자 1명, Q5 → Q1로 간 화자 3명", { x, y: 4.95, w: cw, h: 0.8, fontSize: 13, color: K.sub });
  takeaway(s, "실력이 있다면 순위가 이어져야 한다 → 순위는 매달 사실상 새로 섞인다", 6.15);
  s.addNotes("실력이라면 이어져야 한다. 매달 점수 순위와 다음 달 성과의 순위상관을 보면 평균 −0.04로 0과 구분되지 않는다. 기간을 반으로 나눠 앞 절반 점수와 뒤 절반 점수를 비교해도 −0.15. 전이행렬을 보면 같은 분위에 머문 사람이 무작위 기대치와 비슷하고, 꼴찌 분위에서 1등 분위로 간 사람이 오히려 더 많다.");
}

// ═════════ PART 04 ═════════
divider("04", "롱숏 포트폴리오 (RQ3)", "상위는 따라 하고 하위는 반대로 하면 돈이 되나");

{ // 포트폴리오 설계
  const s = pres.addSlide();
  header(s, "04 · 포트폴리오와 검정 설계", "캘린더 타임 롱숏 + 3팩터 α");
  card(s, M, 1.7, CW, 1.15);
  s.addImage({ path: path.join(AS, "ls_formula.png"), x: M + 0.4, y: 1.92, w: 4.2, h: 4.2 * 185 / 1345 });
  txt(s, "매월 말 채점 10건 이상 화자를 5분위로 → 다음 달 콜을 분위별로 매매. 매 거래일 살아 있는 포지션을 1/σ 가중 평균해 일별 수익률 하나로 (겹치는 창 없음)",
    { x: M + 5.0, y: 1.8, w: CW - 5.3, h: 0.95, fontSize: 13, color: K.body, valign: "middle" });
  card(s, M, 3.05, CW, 1.15);
  s.addImage({ path: path.join(AS, "regression_formula.png"), x: M + 0.4, y: 3.38, w: 7.6, h: 7.6 * 198 / 3312 });
  txt(s, "KOSPI·S&P500·금 3팩터 회귀의 α. 대괄호 항을 넣으면 Treynor-Mazuy 타이밍 (γ > 0 = 타이밍 실력)", { x: M + 8.3, y: 3.15, w: CW - 8.6, h: 0.95, fontSize: 13, color: K.body, valign: "middle" });
  const cw = (CW - 0.9) / 4;
  [["Newey-West t", "lag 5 (메인), lag 20 (강건성)"], ["순열 검정", "분위 배정을 1,000번 섞어 실제 α가 상위 5%인지"], ["분위 단조성", "α(P1) > α(P2) > … > α(P5)인지"], ["거래비용", "왕복 0.1%, 0.2%를 빼고 다시"]].forEach(([t, d], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 4.45, cw, 1.6);
    txt(s, t, { x: x + 0.3, y: 4.65, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: K.red });
    txt(s, d, { x: x + 0.3, y: 5.1, w: cw - 0.6, h: 0.85, fontSize: 13, color: K.body });
  });
  txt(s, "P1 = 상위 분위를 따라 하기 (up 콜 롱, down 콜 숏) · P5 = 하위 분위 · LS = P1 − P5 = 하위 분위를 반대로 하기(‘전반꿀’ 규칙) 포함", { x: M, y: 6.3, w: CW, h: 0.5, fontSize: 12, color: K.sub });
  s.addNotes("포트폴리오는 설계안 그대로. 매달 화자를 5분위로 나누고, 다음 달 그 사람들의 콜을 분위별로 따라 한다. 롱숏은 상위 분위 수익률에서 하위 분위 수익률을 뺀 것, 즉 상위는 따라 하고 하위는 반대로 하는 전략이다. 시장 노출을 빼기 위해 코스피, S&P500, 금 3팩터 회귀의 알파를 보고, 순열 검정과 거래비용까지 확인했다.");
}

{ // 분위 알파
  const s = pres.addSlide();
  header(s, "04 · 분위별 알파 (RQ3)", "상위 분위가 하위 분위보다 낫지 않다");
  fig(s, "quantile_alpha_main.png", M, 1.55, 6.2, 4.1, 1280, 800);
  const x = 7.05, cw = W - M - x;
  const rows = [[H("포트폴리오"), H("연 평균"), H("샤프"), H("3팩터 α"), H("t (NW5)")],
    ["P1 (상위)", "+21.7%", "1.01", "−0.8%", "−0.11"], ["P2", "+26.4%", "1.39", "+8.1%", "1.02"], ["P3", "+21.1%", "1.18", "−0.8%", "−0.16"],
    ["P4", "+22.5%", "1.19", "+2.1%", "0.27"], ["P5 (하위)", "+29.2%", "1.62", "+7.3%", "1.11"],
    [B("LS = P1 − P5", K.red), B("−7.5%", K.red), B("−0.53", K.red), B("−8.1%", K.red), B("−0.92", K.red)], ["전체 콜 동일 규칙", "+26.7%", "1.39", "+3.4%", "0.62"]];
  table(s, rows, { x, y: 1.7, w: cw, colW: [1.9, 1.05, 0.85, 1.1, cw - 4.9], fontSize: 12, rowH: 0.42, align: "center" });
  txt(s, "2024-08-02 ~ 2026-10-14 (574거래일)", { x, y: 5.15, w: cw, h: 0.3, fontSize: 11, color: K.mute });
  statRow(s, [["단조 감소 없음", "실력이 있다면 P1 → P5로 내려가야 한다", K.ink], ["−8.1%", "LS 3팩터 α (연) · t = −0.92", K.red], ["p = 0.31", "순열 검정 1,000회 (양측)", K.ink]], 5.75, 24);
  s.addNotes("분위별 3팩터 알파. 실력이 있다면 P1에서 P5로 갈수록 내려가야 하는데 그런 모양이 없다. 오히려 하위 P5가 +7.3%로 높다. 그래서 롱숏 P1−P5는 연 −8.1%, 유의하지 않다. 모든 분위의 연 수익이 20%대인 건 상승장 베타 때문이고, 그 베타를 빼면 차이가 남지 않는다.");
}

{ // 누적 & 노출
  const s = pres.addSlide();
  header(s, "04 · 누적 수익률과 팩터 노출", "다섯 분위가 같은 상승장을 함께 탔을 뿐이다");
  fig(s, "quantile_cumret_main.png", M, 1.55, 7.6, 4.3, 1440, 800);
  sideCards(s, 8.55, 1.7, [["−0.38", "LS의 S&P500 베타 (t = −5.8)\n하위 분위가 미국 자산 롱에 쏠려 있다", K.red],
    ["+0.12 · +0.07", "LS의 KOSPI · 금 베타", K.ink], ["γ ≈ 0", "Treynor-Mazuy: 시장 타이밍 실력도 없음", K.ink]], 1.22);
  statRow(s, [["−16.7%", "왕복 비용 0.1% 반영 α (t = −1.90)", K.red], ["−25.3%", "왕복 비용 0.2% 반영 α (t = −2.88)", K.red], ["+3.4%", "분위 무시, 전체 콜 따라 하기 α (t = 0.62)", K.ink]], 5.95, 24);
  s.addNotes("누적 수익률을 보면 다섯 분위가 거의 같이 움직인다. 롱숏의 S&P500 베타가 −0.38로 크게 음수인데, 하위 분위가 미국 자산 롱에 몰려 있어서다. 3팩터 알파는 이 노출을 뺀 값이다. 거래비용을 넣으면 롱숏은 유의하게 손해다. 분위를 무시하고 모든 콜을 따라 해도 알파는 유의하지 않다.");
}

{ // 역인과
  const s = pres.addSlide();
  header(s, "04 · 역인과 통제", "유튜버는 추세를 따라가지만, 그것이 결론을 바꾸지는 않는다");
  const lw = 5.0;
  card(s, M, 1.8, lw, 4.1);
  txt(s, "66.6%", { x: M, y: 2.1, w: lw, h: 0.9, fontSize: 54, bold: true, color: K.red, align: "center", valign: "middle" });
  txt(s, "직전 20일 상승 뒤에 나온 up 콜 비율", { x: M + 0.3, y: 3.05, w: lw - 0.6, h: 0.4, fontSize: 14, color: K.body, align: "center" });
  txt(s, "vs 같은 자산 평소 59.1%", { x: M + 0.3, y: 3.5, w: lw - 0.6, h: 0.4, fontSize: 16, bold: true, color: K.sub, align: "center" });
  txt(s, "down 콜도 54.0% vs 평소 43.7%\n콜 직전 20일 방향 부호 수익률 평균 +6.6%", { x: M + 0.3, y: 4.3, w: lw - 0.6, h: 0.8, fontSize: 13, color: K.sub, align: "center" });
  const x = M + lw + 0.4, cw = W - M - x;
  txt(s, "콜 단위 이벤트 타임 회귀 (진입일·화자 이중 군집, 포지션 16,331)", { x, y: 1.8, w: cw, h: 0.35, fontSize: 14, bold: true, color: K.ink });
  const c = (t, o) => ({ text: t, options: Object.assign({ align: "center" }, o || {}) });
  const hh = (t) => ({ text: t, options: { bold: true, color: K.white, fill: { color: K.ink }, align: "center" } });
  const rows = [[hh("종속변수"), hh("점수 계수"), hh("+ pre20 통제 후"), hh("pre20 계수")],
    [c("초과수익률 (%)"), c("−0.226 (t=−1.86)"), c("−0.238 (t=−2.00)"), c("+0.016 (t=0.90)", { bold: true })],
    [c("적중 e"), c("−0.017 (t=−2.36)"), c("−0.017 (t=−2.34)"), c("−0.000 (t=−0.75)", { bold: true })],
    [c("Q1−Q5 더미"), c("−0.384 (t=−0.97)"), c("−0.365 (t=−0.96)"), c("+0.017 (t=0.78)")]];
  table(s, rows, { x, y: 2.25, w: cw, fontSize: 12, rowH: 0.48 });
  bullets(s, ["직전 수익률(pre20)은 이후 수익률을 예측하지 못하고, 넣어도 점수 계수가 그대로다",
    "점수 계수의 약한 음(−)은 보유 3일에서 사라지고 분위 더미로는 유의하지 않다 → 주장하지 않음 (화자 군집 39개라 t도 낙관적)"], { x, y: 4.35, w: cw, h: 1.6, fontSize: 13, paraSpaceAfter: 6 });
  takeaway(s, "추세 추종 때문에 실력이 가려지거나 만들어진 것은 아니다", 6.25);
  s.addNotes("유튜버가 이미 오른 걸 보고 '오른다'고 말하는 역인과 문제를 확인했다. 실제로 up 콜의 2/3가 직전 20일 상승 뒤에 나온다. 하지만 직전 수익률은 이후 수익률을 예측하지 못하고, 회귀에 넣어도 결과가 그대로다. 점수 계수가 약하게 음수로 나오지만 설정을 바꾸면 사라지고, 화자 군집이 39개뿐이라 t도 과대일 수 있어 주장하지 않는다.");
}

{ // 강건성 forest
  const s = pres.addSlide();
  header(s, "04 · 강건성 (1) 14개 설정", "어떤 설정에서도 비용 전 롱숏 α는 0과 구분되지 않는다");
  fig(s, "robustness_forest.png", M, 1.55, 7.9, 5.6, 1520, 1120);
  const x = 8.85, cw = W - M - x;
  const groups = [["보유 기간", "3일 · 5일 (메인 7일)"], ["점수·분위", "3분위 · k = 5, 20"], ["형성 창", "12개월 롤링 · 고정 분할 2회"], ["콜 정의", "c* ≥ 7 · 10.25 · 없음"], ["거래비용", "왕복 0.1% · 0.2%"]];
  card(s, x, 1.75, cw, 3.35);
  groups.forEach(([g, d], i) => {
    txt(s, g, { x: x + 0.3, y: 1.95 + i * 0.6, w: 1.3, h: 0.5, fontSize: 13, bold: true, color: K.ink, valign: "middle" });
    txt(s, d, { x: x + 1.6, y: 1.95 + i * 0.6, w: cw - 1.9, h: 0.5, fontSize: 13, color: K.body, valign: "middle" });
  });
  bullets(s, ["가장 극단인 c* ≥ 7도 −15.2% (p = 0.10), 방향은 음(−)", "확신도가 높은 콜만 써도 나아지지 않는다 → 추출 오류가 실력을 가린 것이 아니다", "비용을 넣으면 더 깎일 뿐"], { x, y: 5.3, w: cw, h: 1.7, fontSize: 13, paraSpaceAfter: 6 });
  s.addNotes("보유 기간, 분위 수, shrinkage, 점수 형성 창, 콜 정의, 거래비용까지 14개 설정을 다 돌렸다. 신뢰구간이 모두 0을 지난다. 특히 LLM 확신도가 높은 콜만 남겨도 실력이 드러나지 않아서, 추출 오류 때문에 실력이 묻힌 것도 아니다.");
}

{ // 강건성 분위
  const s = pres.addSlide();
  header(s, "04 · 강건성 (2) 설정별 분위 α", "어느 설정에서도 상위 분위가 하위보다 높지 않다");
  fig(s, "quantile_alpha_robust.png", M, 1.55, 8.6, 5.1, 1920, 1120);
  const x = 9.5, cw = W - M - x;
  card(s, x, 1.8, cw, 4.6);
  txt(s, [{ text: "읽는 법", options: { bold: true, fontSize: 16, color: K.ink, breakLine: true, paraSpaceAfter: 8 } },
    { text: "막대 = 분위별 3팩터 α, 선 = 95% CI", options: { bullet: true, breakLine: true } },
    { text: "실력이 있다면 왼쪽(P1)이 가장 높고 오른쪽으로 내려가야 한다", options: { bullet: true, breakLine: true } },
    { text: "어떤 패널에서도 그런 계단 모양이 없다", options: { bullet: true, breakLine: true } },
    { text: "보유 3일의 P3 +16.7% (t = 2.01)는 다중 비교·관심 밖 분위라 해석하지 않음", options: { bullet: true, color: K.mute } }],
    { x: x + 0.3, y: 2.05, w: cw - 0.6, h: 4.2, fontSize: 13, paraSpaceAfter: 8 });
  s.addNotes("설정별 분위 알파 모양. 어느 패널에서도 P1이 가장 높고 P5로 갈수록 내려가는 계단 모양이 없다. 보유 3일의 P3가 t=2로 튀어 보이지만, 여러 패널과 분위를 동시에 보면 하나쯤 나올 수 있는 값이라 해석하지 않는다.");
}

// ═════════ PART 05 ═════════
divider("05", "해석과 결론", "그런데 왜 ‘반대로 하면 꿀’처럼 느낄까");

{ // 시뮬 1
  const s = pres.addSlide();
  header(s, "05 · 역지표는 우연으로도 나온다", "실력이 없는 세계에서도 6개월마다 ‘역지표’가 등장한다");
  fig(s, "inverse_indicator_sim.png", M, 1.55, 8.1, 4.5, 1520, 840);
  sideCards(s, 9.0, 1.7, [["70% vs 83%", "6개월 창에 e ≤ −10%p 화자가 있을 확률\n귀무(실력 없음) vs 실제", K.red],
    ["29%", "실제 최저 화자가 귀무 분포에서 차지하는 평균 위치 — 대체로 범위 안", K.ink], ["8.5 vs 7.7명", "원 적중률 50% 미만 화자 수 (창 평균)\n실제 vs 귀무", K.ink]], 1.35);
  txt(s, "귀무 = 같은 달 포지션끼리 화자 이름만 무작위로 섞은 세계 1,000개 (아무도 실력이 없음) · 창 23개, 창당 화자 평균 35명 (n ≥ 20)", { x: M, y: 6.25, w: CW, h: 0.4, fontSize: 12, color: K.sub });
  txt(s, "※ 초기 창(2024-07~10 시작) 23개 중 5개는 실제 최저 e가 귀무 하위 5% 밖. 창이 겹쳐 독립이 아니고, 귀무가 화자별 자산 구성을 섞어 산포가 작을 수 있다", { x: M, y: 6.65, w: CW, h: 0.4, fontSize: 11, color: K.mute });
  s.addNotes("왜 사람들은 '반대로 하면 꿀'이라고 느낄까. 같은 달 콜들의 화자 이름만 무작위로 섞어 실력이 없는 세계를 1,000번 만들었다. 그 세계에서도 6개월마다 초과 적중 −10%p 이하인 화자가 70% 확률로 나온다. 실제 최저 화자도 대체로 회색 범위 안이다. 다만 초기 몇 개 창은 범위 아래라 솔직히 같이 보고한다.");
}

{ // 시뮬 2
  const s = pres.addSlide();
  header(s, "05 · 찍고 나면 사라진다", "‘역지표’로 찍힌 화자를 다음 6개월 반대로 하면?");
  fig(s, "inverse_followup.png", M, 1.55, 5.2, 4.6, 960, 840);
  const x = 6.15, cw = W - M - x;
  const rows = [[H("창"), H("최저 화자"), H("창 안 e"), H("다음 창 e")],
    ["2024-10 ~ 2025-03", "화자 B", "−0.388", { text: "+0.149", options: { color: K.blue, bold: true } }],
    ["2025-02 ~ 2025-07", "화자 C", "−0.175", { text: "+0.140", options: { color: K.blue, bold: true } }],
    ["2025-09 ~ 2026-02", "화자 I", "−0.220", { text: "+0.054", options: { color: K.blue, bold: true } }],
    ["2026-01 ~ 2026-06", "화자 J", "−0.172", { text: "−0.114", options: { color: K.red, bold: true } }],
    ["2026-02 ~ 2026-07", "화자 D", "−0.165", { text: "−0.197", options: { color: K.red, bold: true } }]];
  table(s, rows, { x, y: 1.7, w: cw, colW: [2.3, 1.4, 1.4, cw - 5.1], fontSize: 12, rowH: 0.42, align: "center" });
  txt(s, "21개 창 중 일부 (화자는 익명)", { x, y: 4.3, w: cw, h: 0.3, fontSize: 11, color: K.mute });
  [["−17.6 → +1.1%p", "찍힌 6개월 vs 다음 6개월 e (평균)", K.red], ["48%", "다음 6개월에도 음수인 비율 — 동전 던지기", K.ink]].forEach(([b, d, c], i) => {
    const hw = (cw - 0.3) / 2, xx = x + i * (hw + 0.3);
    card(s, xx, 4.7, hw, 1.35);
    txt(s, b, { x: xx + 0.2, y: 4.82, w: hw - 0.4, h: 0.6, fontSize: 24, bold: true, color: c, align: "center", valign: "middle" });
    txt(s, d, { x: xx + 0.2, y: 5.45, w: hw - 0.4, h: 0.5, fontSize: 11, color: K.sub, align: "center" });
  });
  takeaway(s, "‘반대로 하기’가 통하려면 다음 창 e가 계속 크게 음수여야 한다 → 평균 회귀로 사라진다", 6.25);
  s.addNotes("그렇게 찍힌 화자를 다음 6개월 반대로 하면 어떻게 되나. 21개 창에서 찍힌 화자의 초과 적중은 평균 −17.6%p였는데, 다음 6개월엔 +1.1%p로 돌아온다. 계속 음수인 비율은 48%, 동전 던지기다. 몇몇 창에서는 이어지기도 했지만 체계적이지 않다. 실명은 쓰지 않는다.");
}

{ // 결론
  const s = pres.addSlide();
  s.background = { color: K.ink };
  s.addImage({ path: path.join(AS, "kicker_icon.png"), x: M, y: 1.3, w: 0.17, h: 0.15 });
  txt(s, "05 · 결론", { x: M + 0.24, y: 1.24, w: 6, h: 0.27, fontSize: 11, bold: true, color: K.red });
  txt(s, "인간지표 가설은 데이터에서 재현되지 않았다", { x: M, y: 1.65, w: CW, h: 0.8, fontSize: 34, bold: true, color: K.white });
  const cw = (CW - 0.6) / 3;
  [["추출은 된다", "LLM은 라벨 없이도 새 영상에서\n비-LLM보다 콜을 잘 뽑는다 (F1 64.7%)"], ["실력은 안 보인다", "초과 적중 ≈ 0, 순위가 이어지지 않고\n따라 하기·반대로 하기 모두 알파 없음"],
    ["역지표는 착시일 수 있다", "우연만으로도 매번 나오고\n찍힌 뒤엔 사라진다"]].forEach(([t, d], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 2.85, cw, 1.75, K.dark2);
    txt(s, t, { x: x + 0.3, y: 3.1, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true, color: i === 2 ? K.red : K.white });
    txt(s, d, { x: x + 0.3, y: 3.65, w: cw - 0.6, h: 0.9, fontSize: 14, color: K.soft });
  });
  txt(s, "“반대로 하면 꿀”이라는 체감은, 반대로 맞았던 콜만 기억에 남는 확증편향·가용성 편향일 수 있다", { x: M, y: 5.05, w: CW, h: 0.6, fontSize: 18, bold: true, color: K.white });
  txt(s, "※ 편향 자체를 측정한 것은 아니며, 위 결과에 대한 해석이다", { x: M, y: 5.65, w: CW, h: 0.35, fontSize: 12, color: "999999" });
  pageNo(s, true);
  s.addNotes("정리하면, 기술적으로 콜 추출은 LLM으로 된다. 하지만 그 콜로 본 유튜버의 실력은 재현되지 않고, 따라 하든 반대로 하든 돈이 되지 않는다. '전반꿀' 같은 체감은, 역지표처럼 보이는 화자가 우연만으로도 나오고 찍힌 뒤엔 이어지지 않는다는 점에서, 반대로 맞았던 콜만 기억에 남는 확증편향·가용성 편향일 수 있다 — 이건 측정이 아니라 해석이다.");
}

{ // 기여
  const s = pres.addSlide();
  header(s, "05 · 기여", "이 프로젝트가 남기는 것");
  const cs = [["방법", "한국어 구어 자막에서 투자 콜을 뽑는 LLM 게이트 + logprob 확신도 파이프라인. 사전 등록한 dev/test로 비-LLM 8종과 비교"],
    ["데이터", "27개월, 경제 유튜브 13,645편에서 콜 28,619건 · 포지션 17,161개. 화자 단위 point-in-time 점수"],
    ["결과", "한국 경제 유튜브에서 실력·역실력 모두 재현되지 않음. 선행 연구(Kakhbod 등)의 ‘역실력자 반대로 하기’ 알파도 나오지 않음"],
    ["해석", "역지표 체감이 우연과 평균 회귀만으로 설명될 수 있음을 시뮬레이션으로 보임"]];
  const hw = (CW - 0.3) / 2, ch = 2.1;
  cs.forEach(([t, d], i) => {
    const x = M + (i % 2) * (hw + 0.3), y = 1.85 + Math.floor(i / 2) * (ch + 0.3);
    card(s, x, y, hw, ch);
    txt(s, t, { x: x + 0.3, y: y + 0.25, w: hw - 0.6, h: 0.45, fontSize: 19, bold: true, color: i < 2 ? K.blue : K.red });
    txt(s, d, { x: x + 0.3, y: y + 0.8, w: hw - 0.6, h: 1.2, fontSize: 14, color: K.body });
  });
  s.addNotes("기여를 네 가지로 정리하면 방법, 데이터, 결과, 해석이다. 특히 귀무 결과를 여러 설정으로 확인했고, 역지표 체감이 어디서 올 수 있는지 시뮬레이션으로 보였다.");
}

{ // 한계
  const s = pres.addSlide();
  header(s, "05 · 한계", "결과를 읽을 때 같이 봐야 할 것");
  const lim = [["검정력", "화자 39명이라 분위 몇 명만 바뀌어도 숫자가 크게 움직인다 (화자 배정 수정 전후 H3 순열 p 0.11 → 0.37)"],
    ["짧은 표본", "2024-07 ~ 2026-10, 대체로 상승장. 12개월 롤링이 누적과 달라지는 기간은 약 15개월"],
    ["추출 오류", "정밀도 61%. 무작위 오류는 실력을 0 쪽으로 희석 → 보수적 편향. c*를 올려도 결론 같음"],
    ["test 격차는 상한", "LLM 셋 모두 test에서 올라 test가 쉬웠을 수 있음. gpt-5-mini 비교는 사후 분석"],
    ["자막·화자", "자동 자막 ASR 노이즈, 화자표 수작업 배정. 결과 없는 2쌍 제외"],
    ["진입 시점", "업로드 시각이 없어 날짜 기준으로 보수적 진입 → 당일 반응은 놓쳤을 수 있다"]];
  const cw = (CW - 0.3) / 2, ch = 1.45;
  lim.forEach(([t, d], i) => {
    const x = M + (i % 2) * (cw + 0.3), y = 1.75 + Math.floor(i / 2) * (ch + 0.25);
    card(s, x, y, cw, ch);
    txt(s, t, { x: x + 0.3, y: y + 0.22, w: cw - 0.6, h: 0.38, fontSize: 16, bold: true, color: K.ink });
    txt(s, d, { x: x + 0.3, y: y + 0.66, w: cw - 0.6, h: 0.7, fontSize: 13, color: K.body });
  });
  s.addNotes("한계. 가장 큰 건 화자 수가 39명이라는 것 — 그래서 '효과가 없다'보다 '이 표본으로는 구분되지 않는다'로 말한다. 표본 기간이 짧고 상승장이었다. 추출 오류는 결론을 0 쪽으로 미는 방향이라 보수적이다. 업로드 시각이 없어 Engelberg가 본 것 같은 당일 반응은 잡지 못했을 수 있다.");
}

{ // Q&A
  const s = pres.addSlide();
  s.background = { color: K.ink };
  txt(s, "감사합니다", { x: M, y: 2.7, w: CW, h: 1.0, fontSize: 48, bold: true, color: K.white });
  txt(s, "Q & A", { x: M, y: 3.7, w: CW, h: 0.6, fontSize: 24, bold: true, color: K.red });
  txt(s, "Team 5 · 이상재, 정선호", { x: M, y: 4.6, w: CW, h: 0.4, fontSize: 14, color: K.soft });
  pageNo(s, true);
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote", OUT, "slides:", num));
