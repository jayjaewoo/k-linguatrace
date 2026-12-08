"""v2 통계 그림 (Pillow만 사용, 공용 runtime에 matplotlib 없음) → results/v2/figs/*.png
사용: kl.py figures_v2
모든 값은 results/v2/*.csv·json 과 results/v1/sim100.csv 에서 읽는다(새 계산·LLM 없음).
색: 범주 슬롯 고정 순서(파랑·주황·청록·노랑), 글자는 검정/회색, 격자는 옅은 회색."""
import json
from collections import Counter, defaultdict

from PIL import Image, ImageDraw, ImageFont

from .common import DATA, RESULTS, ROOT, read_csv

OUT = RESULTS / "figs"
S = 2  # 2배 해상도로 그린 뒤 그대로 저장(선명하게)
INK, INK2, GRID, AXIS = (25, 25, 25), (102, 102, 102), (232, 232, 232), (150, 150, 150)
SERIES = [(0x25, 0x7d, 0xe0), (0xf4, 0x72, 0x30), (0x00, 0xb8, 0x94), (0xf2, 0xa6, 0x00)]
REF = (190, 190, 190)


def F(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf", int(size * S))


class Canvas:
    def __init__(self, w, h, title, subtitle=""):
        self.im = Image.new("RGB", (int(w * S), int(h * S)), "white")
        self.d = ImageDraw.Draw(self.im)
        self.text((28, 18), title, 22, True)
        if subtitle:
            self.text((28, 52), subtitle, 14, color=INK2)

    def text(self, xy, t, size=14, bold=False, color=INK, anchor="la"):
        self.d.text((xy[0] * S, xy[1] * S), t, font=F(size, bold), fill=color, anchor=anchor)

    def line(self, pts, color, width=2):
        self.d.line([(x * S, y * S) for x, y in pts], fill=color, width=int(width * S), joint="curve")

    def rect(self, x0, y0, x1, y1, color, r=3):
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=max(0, r * S), fill=color)

    def dot(self, x, y, color, r=5, ring=True):
        if ring:
            self.d.ellipse([(x - r - 2) * S, (y - r - 2) * S, (x + r + 2) * S, (y + r + 2) * S], fill="white")
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=color)

    def legend(self, x, y, items, row=False):
        for i, (name, col) in enumerate(items):
            if row:
                self.rect(x, y + 4, x + 14, y + 18, col, 3)
                self.text((x + 22, y), name, 13)
                x += 22 + self.d.textlength(name, font=F(13)) / S + 28
                continue
            yy = y + i * 24
            self.rect(x, yy + 4, x + 14, yy + 18, col, 3)
            self.text((x + 22, yy), name, 13)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.im.save(OUT / name)
        print("저장", OUT / name)


class Axes:
    """사각 그림 영역: 데이터 → 픽셀."""
    def __init__(self, c, box, xr, yr):
        self.c, self.box, self.xr, self.yr = c, box, xr, yr

    def X(self, v):
        x0, _, x1, _ = self.box
        return x0 + (x1 - x0) * (v - self.xr[0]) / (self.xr[1] - self.xr[0])

    def Y(self, v):
        _, y0, _, y1 = self.box
        return y1 - (y1 - y0) * (v - self.yr[0]) / (self.yr[1] - self.yr[0])

    def ygrid(self, ticks, fmt="{:g}", label=""):
        x0, y0, x1, y1 = self.box
        for t in ticks:
            self.c.line([(x0, self.Y(t)), (x1, self.Y(t))], GRID, 1)
            self.c.text((x0 - 8, self.Y(t)), fmt.format(t), 12, color=INK2, anchor="rm")
        if label:
            self.c.text((x0, y0 - 40), label, 13, color=INK2)

    def xgrid(self, ticks, fmt="{:g}", label=""):
        x0, y0, x1, y1 = self.box
        for t in ticks:
            self.c.line([(self.X(t), y0), (self.X(t), y1)], GRID, 1)
            if fmt:
                self.c.text((self.X(t), y1 + 8), fmt.format(t), 12, color=INK2, anchor="mt")
        if label:
            self.c.text(((x0 + x1) / 2, y1 + 32), label, 13, color=INK2, anchor="mt")

    def baseline(self):
        x0, _, x1, y1 = self.box
        self.c.line([(x0, y1), (x1, y1)], AXIS, 1)


def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


# ---------- 1. 순서 유형별 Claude 양성 비율 ----------
def fig_labels():
    rows = read_csv(DATA / "labels" / "labels_final.csv")
    orders = ["SAO", "ASO", "SOA", "OSA", "OAS", "AOS"]
    n, p = Counter(), Counter()
    for r in rows:
        if r["is_original"] == "True" or r["order"] not in orders:
            continue
        n[r["order"]] += 1
        p[r["order"]] += r["label"] == "True"
    orig = [r for r in rows if r["is_original"] == "True"]
    po = sum(r["label"] == "True" for r in orig)
    c = Canvas(900, 520, "순서 유형별 Claude 양성 비율 (원문이 아닌 변형, 학습+시험)",
               f"양성 = 두 번의 블라인드 판정 모두 자연스러움 ≥4·고친 흔적 없음. 원문 기준선 {po}/{len(orig)} = {100 * po / len(orig):.1f}%")
    ax = Axes(c, (90, 140, 860, 440), (0, len(orders)), (0, 100))
    ax.ygrid(range(0, 101, 20), "{}%", "양성 비율")
    yb = ax.Y(100 * po / len(orig))
    c.line([(90, yb), (860, yb)], REF, 2)
    c.text((858, yb - 4), "원문 기준선", 12, color=INK2, anchor="rb")
    for i, o in enumerate(orders):
        v = 100 * p[o] / n[o] if n[o] else 0
        cx = ax.X(i + 0.5)
        c.rect(cx - 34, ax.Y(0), cx + 34, ax.Y(v) if v else ax.Y(0) - 1, SERIES[0], 4)
        c.text((cx, ax.Y(v) - 6), f"{v:.0f}%", 13, True, anchor="mb")
        c.text((cx, 450), o, 14, True, anchor="mt")
        c.text((cx, 472), f"{p[o]}/{n[o]}", 12, color=INK2, anchor="mt")
    ax.baseline()
    c.save("fig01_labels_by_order.png")


# ---------- 2. 필터별 시험 정밀도(95% CI) ----------
def fig_filter_precision():
    rows = {r["filter"]: r for r in read_csv(RESULTS / "expA_filter.csv")}
    names = [("F0", "F0 필터 없음"), ("F1", "F1 1차 규칙"), ("F2", "F2 엄격한 손 규칙"), ("F5-all", "F5 학습 필터(주)"),
             ("F5-LLM", "F5 LLM 특징만"), ("F5-rule", "F5 규칙 특징만"), ("F5-Qonly", "F5 Q 계열만"),
             ("F5-Gonly", "F5 G 계열만"), ("F5-Konly", "F5 K 계열만"), ("F5-noQ", "F5 Q 제외"),
             ("F5-noK", "F5 K 제외"), ("F5-noG", "F5 G 제외")]
    names = [(k, t) for k, t in names if k in rows]
    h = 190 + 38 * len(names)
    c = Canvas(980, h, "필터별 시험 정밀도와 95% 신뢰구간 (시험 변형 88개, 양성 27개)",
               "점 = 승인한 변형 중 Claude 양성 비율, 선 = 문장 단위 부트스트랩 95% CI. 오른쪽 = 승인 수")
    ax = Axes(c, (250, 110, 820, 110 + 38 * len(names)), (0.2, 1.0), (0, len(names)))
    ax.xgrid([0.2, 0.4, 0.6, 0.8, 1.0], "{:.1f}", "정밀도")
    base = float(rows["F0"]["test_precision"])
    for v, lab in ((base, f"무작위 {base:.2f}"), (0.9, "목표 0.90")):
        c.line([(ax.X(v), 104), (ax.X(v), ax.box[3])], REF, 2)
        c.text((ax.X(v) + 4, 96), lab, 11, color=INK2, anchor="lb")
    for i, (k, t) in enumerate(names):
        r = rows[k]
        y = 110 + 38 * i + 19
        main = k == "F5-all"
        c.text((236, y), t, 13, main, anchor="rm")
        c.text((900, y), f"{r['test_approved']}/88", 13, main, color=INK if main else INK2, anchor="rm")
        if r["test_precision"] in ("", "nan") or int(r["test_approved"]) == 0:
            c.text((ax.X(0.2) + 6, y), "승인 없음", 12, color=INK2, anchor="lm")
            continue
        lo, hi = ci(r["test_precision_ci"])
        col = SERIES[1] if main else SERIES[0]
        c.line([(ax.X(lo), y), (ax.X(hi), y)], col, 3)
        c.dot(ax.X(float(r["test_precision"])), y, col, 6)
    c.save("fig02_filter_precision.png")


# ---------- 3. 구성별 자연스러움 비용 vs 오류 비트 ----------
def fig_tradeoff():
    emb = json.loads((RESULTS / "embed_summary.json").read_text(encoding="utf-8"))
    st = defaultdict(list)
    for r in read_csv(RESULTS / "expE_stats.csv"):
        st[r["config"]].append(float(r["claude_negative_rate_of_changed"]))
    pts = []
    for k, v in emb.items():
        err = sum(x["error_bits"] + x["erased_bits"] for x in v) / len(v)
        neg = 100 * sum(st[k]) / len(st[k])
        pts.append((k, neg, err, v[0]["filter"]))
    c = Canvas(900, 620, "구성별 '어색함'과 '오류 비트'의 맞바꿈 (수신자 3명 평균)",
               "가로 = 바뀐 문장 중 Claude 음성 비율(낮을수록 자연스러움), 세로 = 사본당 오류 비트(낮을수록 추적이 쉬움)")
    ax = Axes(c, (90, 140, 860, 540), (-3, 60), (-1, 18))
    ax.xgrid(range(0, 61, 10), "{}%", "바뀐 문장 중 Claude 음성 비율")
    ax.ygrid(range(0, 19, 3), "{}", "사본당 오류 비트")
    callout = {"C1-Q": (22, 12.5), "C1-K": (22, 11.0), "C1-G": (22, 9.5)}  # 겹치는 점은 옆으로 빼서 지시선
    for k, x, y, f in pts:
        if k in callout:
            lx, ly = callout[k]
            c.line([(ax.X(x), ax.Y(y)), (ax.X(lx) - 4, ax.Y(ly))], AXIS, 1)
    for k, x, y, f in pts:
        main = k == "C1"
        col = SERIES[1] if main else SERIES[0]
        c.dot(ax.X(x), ax.Y(y), col, 7 if main else 6)
        if k in callout:
            lx, ly = callout[k]
            c.text((ax.X(lx), ax.Y(ly)), f"{k} ({f}) {x:.0f}%, {y:.1f}비트", 13, anchor="lm")
        elif main:
            c.text((ax.X(x) + 10, ax.Y(y) + 14), f"{k} ({f}) {x:.0f}%, {y:.1f}비트", 13, True, anchor="lm")
        else:
            c.text((ax.X(x) + 10, ax.Y(y)), f"{k} ({f})", 13, anchor="lm")
    c.save("fig03_tradeoff_configs.png")


# ---------- 4. C1 조건별 정답 일치(판독기별) ----------
def fig_tracking():
    rows = [r for r in read_csv(RESULTS / "expD.csv") if r["config"] == "C1"]
    conds = [("C", "사본 그대로"), ("D1", "띄어쓰기 변경"), ("D2", "문장 섞기"), ("D3-2", "2문장 삭제"),
             ("D3-4", "4문장 삭제"), ("D3-6", "6문장 삭제"), ("D3-8", "8문장 삭제")]
    parsers = [("gold", "정답 주석"), ("rule", "조사 규칙"), ("hybrid", "혼합(규칙+LLM)")]
    cnt = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["parser"], r["condition"])
        cnt[k][1] += 1
        cnt[k][0] += r["correct_v2"] == "True"
    c = Canvas(1000, 560, "주 구성(C1)의 조건별 정답 일치율 (판정 규칙 v2)",
               "정답 일치 = 확정 비트 ≥8에서 유일하게 거리 0인 수신자가 실제 출처. 막대 위 = 일치 문서 / 전체 문서")
    ax = Axes(c, (80, 140, 970, 450), (0, len(conds)), (0, 100))
    ax.ygrid(range(0, 101, 20), "{}%", "정답 일치율")
    bw = 30
    for i, (k, t) in enumerate(conds):
        cx = ax.X(i + 0.5)
        for j, (p, _) in enumerate(parsers):
            a, n = cnt[(p, k)]
            if not n:
                continue
            v = 100 * a / n
            x = cx + (j - 1) * (bw + 2)
            c.rect(x - bw / 2, ax.Y(0), x + bw / 2, ax.Y(v) if a else ax.Y(0) - 1, SERIES[j], 4)
            c.text((x, ax.Y(v) - 4), f"{a}/{n}", 10, color=INK2, anchor="mb")
        c.text((cx, 460), t, 13, anchor="mt")
    ax.baseline()
    c.legend(80, 500, [(t, SERIES[j]) for j, (_, t) in enumerate(parsers)], row=True)
    c.save("fig04_tracking_c1.png")


# ---------- 5. 100명 시뮬레이션: 1차 vs 2차 ----------
def fig_sim_v1v2():
    def agg(path, ok_key, wrong_key):
        d = defaultdict(lambda: [0, 0, 0])
        for r in read_csv(path):
            if r["parser"] != "gold":
                continue
            x = d[r["condition"]]
            x[0] += r[ok_key] == "True"
            x[1] += r[wrong_key] == "True"
            x[2] += 1
        return d
    v1 = agg(ROOT / "results" / "v1" / "sim100.csv", "correct_match", "wrong_match")
    v2 = agg(RESULTS / "sim100.csv", "correct_v2", "wrong_v2")
    conds = [("C", "사본 그대로"), ("D3-2", "2문장 삭제"), ("D3-4", "4문장 삭제"), ("D3-6", "6문장 삭제"), ("D3-8", "8문장 삭제")]
    c = Canvas(1000, 600, "수신자 100명 시뮬레이션: 1차 vs 2차 (정답 주석 판독)",
               "왼쪽 = 정답 일치율, 오른쪽 = 다른 수신자로 잘못 일치(누명)한 비율. 2차는 판정 규칙 v2")
    series = [("1차 실험", v1, SERIES[0]), ("2차 실험", v2, SERIES[1])]
    for panel, (idx, title, ymax, step) in enumerate(((0, "정답 일치율", 100, 20), (1, "오인 일치율", 6, 1))):
        x0 = 80 + panel * 470
        ax = Axes(c, (x0, 120, x0 + 400, 470), (0, len(conds)), (0, ymax))
        ax.ygrid(range(0, ymax + 1, step), "{}%", title)
        for i, (k, t) in enumerate(conds):
            cx = ax.X(i + 0.5)
            for j, (_, d, col) in enumerate(series):
                a, n = d[k][idx], d[k][2]
                v = 100 * a / n if n else 0
                x = cx + (j - 0.5) * 30
                c.rect(x - 14, ax.Y(0), x + 14, ax.Y(v) if a else ax.Y(0) - 1, col, 4)
                c.text((x, ax.Y(v) - 4), f"{v:.0f}" if idx == 0 else f"{v:.1f}", 10, color=INK2, anchor="mb")
            c.text((cx, 480), t, 12, anchor="mt")
        ax.baseline()
    c.legend(80, 530, [(t, col) for t, _, col in series], row=True)
    c.save("fig05_sim100_v1_v2.png")


# ---------- 6. 비가시성 AUC ----------
def fig_stealth():
    rows = [r for r in read_csv(RESULTS / "expE_detect_summary.csv") if r["unit"] == "sentence"]
    name = {"Q": "Qwen3.5-9B", "K": "Kanana-1.5-8B", "G": "Gemma 2 9B"}
    order = {"C0": 0, "C1a": 1, "C1": 2}
    rows.sort(key=lambda r: ("QKG".index(r["detector"]), order.get(r["config"], 3)))
    h = 170 + 30 * len(rows)
    c = Canvas(980, h, "단일 문장 의심도 AUC (한 편씩 제시, 95% CI)",
               "0.5 = 원문과 구별 못 함. 주황 = 필터에서 그 계열을 뺀 독립 대상(주 결과), 파랑 = 참고")
    ax = Axes(c, (300, 120, 900, 120 + 30 * len(rows)), (0.3, 1.0), (0, len(rows)))
    ax.xgrid([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "{:.1f}", "AUC (바뀐 문장 의심도 > 원문 의심도일 확률)")
    c.line([(ax.X(0.5), 114), (ax.X(0.5), ax.box[3])], REF, 2)
    prev = None
    for i, r in enumerate(rows):
        y = 120 + 30 * i + 15
        if prev and prev != r["detector"]:
            c.line([(40, y - 15), (900, y - 15)], GRID, 1)
        prev = r["detector"]
        main = r["role"].startswith("주")
        c.text((286, y), f"{name[r['detector']]} → {r['config']}", 13, main, anchor="rm")
        lo, hi = ci(r["auc_ci"])
        col = SERIES[1] if main else SERIES[0]
        c.line([(ax.X(lo), y), (ax.X(hi), y)], col, 3)
        c.dot(ax.X(float(r["auc"])), y, col, 6)
    c.save("fig06_stealth_auc.png")


# ---------- 7·8. 사후 분석 ----------
def fig_post():
    p = RESULTS / "post" / "sim_payload.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    get = {(int(r["N"]), int(r["L"]), int(r["R"]), int(r["deleted_of22"]), r["parser"]): r for r in rows}
    Ns, Ls = [22, 50, 100, 200], [12, 16, 24, 32]
    xpos = {22: 0, 50: 1, 100: 2, 200: 3}
    c = Canvas(980, 600, "문서 길이별 정답 일치율 (사후 분석, 수신자 100명·정답 주석 판독·삭제 없음)",
               "필터 승인·대체 규칙·판정 규칙은 2차 그대로. 시행 1,000회. L = 페이로드 길이")
    ax = Axes(c, (90, 120, 760, 500), (-0.2, 3.2), (0, 100))
    ax.ygrid(range(0, 101, 20), "{}%", "정답 일치율")
    ax.xgrid([0, 1, 2, 3], "", "")
    for i, n in enumerate(Ns):
        c.text((ax.X(i), 508), f"{n}문장", 13, anchor="mt")
    c.line([(90, ax.Y(90)), (760, ax.Y(90))], REF, 2)
    c.text((96, ax.Y(90) - 4), "90%", 11, color=INK2, anchor="lb")
    ends = []
    for j, L in enumerate(Ls):
        pts = [(ax.X(xpos[n]), ax.Y(100 * float(get[(n, L, 100, 0, "gold")]["correct_rate"]))) for n in Ns]
        c.line(pts, SERIES[j], 2.5)
        for x, y in pts:
            c.dot(x, y, SERIES[j], 4)
    c.legend(790, 140, [(f"L = {L}비트", SERIES[j]) for j, L in enumerate(Ls)])
    c.save("fig07_post_correct_by_length.png")

    c = Canvas(980, 600, "문서 길이별 오인 일치율 (사후 분석, 수신자 100명·삭제 없음, L=12·16비트)",
               "오인 일치 = 다른 수신자로 '일치' 판정. 시행 1,000회라 0.1%는 1회에 해당")
    ax = Axes(c, (90, 120, 760, 500), (-0.2, 3.2), (0, 6))
    ax.ygrid(range(0, 7), "{}%", "오인 일치율")
    ax.xgrid([0, 1, 2, 3], "", "")
    for i, n in enumerate(Ns):
        c.text((ax.X(i), 508), f"{n}문장", 13, anchor="mt")
    ser = [(12, "rule", "L=12, 조사 규칙"), (12, "gold", "L=12, 정답 주석"), (16, "rule", "L=16, 조사 규칙"), (16, "gold", "L=16, 정답 주석")]
    for j, (L, pz, t) in enumerate(ser):
        pts = [(ax.X(xpos[n]), ax.Y(100 * float(get[(n, L, 100, 0, pz)]["wrong_rate"]))) for n in Ns]
        c.line(pts, SERIES[j], 2.5)
        for x, y in pts:
            c.dot(x, y, SERIES[j], 4)
    c.legend(780, 140, [(t, SERIES[j]) for j, (_, _, t) in enumerate(ser)])
    c.save("fig08_post_false_by_length.png")


def fig_capacity():
    p = RESULTS / "post" / "three_order_capacity.csv"
    if not p.exists():
        return
    th = [r for r in read_csv(p) if r["set"] == "test" and r.get("alphabet3")]
    emb = json.loads((RESULTS / "embed_summary.json").read_text(encoding="utf-8"))
    c1 = emb["C1"]
    eff = sum(x["effective_bits"] for x in c1) / len(c1)
    bars = [("K4 4순서 명목 비트(C1)", 37.0), ("C1 유효 비트(오류 제외)", eff),
            ("3순서, F5 승인만", float(sum(int(r["bits3_f5_int"]) for r in th))),
            ("3순서, Claude 자연만(정수)", float(sum(int(r["bits3_int"]) for r in th))),
            ("3순서, Claude 자연만(이론 log2)", sum(float(r["bits3_log2"]) for r in th))]
    c = Canvas(900, 420, "시험 문서(22문장) 한 사본이 담을 수 있는 비트",
               "명목 = 모든 순서를 쓸 때. 3순서 = SAO·ASO·SOA 중 승인되거나 자연스러운 순서만 쓸 때(임베딩 오류 0)")
    ax = Axes(c, (290, 100, 820, 100 + 52 * len(bars)), (0, 40), (0, len(bars)))
    ax.xgrid(range(0, 41, 10), "{}", "비트")
    for i, (t, v) in enumerate(bars):
        y = 100 + 52 * i + 26
        c.text((276, y), t, 13, anchor="rm")
        c.rect(ax.X(0), y - 14, ax.X(v), y + 14, SERIES[0] if i < 2 else SERIES[2], 4)
        c.text((ax.X(v) + 6, y), f"{v:.1f}", 13, True, anchor="lm")
    c.save("fig09_capacity_bits.png")


def main():
    fig_labels()
    fig_filter_precision()
    fig_tradeoff()
    fig_tracking()
    fig_sim_v1v2()
    fig_stealth()
    fig_post()
    fig_capacity()


if __name__ == "__main__":
    main()
