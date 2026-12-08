import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager as fm

REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fr = fm.FontProperties(fname=REG)
fb = fm.FontProperties(fname=BLD)

NAVY = "#3A5A8C"
BLUEF = "#E8EEF8"
GRAYF = "#EFEFEF"
INK = "#1A1A1A"
MUTE = "#555555"


def canvas(w, h):
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill="white", edge=INK, lw=3.0, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=26",
                       fc=fill, ec=edge, lw=lw, ls=(0, (6, 4)) if dashed else "-")
    ax.add_patch(p)


def text(ax, x, y, s, size=30, bold=False, color=INK, ha="center", va="center"):
    ax.text(x, y, s, fontproperties=fb if bold else fr, fontsize=size / 2.5,
            color=color, ha=ha, va=va, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=INK, lw=3.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.9,head_width=0.45",
                                color=color, lw=lw, shrinkA=0, shrinkB=0))


# ---------- (그림 1) 기본 아이디어 ----------
def concept(path):
    W, H = 2000, 1280
    fig, ax = canvas(W, H)
    text(ax, 30, 40, "원문 문장 (성분 블록으로 나눔)", 40, color=MUTE, ha="left")
    box(ax, 30, 80, 1940, 180, fill=GRAYF)
    blocks = [("관리자는", "S"), ("매주 금요일에", "A"), ("접근 권한 목록을", "O"), ("검토한다.", "V")]
    xs = [240, 640, 1130, 1640]
    for (w_, r), x in zip(blocks, xs):
        text(ax, x, 150, w_, 48, bold=True)
        text(ax, x, 215, r, 36, color=NAVY, bold=True)
    text(ax, 30, 320, "키 K로 문장의 슬롯(비트 위치)과 기호표를 정함  ·  V는 항상 끝", 36, color=MUTE, ha="left")
    arrow(ax, 1795, 262, 1795, 365, color=NAVY)
    rows = [
        ("SAO", "관리자는 매주 금요일에 접근 권한 목록을 검토한다.", "01", True),
        ("ASO", "매주 금요일에 관리자는 접근 권한 목록을 검토한다.", "11", True),
        ("SOA", "관리자는 접근 권한 목록을 매주 금요일에 검토한다.", "00", True),
        ("OSA", "접근 권한 목록을 관리자는 매주 금요일에 검토한다.", "10", False),
    ]
    y0 = 380
    rh = 150
    gap = 26
    for i, (tag, sent, sym, ok) in enumerate(rows):
        y = y0 + i * (rh + gap)
        if ok:
            box(ax, 30, y, 1540, rh, fill=BLUEF, edge=NAVY)
        else:
            box(ax, 30, y, 1540, rh, fill="white", edge="#9A9A9A", dashed=True)
        c = INK if ok else "#8A8A8A"
        text(ax, 120, y + rh / 2, tag, 44, bold=True, color=NAVY if ok else "#8A8A8A")
        text(ax, 880, y + rh / 2, sent, 38, color=c)
        box(ax, 1620, y, 350, rh, fill="white", edge=NAVY if ok else "#9A9A9A", dashed=not ok)
        if ok:
            text(ax, 1795, y + rh / 2, "기호 " + sym, 44, bold=True, color=NAVY)
        else:
            text(ax, 1795, y + rh / 2 - 22, "LLM 필터", 34, color="#8A8A8A")
            text(ax, 1795, y + rh / 2 + 24, "어색 → 제외", 34, bold=True, color="#8A8A8A")
    yb = y0 + 4 * (rh + gap) + 10
    text(ax, 30, yb + 40, "수신자 A의 슬롯 값이 11이면 ASO, 수신자 B가 00이면 SOA 순서로 사본을 만든다.", 36, ha="left")
    text(ax, 30, yb + 100, "(기호표는 문장마다 키로 섞이므로 예시 값이다)", 32, color=MUTE, ha="left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------- (그림 2) 배포·추적 흐름 ----------
def flow(path):
    W, H = 2000, 1770
    fig, ax = canvas(W, H)
    bw, bh = 560, 230
    xs = [40, 720, 1400]
    def row(y, items, fill, edge):
        for x, (t1, t2) in zip(xs, items):
            box(ax, x, y, bw, bh, fill=fill, edge=edge)
            text(ax, x + bw / 2, y + 78, t1, 42, bold=True)
            text(ax, x + bw / 2, y + 160, t2, 34, color=MUTE)
        for i in range(2):
            arrow(ax, xs[i] + bw + 8, y + bh / 2, xs[i + 1] - 10, y + bh / 2, color=edge)

    text(ax, 40, 45, "배포 단계 (발신 조직 내부, 로컬 PC에서 처리)", 40, color=MUTE, ha="left")
    y1, y2 = 95, 405
    row(y1, [("① 수신자 번호", "8비트 번호 + CRC-4"),
             ("② 슬롯·기호 결정", "HMAC(키, 어순 무관 키)"),
             ("③ 어순 후보 생성", "S·A·O 순열, V 고정")], GRAYF, INK)
    # snake connector ③ -> ④ (right to left)
    arrow(ax, xs[2] + bw / 2, y1 + bh + 6, xs[2] + bw / 2, y2 - 10, color=INK)
    for x, (t1, t2) in zip(xs[::-1], [("④ 로컬 LLM 필터", "어색한 순서 제거"),
                                         ("⑤ 사본 생성", "수신자마다 다른 어순"),
                                         ("⑥ 배포·등록", "레지스트리: 토큰↔번호")]):
        box(ax, x, y2, bw, bh, fill=GRAYF, edge=INK)
        text(ax, x + bw / 2, y2 + 78, t1, 42, bold=True)
        text(ax, x + bw / 2, y2 + 160, t2, 34, color=MUTE)
    arrow(ax, xs[2] - 8, y2 + bh / 2, xs[1] + bw + 10, y2 + bh / 2)
    arrow(ax, xs[1] - 8, y2 + bh / 2, xs[0] + bw + 10, y2 + bh / 2)

    yl = 760
    ax.plot([20, 1980], [yl, yl], color=INK, lw=3, ls=(0, (6, 5)))
    text(ax, 360, yl + 60, "유출: 사진 촬영 · 옮겨 적기 · 메신저 붙여넣기", 38, color=NAVY, ha="left")
    arrow(ax, xs[0] + bw / 2, y2 + bh + 6, xs[0] + bw / 2, 1000, color=NAVY)
    text(ax, 40, 960, "", 10)
    text(ax, 360, 940, "추적 단계 (원문 없이 키와 레지스트리만 사용)", 38, color=MUTE, ha="left")

    y3, y4 = 1010, 1320
    for x, (t1, t2) in zip(xs, [("① 유출본 입력", "텍스트만 있으면 됨"),
                                 ("② 성분 판독", "조사 규칙으로 S·A·O"),
                                 ("③ 슬롯별 다수결", "같은 슬롯 문장 합산")]):
        box(ax, x, y3, bw, bh, fill=BLUEF, edge=NAVY)
        text(ax, x + bw / 2, y3 + 78, t1, 42, bold=True)
        text(ax, x + bw / 2, y3 + 160, t2, 34, color=MUTE)
    for i in range(2):
        arrow(ax, xs[i] + bw + 8, y3 + bh / 2, xs[i + 1] - 10, y3 + bh / 2, color=NAVY)
    arrow(ax, xs[2] + bw / 2, y3 + bh + 6, xs[2] + bw / 2, y4 - 10, color=NAVY)
    for x, (t1, t2) in zip(xs[::-1], [("④ CRC 검사", "비트열 무결성 확인"),
                                         ("⑤ 레지스트리 대조", "해밍 거리 계산"),
                                         ("⑥ 판정", "일치·근접·보류·실패")]):
        box(ax, x, y4, bw, bh, fill=BLUEF, edge=NAVY)
        text(ax, x + bw / 2, y4 + 78, t1, 42, bold=True)
        text(ax, x + bw / 2, y4 + 160, t2, 34, color=MUTE)
    arrow(ax, xs[2] - 8, y4 + bh / 2, xs[1] + bw + 10, y4 + bh / 2, color=NAVY)
    arrow(ax, xs[1] - 8, y4 + bh / 2, xs[0] + bw + 10, y4 + bh / 2, color=NAVY)
    text(ax, 40, 1640, "확정 비트가 8개 미만이면 '일치' 대신 '판정 보류'로 둔다.", 36, ha="left")
    text(ax, 40, 1705, "보류·근접은 조사 개시의 참고 자료일 뿐 유출자 확정 근거로 쓰지 않는다.", 36, ha="left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    concept("results/v2/figs/figR1_concept.png")
    flow("results/v2/figs/figR2_service_flow.png")
