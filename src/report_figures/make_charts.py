import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fm.fontManager.addfont(REG)
fm.fontManager.addfont(BLD)
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 7,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.6,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "axes.labelcolor": "#222222",
    "axes.unicode_minus": False,
})
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTE, GRID = "#222222", "#666666", "#e6e6e6"


def clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# (그림 3) 필터별 시험 정밀도 -- report_numbers §3·4·5
def filt(path):
    rows = [  # name, precision, lo, hi, approvals
        ("F0 필터 없음", 0.307, 0.250, 0.359, "88/88"),
        ("F1 단일 채점 규칙", 0.540, 0.407, 0.703, "50/88"),
        ("F2 엄격한 손 규칙", 1.000, 1.000, 1.000, "13/88"),
        ("F5 학습 필터(전체)", 0.750, 0.535, 0.969, "36/88"),
        ("F5 LLM 특징만", 0.857, 0.654, 1.000, "28/88"),
        ("F5 규칙 특징만", 0.895, 0.750, 1.000, "19/88"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.05), dpi=600)
    n = len(rows)
    for i, (nm, p, lo, hi, ap) in enumerate(rows):
        y = n - 1 - i
        main = nm.startswith("F5 학습")
        c = S2 if main else S1
        ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="round")
        ax.plot(p, y, "o", ms=5, color=c, mec="white", mew=0.8, zorder=3)
        ax.text(1.06, y, ap, va="center", ha="left", fontsize=6.5, color=INK,
                fontweight="bold" if main else "normal")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    for t in ax.get_yticklabels():
        if t.get_text().startswith("F5 학습"):
            t.set_fontweight("bold")
    ax.axvline(0.90, color="#999999", lw=0.8, ls=(0, (3, 2)))
    ax.text(0.89, n - 0.35, "목표 0.90", ha="right", va="bottom", fontsize=6, color=MUTE)
    ax.text(1.06, n - 0.35, "승인 수", ha="left", va="bottom", fontsize=6, color=MUTE)
    ax.set_xlim(0.2, 1.04)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlabel("정밀도 (승인한 변형 중 자연스럽다고 판정된 비율)")
    clean(ax, "x")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


# (그림 4) 용량과 자연스러움의 맞교환 -- report_numbers §6, §10(Claude 라벨 기준 표)
def tradeoff(path):
    pts = [  # name, effective bits, awkward share of changed sentences
        ("C0 필터 없음", 37.0, 53.1, (-6, 0)),
        ("C1a 단일 채점", 32.0, 27.5, (-4, 6)),
        ("C1 학습 필터", 30.0, 13.2, (6, -1)),
        ("C1b 엄격 규칙", 20.7, 0.0, (4, 4)),
        ("C3 2순서", 16.0, 25.9, (4, 3)),
        ("C4 운반 60%", 12.3, 11.8, (4, 4)),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=600)
    for nm, x, y, off in pts:
        main = nm.startswith("C1 학습")
        ax.plot(x, y, "o", ms=6 if main else 5, color=S2 if main else S1,
                mec="white", mew=0.8, zorder=3)
        ha = "right" if off[0] < 0 else "left"
        ax.annotate(nm, (x, y), xytext=off, textcoords="offset points", ha=ha,
                    va="center", fontsize=6.3, color=INK,
                    fontweight="bold" if main else "normal")
    ax.set_xlim(8, 41)
    ax.set_ylim(-5, 60)
    ax.set_xlabel("사본당 유효 비트 (평균, 수신자 3명)")
    ax.set_ylabel("바뀐 문장 중 어색 판정 비율 (%)")
    clean(ax, "both")
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


# (그림 6) 문서 길이별 정답 일치율 -- report_numbers §14-2 (수신자 100명, 삭제 0)
def length(path):
    N = [22, 50, 100, 200]
    series = [
        ("12비트·정답 주석", [53.2, 84.3, 95.9, 97.0], S1, "-", "o"),
        ("12비트·조사 규칙", [35.4, 65.8, 89.9, 96.5], S1, (0, (3, 1.6)), "s"),
        ("16비트·정답 주석", [35.5, 70.4, 94.5, 99.7], S2, "-", "o"),
        ("16비트·조사 규칙", [24.3, 49.4, 82.0, 96.9], S2, (0, (3, 1.6)), "s"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.25), dpi=600)
    xs = range(len(N))
    for nm, ys, c, ls, mk in series:
        ax.plot(xs, ys, ls=ls, color=c, lw=1.3, marker=mk, ms=3.6,
                mec="white", mew=0.6, label=nm)
    ax.axhline(90, color="#999999", lw=0.8, ls=(0, (3, 2)))
    ax.text(-0.15, 91.5, "90%", fontsize=6, color=MUTE)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{n}문장" for n in N])
    ax.set_ylim(0, 102)
    ax.set_ylabel("정답 일치율 (%)")
    ax.legend(loc="lower right", fontsize=6, frameon=False, handlelength=2.4)
    clean(ax, "y")
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    filt("results/v2/figs/figR3_filter_precision.png")
    tradeoff("results/v2/figs/figR4_tradeoff.png")
    length("results/v2/figs/figR5_length.png")
