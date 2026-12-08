"""보고서 그림: report/fig1_flow.png, report/fig2_encoding.png (Pillow)."""
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, load_config, load_doc, original_text, render
from .crypto import ALPHABET_P3, L, hval, inv, slots_for, symbol_table

REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)
FONT = "C:/Windows/Fonts/malgun.ttf"
FONTB = "C:/Windows/Fonts/malgunbd.ttf"
INK = (30, 30, 30)
LLM_FILL = (222, 235, 252)
LLM_EDGE = (40, 90, 170)
BOX_FILL = (246, 246, 246)
EDGE = (90, 90, 90)


def f(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)


def ctext(d, box, lines, font, fill=INK, gap=6):
    x0, y0, x1, y1 = box
    hs = [d.textbbox((0, 0), t, font=font)[3] - d.textbbox((0, 0), t, font=font)[1] for t in lines]
    total = sum(hs) + gap * (len(lines) - 1)
    y = (y0 + y1) / 2 - total / 2
    for t, h in zip(lines, hs):
        w = d.textlength(t, font=font)
        d.text(((x0 + x1) / 2 - w / 2, y - d.textbbox((0, 0), t, font=font)[1]), t, font=font, fill=fill)
        y += h + gap


def arrow(d, p0, p1, color=EDGE, width=3, head=11):
    d.line([p0, p1], fill=color, width=width)
    import math
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1 = (p1[0] - head * math.cos(ang - 0.45), p1[1] - head * math.sin(ang - 0.45))
    a2 = (p1[0] - head * math.cos(ang + 0.45), p1[1] - head * math.sin(ang + 0.45))
    d.polygon([p1, a1, a2], fill=color)


def fig1():
    W, H = 1600, 560
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    rows = [
        ("배포", [["원문", "(성분 주석)"], ["순서 후보", "생성"], ["로컬 LLM 채점", "(비가시성 필터)"],
                  ["키 해시로", "운반 문장·슬롯"], ["번호 8비트+CRC-4", "→ 문장 순서"], ["수신자별", "사본 배포"]], {2}),
        ("추적", [["유출본", "(촬영·캡처·전사)"], ["문장 분리 +", "불변 키 해시"], ["로컬 LLM 판독", "(또는 조사 규칙)"],
                  ["순서 → 기호", "(키로 섞은 표)"], ["슬롯별", "다수결"], ["레지스트리 대조 /", "CRC 직접 복원"]], {2}),
    ]
    left, bw, gap, bh = 118, 200, 44, 120
    ys = [70, 350]
    for (label, boxes, llm), y in zip(rows, ys):
        d.rounded_rectangle([20, y, 100, y + bh], 14, fill=(60, 60, 60))
        ctext(d, (20, y, 100, y + bh), [label], f(26, True), fill="white")
        for i, lines in enumerate(boxes):
            x = left + i * (bw + gap)
            is_llm = i in llm
            d.rounded_rectangle([x, y, x + bw, y + bh], 14, fill=LLM_FILL if is_llm else BOX_FILL,
                                outline=LLM_EDGE if is_llm else EDGE, width=4 if is_llm else 2)
            ctext(d, (x, y, x + bw, y + bh), lines, f(22, is_llm))
            if i < len(boxes) - 1:
                arrow(d, (x + bw + 4, y + bh / 2), (x + bw + gap - 4, y + bh / 2))
    # 키·레지스트리
    kx0, kx1, ky0, ky1 = left + 3 * (bw + gap) - 10, left + 6 * (bw + gap) - gap + 10, 222, 318
    d.rounded_rectangle([kx0, ky0, kx1, ky1], 12, fill=(255, 248, 225), outline=(170, 120, 20), width=2)
    ctext(d, (kx0, ky0, kx1, ky1), ["비밀 키(별도 보관) · 레지스트리: 수신자 토큰 ↔ 번호만", "원문·후보 목록은 저장하지 않음"], f(20))
    arrow(d, (left + 5 * (bw + gap) + bw / 2, ys[0] + bh), (left + 5 * (bw + gap) + bw / 2, ky0), color=(170, 120, 20))
    arrow(d, (left + 5 * (bw + gap) + bw / 2, ky1), (left + 5 * (bw + gap) + bw / 2, ys[1]), color=(170, 120, 20))
    d.text((left, H - 48), "파란 상자 = PC 안에서 실행되는 로컬 LLM (문서 내용이 외부로 나가지 않음)", font=f(20), fill=LLM_EDGE)
    im = im.crop((10, 55, 1560, H - 15))
    im.save(REPORT / "fig1_flow.png", dpi=(200, 200))


def fig2():
    """2단 본문의 한 칸(약 8.7cm)에 넣을 크기: 폭 950px, 글자 28px 이상."""
    cfg = load_config()
    s = next(x for x in load_doc()["sentences"] if x["id"] == "B01")
    key = cfg["key"]
    h = hval(key, original_text(s))
    table = symbol_table(h, ALPHABET_P3["K4"])
    sl = slots_for(h, 2)
    mv = {r: t for r, t in s["blocks"] if r in ("S", "A", "O")}
    W, H = 950, 700
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((10, 8), "① B01의 네 순서 → 기호 (V '검토한다.'는 끝)", font=f(30, True), fill=INK)
    y = 62
    for o in ALPHABET_P3["K4"]:
        sym = table.index(o)
        d.rounded_rectangle([10, y, 100, y + 50], 9, fill=(60, 60, 60))
        ctext(d, (10, y, 100, y + 50), [o], f(28, True), fill="white")
        d.text((114, y + 8), " ".join(mv[c] for c in o), font=f(28), fill=INK)
        arrow(d, (712, y + 25), (762, y + 25))
        d.rounded_rectangle([768, y, 940, y + 50], 9, fill=LLM_FILL, outline=LLM_EDGE, width=2)
        ctext(d, (768, y, 940, y + 50), [f"기호 {sym:02b}"], f(28, True))
        y += 62
    d.text((630, y), "표는 키와 h로 섞임", font=f(26), fill=LLM_EDGE)
    y += 52
    d.text((10, y), "② 키 기반 동기화 (원문 없이 위치 찾기)", font=f(30, True), fill=INK)
    y += 52
    steps = ["불변 키 = 문장 글자 정렬 (어순·띄어쓰기 무관)",
             "h = HMAC-SHA256(키, 불변 키)의 앞 8바이트",
             f"슬롯 = h mod {L} = {sl[0]}, 다음 슬롯 {sl[1]} → 2비트 기록",
             "12슬롯 = 번호 8비트 + CRC-4, 여러 문장이 다수결"]
    for t in steps:
        d.rounded_rectangle([10, y, 940, y + 52], 9, fill=BOX_FILL, outline=EDGE, width=2)
        d.text((26, y + 9), t, font=f(28), fill=INK)
        y += 64
    im = im.crop((0, 0, W, y + 4))
    im.save(REPORT / "fig2_encoding.png", dpi=(200, 200))
    return h, table, sl

if __name__ == "__main__":
    fig1()
    print(fig2())
