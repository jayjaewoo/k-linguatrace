"""v2 사후 분석(결과 확인 뒤 추가, 사전 고정 아님 — design_notes 19). LLM 호출 없음.
  kl.py post_capacity sim     페이로드 길이·문서 길이별 정답/오인 일치 시뮬레이션 → results/v2/post/sim_payload.csv
  kl.py post_capacity three   3순서(SAO·ASO·SOA) 용량 표(Claude 라벨 기준) → results/v2/post/three_order_capacity.csv
  kl.py post_capacity all     둘 다 + post_summary.md

sim 모델(측정값만 사용):
- 문장 풀 = 시험 문서 22문장(정답 주석 블록). 문서 길이 N은 풀에서 복원 추출, 문장마다 키 해시 값을 새로 뽑는다
  (같은 문장이 두 번 나와도 위치는 독립 — 다른 문장인 것처럼 취급하는 단순화).
- 임베딩: 동결된 F5-all 승인(filter_decisions.csv)과 v2 대체 순서 규칙(embed.embed_doc과 같은 규칙).
- 판독: gold = 쓴 순서 그대로, rule = 그 순서로 렌더링한 문장을 실제 조사 규칙 판독기로 읽은 결과(결정적).
- 슬롯: 페이로드 길이 L에 대해 h % L (2비트 문장은 이웃 슬롯), 슬롯 다수결, 동점 '?'.
- 레지스트리: L비트 무작위 부호어 R개(정답 수신자 포함). 판정 = v2 규칙(거리 0 유일 + 확정 비트 ≥ 8).
- 보정: N=22 실제 문서·실제 키·v2 번호 체계(번호 8 + CRC-4)로 돌린 값을 sim100.csv 실측과 나란히 둔다."""
import json
import math
import random
import sys
from collections import Counter, defaultdict

import numpy as np

from . import parse_rule
from .common import (RESULTS, load_config, load_doc, log, moving_roles, order_of, pattern_of, read_csv, render,
                     write_csv)
from .crypto import alphabet_for, hval, nbits_of, payload_for, symbol_table
from .decode import read_order
from .embed import load_approval, sym_bits

POST = RESULTS / "post"
INF = float("inf")
SEED = 20261208
MIN_KNOWN = 8
NS = (22, 50, 100, 200)
LS = (12, 16, 24, 32)
RS = (100, 1000)
DELS = (0, 2, 4, 8)  # 22문장 기준 삭제 문장 수 → 비율로 환산
TRIALS = 1000


# ---------- 문장 풀 ----------
def build_pool(filter_name="F5-all"):
    doc = load_doc()
    appr = load_approval()[filter_name]
    pool = []
    for s in doc["sentences"]:
        b = s["blocks"]
        pat, orig = pattern_of(b), order_of(b)
        orders = alphabet_for(pat, moving_roles(b), "K4") if pat in ("P3", "P2") else None
        item = {"id": s["id"], "orig": orig, "orders": orders, "text": " ".join(t for _, t in b)}
        if orders:
            item["ok"] = {o: (o == orig) or appr.get((s["id"], o), (False, -INF))[0] for o in orders}
            item["score"] = {o: (INF if o == orig else appr.get((s["id"], o), (False, -INF))[1]) for o in orders}
            item["rule_read"] = {}
            for o in orders:
                _, rd = read_order(parse_rule.parse(render(b, o)))
                item["rule_read"][o] = rd
        pool.append(item)
    return pool


def choose(item, table, need):
    """v2 대체 순서 규칙: 목표 승인 → 목표, 아니면 필요한 비트를 하나라도 맞추는 승인 순서 중 점수 최고, 없으면 원문."""
    nb = len(need)
    target = table[int("".join(map(str, need)), 2)]
    if item["ok"][target]:
        return target
    def wrong(o):
        return sum(g != n for g, n in zip(sym_bits(table.index(o), nb), need))
    cands = [o for o in table if item["ok"][o] and wrong(o) < nb]
    return max(cands, key=lambda o: item["score"][o]) if cands else item["orig"]


def read_doc(sents, L, parser):
    """sents: [(item, h, chosen)] → 복원 비트열(문자열, '?' 포함)."""
    votes = [[0, 0] for _ in range(L)]
    for item, h, chosen in sents:
        if not item["orders"]:
            continue
        rd = chosen if parser == "gold" else item["rule_read"][chosen]
        table = symbol_table(h, item["orders"])
        if rd not in table:
            continue
        nb = nbits_of(item["orders"])
        s0 = h % L
        sl = [s0] if nb == 1 else [s0, (s0 + 1) % L]
        for b, k in zip(sym_bits(table.index(rd), nb), sl):
            votes[k][b] += 1
    return "".join("?" if z == o else ("1" if o > z else "0") for z, o in votes)


def embed(items_h, payload, L):
    out, err = [], 0
    for item, h in items_h:
        if not item["orders"]:
            out.append((item, h, item["orig"]))
            continue
        table = symbol_table(h, item["orders"])
        nb = nbits_of(item["orders"])
        s0 = h % L
        sl = [s0] if nb == 1 else [s0, (s0 + 1) % L]
        need = [payload[k] for k in sl]
        ch = choose(item, table, need)
        got = sym_bits(table.index(ch), nb) if ch in table else None
        err += nb if got is None else sum(g != n for g, n in zip(got, need))
        out.append((item, h, ch))
    return out, err


def judge(decoded, reg, src=0):
    """reg: np.array (R, L), 정답 = 행 src. v2 규칙. 반환 '정답'/'오인'/'보류'/'없음', 확정 비트 수."""
    known = [i for i, c in enumerate(decoded) if c != "?"]
    if not known:
        return "없음", 0
    d = np.array([int(decoded[i]) for i in known])
    dist = (reg[:, known] != d).sum(axis=1)
    m = dist.min()
    who = np.flatnonzero(dist == m)
    if m != 0 or len(who) != 1:
        return "없음", len(known)
    if len(known) < MIN_KNOWN:
        return "보류", len(known)
    return ("정답" if who[0] == src else "오인"), len(known)


def cp_upper(k, n, a=0.05):
    """오인 비율의 단측 상한(Clopper–Pearson 근사, 이분법)."""
    if n == 0:
        return float("nan")
    if k == n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > a else (lo, p)
    return hi


# ---------- 1. 시뮬레이션 ----------
def sim():
    POST.mkdir(parents=True, exist_ok=True)
    pool = build_pool()
    rng = random.Random(SEED)
    nprng = np.random.default_rng(SEED)
    counts = defaultdict(Counter)
    known_sum = defaultdict(int)
    err_sum = defaultdict(int)
    bits_sum = defaultdict(int)
    for N in NS:
        for L in LS:
            for t in range(TRIALS):
                regs = {R: nprng.integers(0, 2, size=(R, L)) for R in RS}
                payload = list(regs[max(RS)][0])
                for R in RS:  # 정답 수신자는 두 레지스트리에서 같은 부호어
                    regs[R][0] = payload
                items = [pool[rng.randrange(len(pool))] for _ in range(N)]
                items_h = [(it, rng.getrandbits(64)) for it in items]
                sents, err = embed(items_h, payload, L)
                nbits = sum(nbits_of(it["orders"]) for it, _ in items_h if it["orders"])
                for dl in DELS:
                    nd = round(dl / 22 * N)
                    keep = sorted(rng.sample(range(N), N - nd)) if nd else range(N)
                    ss = [sents[i] for i in keep]
                    for parser in ("gold", "rule"):
                        dec = read_doc(ss, L, parser)
                        for R in RS:
                            res, kn = judge(dec, regs[R])
                            key = (N, L, R, dl, parser)
                            counts[key][res] += 1
                            known_sum[key] += kn
                            err_sum[key] += err
                            bits_sum[key] += nbits
        log(f"[post sim] N={N} 끝")
    rows = []
    for key, c in sorted(counts.items()):
        N, L, R, dl, parser = key
        n = sum(c.values())
        rows.append({"N": N, "L": L, "R": R, "deleted_of22": dl, "parser": parser, "trials": n,
                     "correct": c["정답"], "wrong": c["오인"], "withheld": c["보류"], "none": c["없음"],
                     "correct_rate": round(c["정답"] / n, 4), "wrong_rate": round(c["오인"] / n, 4),
                     "wrong_upper95": round(cp_upper(c["오인"], n), 4),
                     "mean_known_bits": round(known_sum[key] / n, 2),
                     "mean_embed_error_bits": round(err_sum[key] / n, 2),
                     "mean_carried_bits": round(bits_sum[key] / n, 1)})
    write_csv(POST / "sim_payload.csv", rows)
    log(f"sim_payload.csv {len(rows)}행")
    calibrate(pool)


def calibrate(pool):
    """N=22 실제 문서·실제 키·v2 번호 체계(번호 8+CRC-4, 1~255 중 100명)로 같은 엔진 → sim100.csv와 비교."""
    cfg = load_config()
    key = cfg["key"]
    items_h = [(it, hval(key, it["text"])) for it in pool]
    rng = random.Random(cfg["seed"] + 100)
    ids = rng.sample(range(1, 256), 100)
    reg = np.array([payload_for(v) for v in ids])
    c = defaultdict(Counter)
    for src in range(100):
        sents, _ = embed(items_h, list(reg[src]), 12)
        trials = [("C", sents)] + [(f"D3-{d}", [sents[i] for i in sorted(rng.sample(range(22), 22 - d))])
                                   for d in (2, 4, 6, 8) for _ in range(3)]
        for cond, ss in trials:
            for parser in ("gold", "rule"):
                res, _ = judge(read_doc(ss, 12, parser), reg, src)
                c[(parser, cond)][res] += 1
    real = defaultdict(Counter)
    for r in read_csv(RESULTS / "sim100.csv"):
        res = "정답" if r["correct_v2"] == "True" else "오인" if r["wrong_v2"] == "True" else \
            "보류" if r["decision_v2"] == "판정 보류" else "없음"
        real[(r["parser"], r["condition"])][res] += 1
    rows = []
    for k in sorted(c):
        n, m = sum(c[k].values()), sum(real[k].values())
        rows.append({"parser": k[0], "condition": k[1], "trials": n,
                     "model_correct": c[k]["정답"], "model_wrong": c[k]["오인"], "model_withheld": c[k]["보류"],
                     "real_trials": m, "real_correct": real[k]["정답"], "real_wrong": real[k]["오인"],
                     "real_withheld": real[k]["보류"]})
    write_csv(POST / "sim_calibration.csv", rows)
    log("sim_calibration.csv 저장")


# ---------- 2. 3순서 용량 ----------
def three():
    POST.mkdir(parents=True, exist_ok=True)
    lab = {(r["sentence_id"], r["order"]): r["label"] == "True" for r in read_csv(RESULTS.parent.parent / "data" / "labels" / "labels_final.csv")}
    appr = load_approval()["F5-all"]
    orders = read_csv(RESULTS / "orders.csv")
    by = defaultdict(list)
    for r in orders:
        by[(r["set"], r["sentence_id"])].append(r)
    A3, A4 = ["SAO", "ASO", "SOA"], ["SAO", "ASO", "SOA", "OSA"]
    rows = []
    for (st, sid), rs in sorted(by.items()):
        pat = rs[0]["pattern"]
        orig = next(r["order"] for r in rs if r["is_original"] == "True")
        if pat == "P3":
            alph3, alph4 = A3, A4
        elif pat == "P2":
            alph3 = alph4 = [r["order"] for r in rs]
        else:
            rows.append({"set": st, "sentence_id": sid, "pattern": pat, "orig": orig})
            continue
        nat = lambda o: o == orig or lab.get((sid, o), False)
        ok = lambda o: o == orig or appr.get((sid, o), (False, 0))[0]
        n3 = [o for o in alph3 if nat(o)]
        n4 = [o for o in alph4 if nat(o)]
        f3 = [o for o in alph3 if ok(o)] if st == "test" else []
        row = {"set": st, "sentence_id": sid, "pattern": pat, "orig": orig,
               "alphabet3": " ".join(alph3), "natural3": " ".join(n3), "n_nat3": len(n3),
               "bits3_int": int(math.floor(math.log2(len(n3)))) if n3 else 0,
               "bits3_log2": round(math.log2(len(n3)), 3) if n3 else 0,
               "n_nat4": len(n4), "bits4_int": int(math.floor(math.log2(len(n4)))) if n4 else 0,
               "k4_all_natural": len(n4) == len(alph4),
               "k4_nominal_bits": nbits_of(alph4) if len(alph4) in (2, 4) else "",
               "n_f5_3": len(f3) if st == "test" else "",
               "bits3_f5_int": (int(math.floor(math.log2(len(f3)))) if f3 else 0) if st == "test" else ""}
        rows.append(row)
    write_csv(POST / "three_order_capacity.csv", rows)
    log(f"three_order_capacity.csv {len(rows)}행")


# ---------- 요약 ----------
def summary():
    L_ = ["# v2 사후 분석 (LLM 없음, 결과 확인 뒤 추가 — 사전 고정 아님)", "",
          "> 근거: results/v2/post/sim_payload.csv, sim_calibration.csv, three_order_capacity.csv (src/post_capacity.py, 시드 고정).",
          "> 측정값만 사용: 동결된 F5-all 승인, v2 대체 순서 규칙, 조사 규칙 판독기의 실제 판독, v2 판정 규칙(확정 비트 ≥ 8). 시험 문서 22문장을 다시 쓴다.", ""]
    cal = read_csv(POST / "sim_calibration.csv")
    L_ += ["## 1. 모델 보정 (N=22 실제 문서·실제 키·v2 번호 체계, 수신자 100명)", "",
           "| 판독기 | 조건 | 시행 | 모델 정답 | 모델 오인 | 모델 보류 | 실측 시행 | 실측 정답 | 실측 오인 | 실측 보류 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cal:
        L_.append(f"| {r['parser']} | {r['condition']} | {r['trials']} | {r['model_correct']} | {r['model_wrong']} | "
                  f"{r['model_withheld']} | {r['real_trials']} | {r['real_correct']} | {r['real_wrong']} | {r['real_withheld']} |")
    L_ += ["- 정답 주석은 같은 난수 순서를 써서 실측과 같은 값이 나온다. 조사 규칙은 문장을 하나씩 렌더링해 판독하므로 실측(문서 전체를 문장으로 나눠 판독)과 조건별로 조금 다르다.",
           "- 아래 2절의 N=22는 문장을 복원 추출하고 키를 매번 새로 뽑으므로 실제 문서보다 낮게 나온다. 실제 키에서는 12슬롯이 모두 2문장 이상에 덮였지만, "
           "무작위 키에서는 평균 2.0개 슬롯이 1문장 이하(0.46개는 0문장)로 덮인다(시행 2,000회).", ""]
    rows = read_csv(POST / "sim_payload.csv")
    get = {(int(r["N"]), int(r["L"]), int(r["R"]), int(r["deleted_of22"]), r["parser"]): r for r in rows}
    for R in RS:
        for parser in ("gold", "rule"):
            L_ += [f"## 2. 정답 일치 / 오인 일치 (수신자 {R}명, {'정답 주석' if parser == 'gold' else '조사 규칙'} 판독, 시행 {TRIALS}회)", "",
                   "> 칸 = 정답 일치율 / 오인 일치율. 삭제는 22문장 기준 0·2·4·8문장을 같은 비율로 환산."
                   + (" L=12에서는 부호어 4,096개 중 1,000개를 무작위로 뽑으므로 정답 수신자와 같은 부호어를 가진 다른 수신자가 있을 확률이 "
                      "1−(4095/4096)^999 ≈ 21.6%이고, 그 경우 '판정 불가'라 정답 일치 상한이 약 78%이다." if R == 1000 else ""), "",
                   "| L(비트) | N(문장) | 사본당 운반 비트 | 임베딩 오류 비트 | 삭제 0 | 삭제 2/22 | 삭제 4/22 | 삭제 8/22 |",
                   "|---|---|---|---|---|---|---|---|"]
            for Lb in LS:
                for N in NS:
                    c = [get[(N, Lb, R, d, parser)] for d in DELS]
                    cells = [f"{100 * float(x['correct_rate']):.1f}% / {100 * float(x['wrong_rate']):.1f}%" for x in c]
                    L_.append(f"| {Lb} | {N} | {c[0]['mean_carried_bits']} | {c[0]['mean_embed_error_bits']} | " + " | ".join(cells) + " |")
            L_.append("")
    L_ += ["## 3. 목표(오인 ≤ 0.1%, 정답 일치 ≥ 90%)를 만족하는 최소 조건", "",
           "> 오인 ≤ 0.1% = 시행 1,000회 중 오인 1회 이하(점추정). 95% 상한은 sim_payload.csv의 wrong_upper95.", "",
           "| 수신자 | 판독기 | 삭제 | 만족하는 (L, 최소 N) |", "|---|---|---|---|"]
    for R in RS:
        for parser in ("gold", "rule"):
            for d in DELS:
                ok = []
                for Lb in LS:
                    ns = [N for N in NS if float(get[(N, Lb, R, d, parser)]["wrong_rate"]) <= 0.001
                          and float(get[(N, Lb, R, d, parser)]["correct_rate"]) >= 0.90]
                    if ns:
                        ok.append(f"L={Lb}: N≥{min(ns)}")
                L_.append(f"| {R} | {parser} | {d}/22 | {', '.join(ok) if ok else '없음(N≤200 안에서)'} |")
    L_.append("")
    th = [r for r in read_csv(POST / "three_order_capacity.csv") if r.get("alphabet3")]
    L_ += ["## 4. 3순서(SAO·ASO·SOA) 용량 — Claude 라벨 기준 자연스러운 순서만 쓸 때", "",
           "> 자연스러운 순서 = Claude 최종 양성 또는 원문. 정수 비트 = floor(log2(순서 수)), 이론값 = log2. P2 문장은 2순서.", "",
           "| 묶음 | 운반 가능 문장 | 자연 순서 수 분포(1/2/3/4) | 문장당 정수 비트 | 문장당 이론 비트 | 문서 합계(정수/이론) | K4 4순서 모두 자연 | K4 명목 비트 합 | F5-all 기준 3순서 정수 비트 합 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for st in ("test", "train"):
        g = [r for r in th if r["set"] == st]
        dist = Counter(int(r["n_nat3"]) for r in g)
        bi = sum(int(r["bits3_int"]) for r in g)
        bl = sum(float(r["bits3_log2"]) for r in g)
        k4all = sum(r["k4_all_natural"] == "True" for r in g)
        k4nom = sum(int(r["k4_nominal_bits"] or 0) for r in g)
        f5 = sum(int(r["bits3_f5_int"]) for r in g) if st == "test" else "–"
        L_.append(f"| {'시험 문서' if st == 'test' else '학습 문장'} | {len(g)} | {dist[1]}/{dist[2]}/{dist[3]}/{dist[4]} | "
                  f"{bi / len(g):.2f} | {bl / len(g):.2f} | {bi} / {bl:.1f} | {k4all}/{len(g)} | {k4nom} | {f5} |")
    L_.append("")
    (POST / "post_summary.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    log("post_summary.md 저장")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("sim", "all"):
        sim()
    if cmd in ("three", "all"):
        three()
    if cmd in ("summary", "all"):
        summary()
