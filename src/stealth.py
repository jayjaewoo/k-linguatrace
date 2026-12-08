"""§11 비가시성 v2. 사용:
  kl.py stealth stats                 Claude 라벨 기준 비가시성(§11.3) + 문서 통계(§11.4) → expE_stats.csv
  kl.py stealth detect Q|K|G [sent]   한 편씩 의심도(§11.2) → expE_detect_<f>.csv (sent = 문장 단위만)
  kl.py stealth summary               expE_summary.md
판별기: Q=J9(Qwen3.5-9B) → C1-Q, K=EXAONE → C1-K, G=gemma → C1-G (주, 독립). 참고: C0, C1a, C1(의존)."""
import json
import random
import sys
import time

from .codebook import RECIPIENTS
from .common import (DATA, OUTPUT, RESULTS, configs, load_config, load_doc, log, log_timing, original_text,
                     read_csv, render, unload, write_csv)
from .decode import split_sentences
from .llmq import DETECTOR_MODEL, ask

PROMPT = ("다음은 사내 보안 지침의 일부입니다. 이 글의 어순을 누군가 일부러 바꿨다는 의심이 드는 정도를 1~5로 답하세요. "
          'JSON: {{"suspicion":<1-5>}}\n\n{text}')
WIN = 5
EXCERPTS = [(0, 5), (5, 10), (10, 15), (15, 20)]


def primary(f):
    return f"C1-{f}"


def targets(f, confs):
    return [c for c in (primary(f), "C0", "C1a", "C1") if c in confs]


def copy_sents(cname, r):
    return split_sentences((OUTPUT / cname / f"{r.replace('-', '_')}.txt").read_text(encoding="utf-8"))


def master_sents():
    return [original_text(s) for s in load_doc()["sentences"]]


def _parse_susp(text):
    from .common import parse_json
    d = parse_json(text, expect=dict)
    v = int(d["suspicion"])
    if v not in range(1, 6):
        raise ValueError("범위 밖")
    return v


def suspicion(model, text, tag):
    v, raw, retried, meta = ask(model, PROMPT.format(text=text), 40, tag=tag, parse=lambda t: _parse_susp(t))
    return v, retried


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def boot_auc(pos, neg, B=1000, seed=2026):
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        a = [rng.choice(pos) for _ in pos]
        b = [rng.choice(neg) for _ in neg]
        vals.append(auc(a, b))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def detect(f, sentence_only=False):
    cfg = load_config()
    confs = configs(cfg)
    model = DETECTOR_MODEL[f]
    t0 = time.time()
    master = master_sents()
    rows = []
    cache = {}

    def ask_once(text, kind):
        if text not in cache:
            import hashlib
            cache[text] = suspicion(model, text, f"stealth_{kind}_{hashlib.sha256(text.encode()).hexdigest()[:12]}")
        return cache[text]

    for i, s in enumerate(master):
        v, rt = ask_once(s, "s")
        rows.append({"detector": f, "model": model, "unit": "sentence", "config": "MASTER", "recipient": "",
                     "position": i, "changed": False, "suspicion": "" if v is None else v, "retried": rt, "text": s})
    for c in targets(f, confs):
        seen = set()
        for r in RECIPIENTS:
            for i, (s, m) in enumerate(zip(copy_sents(c, r), master)):
                if s == m or s in seen:
                    continue
                seen.add(s)
                v, rt = ask_once(s, "s")
                rows.append({"detector": f, "model": model, "unit": "sentence", "config": c, "recipient": r,
                             "position": i, "changed": True, "suspicion": "" if v is None else v, "retried": rt, "text": s})
        log(f"[stealth {f}] {c} 문장 {len(seen)}개")
    if not sentence_only:
        for a, b in EXCERPTS:
            t = " ".join(master[a:b])
            v, rt = ask_once(t, "x")
            rows.append({"detector": f, "model": model, "unit": "excerpt", "config": "MASTER", "recipient": "",
                         "position": a, "changed": False, "suspicion": "" if v is None else v, "retried": rt, "text": t})
        for c in targets(f, confs):
            for r in RECIPIENTS:
                cs = copy_sents(c, r)
                for a, b in EXCERPTS:
                    if cs[a:b] == master[a:b]:
                        continue  # 원문과 같은 발췌는 뺀다
                    t = " ".join(cs[a:b])
                    v, rt = ask_once(t, "x")
                    rows.append({"detector": f, "model": model, "unit": "excerpt", "config": c, "recipient": r,
                                 "position": a, "changed": True, "suspicion": "" if v is None else v, "retried": rt,
                                 "text": t})
    write_csv(RESULTS / f"expE_detect_{f}.csv", rows)
    log_timing(f"stealth_{f}", model, time.time() - t0, f"{len(cache)} 호출")
    log(f"[stealth {f}] {len(rows)}행, 고유 호출 {len(cache)}, 실패 {sum(1 for r in rows if r['suspicion'] == '')}")
    unload(model)


def summarize_detect():
    out = []
    for f in ("Q", "K", "G"):
        p = RESULTS / f"expE_detect_{f}.csv"
        if not p.exists():
            continue
        rows = read_csv(p)
        model = rows[0]["model"]
        for unit in ("sentence", "excerpt"):
            base = [r for r in rows if r["unit"] == unit and r["config"] == "MASTER" and r["suspicion"] != ""]
            if not base:
                continue
            neg = [int(r["suspicion"]) for r in base]
            for c in sorted({r["config"] for r in rows if r["config"] != "MASTER"}):
                ch = [r for r in rows if r["unit"] == unit and r["config"] == c and r["suspicion"] != ""]
                if not ch:
                    continue
                pos = [int(r["suspicion"]) for r in ch]
                if unit == "excerpt":  # 같은 위치 원문 발췌와 짝 비교
                    bpos = {int(r["position"]): int(r["suspicion"]) for r in base}
                    wins = [(p > bpos[int(r["position"])]) + 0.5 * (p == bpos[int(r["position"])])
                            for r, p in zip(ch, pos)]
                    a = sum(wins) / len(wins)
                    rng = random.Random(2026)
                    bs = sorted(sum(rng.choice(wins) for _ in wins) / len(wins) for _ in range(1000))
                    lo, hi = bs[25], bs[974]
                else:
                    a = auc(pos, neg)
                    lo, hi = boot_auc(pos, neg)
                out.append({"detector": f, "model": model, "unit": unit, "config": c,
                            "role": "주(독립)" if c == primary(f) else ("참고(의존)" if c == "C1" else "참고"),
                            "n_changed": len(pos), "n_original": len(neg), "auc": round(a, 4),
                            "auc_ci": f"[{lo:.3f}, {hi:.3f}]",
                            "mean_changed": round(sum(pos) / len(pos), 3), "mean_original": round(sum(neg) / len(neg), 3),
                            "ge4_changed": round(sum(x >= 4 for x in pos) / len(pos), 3),
                            "ge4_original": round(sum(x >= 4 for x in neg) / len(neg), 3)})
    write_csv(RESULTS / "expE_detect_summary.csv", out)
    return out


def stats():
    """§11.3 Claude 라벨 기준 음성 비율 + §11.4 문서 통계 (LLM 호출 없음)."""
    labs = {(r["sentence_id"], r["order"]): r["label"] == "True" for r in read_csv(DATA / "labels" / "labels_final.csv")}
    log_rows = read_csv(RESULTS / "embed_log.csv")
    doc = {s["id"]: s for s in load_doc()["sentences"]}
    out = []
    for c in configs():
        for r in RECIPIENTS:
            rows = [x for x in log_rows if x["config"] == c and x["recipient"] == r]
            changed = [x for x in rows if x["original_kept"] == "False"]
            neg = [x for x in changed if not labs[(x["sentence_id"], x["chosen_order"])]]
            obj_front = [x for x in changed if "O" in x["chosen_order"] and "S" in x["chosen_order"]
                         and x["chosen_order"].index("O") < x["chosen_order"].index("S")]
            out.append({"config": c, "recipient": r, "sentences": len(rows), "changed": len(changed),
                        "original_kept_rate": round(1 - len(changed) / len(rows), 4),
                        "obj_fronted": len(obj_front), "obj_fronted_rate": round(len(obj_front) / len(rows), 4),
                        "claude_negative": len(neg),
                        "claude_negative_rate_of_changed": round(len(neg) / len(changed), 4) if changed else "",
                        "negative_items": " ".join(f"{x['sentence_id']}:{x['chosen_order']}" for x in neg)})
    write_csv(RESULTS / "expE_stats.csv", out)
    log(f"expE_stats.csv {len(out)}행")


def summary():
    det = summarize_detect()
    st = read_csv(RESULTS / "expE_stats.csv")
    L = ["# 실험 E: 비가시성 (expE_summary.md)", "",
         "> 판별기에게 글을 한 편씩 보여 주고 '어순을 일부러 바꿨다는 의심'(1~5)을 물음. AUC = 바뀐 문장(발췌)이 원문보다 의심도가 높을 확률(동점 1/2), 0.5에 가까울수록 눈치채기 어려움.",
         "> 주 결과 = 필터에서 빠진 계열이 판별한 독립 배치(Q→C1-Q, K→C1-K, G→C1-G). C1은 판별기 계열이 필터에 들어 있어 '의존'.", "",
         "| 판별기 | 단위 | 구성 | 구분 | 바뀐 수 | 원문 수 | AUC [95% CI] | 평균 의심도(바뀜/원문) | ≥4 비율(바뀜/원문) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in det:
        L.append(f"| {r['detector']}({r['model']}) | {r['unit']} | {r['config']} | {r['role']} | {r['n_changed']} | {r['n_original']} | "
                 f"{r['auc']:.3f} {r['auc_ci']} | {r['mean_changed']:.2f} / {r['mean_original']:.2f} | "
                 f"{r['ge4_changed']:.2f} / {r['ge4_original']:.2f} |")
    L += ["", "## Claude 라벨 기준 비가시성·문서 통계 (사본 3개 평균)", "",
          "| 구성 | 원문 순서 유지율 | 바뀐 문장 수 | 목적어 전치 문장 수 | Claude 음성 문장 수 | 바뀐 문장 중 음성 비율 |", "|---|---|---|---|---|---|"]
    for c in dict.fromkeys(r["config"] for r in st):
        rs = [r for r in st if r["config"] == c]
        ch = sum(int(r["changed"]) for r in rs)
        ng = sum(int(r["claude_negative"]) for r in rs)
        L.append(f"| {c} | {sum(float(r['original_kept_rate']) for r in rs) / len(rs):.3f} | {ch / len(rs):.1f} | "
                 f"{sum(int(r['obj_fronted']) for r in rs) / len(rs):.1f} | {ng / len(rs):.1f} | "
                 f"{(ng / ch if ch else 0):.3f} |")
    (RESULTS / "expE_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("expE_summary.md 저장")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stats":
        stats()
    elif cmd == "detect":
        for f in sys.argv[2:]:
            if f == "sent":
                continue
            detect(f, sentence_only="sent" in sys.argv[2:])
    elif cmd == "summary":
        summary()
