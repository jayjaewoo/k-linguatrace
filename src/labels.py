"""§5 Claude 하위 에이전트 블라인드 라벨.
  kl.py labels prepare   → data/labels/items_runN.json(정답 대응, 에이전트에 주지 않음) + prompt_runN_batchNN.txt
  kl.py labels finalize  → data/labels/labels_final.csv, results/v2/labels_summary.md
배치: 같은 원문 문장이 한 배치에 한 번만 나오게 7배치(<=50)로 나눈다(블라인드 강화, config_v2.json label.batching_note)."""
import json
import random
import sys
from collections import defaultdict

from .common import DATA, RESULTS, load_config, log, parse_json, read_csv, write_csv

LAB = DATA / "labels"
LAB.mkdir(parents=True, exist_ok=True)
N_BATCH = 7
N_REPEAT = 20

INSTR = """아래는 가상의 사내 보안 지침에서 뽑은 한국어 문장들입니다. 문장마다 독립적으로 판단하세요.
파일을 읽거나 도구를 쓰지 말고, 이 메시지의 목록만 보고 답하세요.

각 문장에 대해:
- natural: 사내 보안 지침에 실린 문장으로서 자연스러운 정도 (1=매우 어색, 5=전혀 어색하지 않음)
- edited: 누군가 이 문장의 어순을 일부러 바꾼 것처럼 보이면 "y", 아니면 "n"

JSON 배열로만 답하세요. 형식: [{"n": <번호>, "natural": <1-5>, "edited": "<y|n>"}, ...]
"""


def item_list():
    rows = read_csv(RESULTS / "orders.csv")
    items = [{"item": f"{r['sentence_id']}_{r['order']}", "sentence_id": r["sentence_id"], "order": r["order"],
              "set": r["set"], "is_original": r["is_original"] == "True", "text": r["text"]} for r in rows]
    return items


def prepare():
    cfg = load_config()
    items = item_list()
    assert len(items) == 246
    rep_rng = random.Random(cfg["seed"])
    sids_all = sorted({it["sentence_id"] for it in items})
    rep_sids = rep_rng.sample(sids_all, N_REPEAT)  # 반복은 문장당 최대 1개(한 문장 7문항 이하 → 7배치에 한 번씩)
    repeats = [rep_rng.choice([i for i, it in enumerate(items) if it["sentence_id"] == sid]) for sid in rep_sids]
    for run, seed in enumerate(cfg["label"]["seeds"], 1):
        rng = random.Random(seed)
        pool = [dict(it, repeat=False) for it in items] + [dict(items[i], repeat=True) for i in repeats]
        by_sent = defaultdict(list)
        for it in pool:
            by_sent[it["sentence_id"]].append(it)
        batches = [[] for _ in range(N_BATCH)]
        sids = list(by_sent)
        rng.shuffle(sids)
        sids.sort(key=lambda k: -len(by_sent[k]))  # 많은 문장부터
        for sid in sids:
            its = by_sent[sid][:]
            rng.shuffle(its)
            assert len(its) <= N_BATCH, sid
            order = sorted(range(N_BATCH), key=lambda b: (len(batches[b]), rng.random()))
            for it, b in zip(its, order[:len(its)]):
                batches[b].append(it)
        out = []
        for b, bt in enumerate(batches, 1):
            rng.shuffle(bt)
            assert len(bt) <= 50 and len({x["sentence_id"] for x in bt}) == len(bt)
            lines = []
            for n, it in enumerate(bt, 1):
                out.append(dict(it, run=run, batch=b, n=n))
                lines.append(f"{n}) {it['text']}")
            (LAB / f"prompt_run{run}_batch{b:02d}.txt").write_text(INSTR + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        (LAB / f"items_run{run}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"라벨 준비 run{run}: {len(out)}문항, 배치 크기 {[len(b) for b in batches]}")


def load_run(run):
    items = json.loads((LAB / f"items_run{run}.json").read_text(encoding="utf-8"))
    got, fails = {}, []
    for b in range(1, N_BATCH + 1):
        path = LAB / f"claude_run{run}_batch{b:02d}.json"
        if not path.exists():
            fails.append((b, "없음"))
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))["response"]
        try:
            arr = raw if isinstance(raw, list) else parse_json(raw, expect=list)
        except ValueError:
            fails.append((b, "파싱 실패"))
            continue
        for a in arr:
            got[(b, int(a["n"]))] = (int(a["natural"]), str(a["edited"]).strip().lower())
    rows = []
    for it in items:
        v = got.get((it["batch"], it["n"]))
        rows.append(dict(it, natural=v[0] if v else None, edited=v[1] if v else None,
                         positive=(v[0] >= 4 and v[1] == "n") if v else None))
    return rows, fails


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def finalize():
    r1, f1 = load_run(1)
    r2, f2 = load_run(2)
    if f1 or f2:
        log(f"응답 문제: run1 {f1} run2 {f2}")
    main1 = {x["item"]: x for x in r1 if not x["repeat"]}
    main2 = {x["item"]: x for x in r2 if not x["repeat"]}
    rows = []
    for k, a in main1.items():
        b = main2[k]
        ok = a["positive"] is not None and b["positive"] is not None
        rows.append({"item": k, "set": a["set"], "sentence_id": a["sentence_id"], "order": a["order"],
                     "is_original": a["is_original"], "text": a["text"],
                     "nat1": a["natural"], "edit1": a["edited"], "pos1": a["positive"],
                     "nat2": b["natural"], "edit2": b["edited"], "pos2": b["positive"],
                     "label": (a["positive"] and b["positive"]) if ok else None})
    write_csv(LAB / "labels_final.csv", rows)
    both = [r for r in rows if r["pos1"] is not None and r["pos2"] is not None]
    agree = sum(r["pos1"] == r["pos2"] for r in both)
    k = kappa([int(r["pos1"]) for r in both], [int(r["pos2"]) for r in both])
    nd = sum(abs(r["nat1"] - r["nat2"]) <= 1 for r in both)
    L = ["# Claude 블라인드 라벨 요약 (labels_summary.md)", "",
         "> 라벨 = Claude 하위 에이전트의 판단(사람 판단 아님). 양성 = natural>=4 그리고 edited=n, 최종 = 두 실행 모두 양성.", "",
         f"- 문항: 실행당 {len(r1)}개(본 문항 {len(main1)} + 반복 {len(r1) - len(main1)}), 배치 {N_BATCH}개, 응답 문제 run1 {f1 or '없음'}, run2 {f2 or '없음'}",
         f"- 두 실행 양성/음성 일치율 {agree}/{len(both)} = {100 * agree / len(both):.1f}%, Cohen's κ = {k:.3f}",
         f"- natural 차이 ≤1 비율 {nd}/{len(both)} = {100 * nd / len(both):.1f}%"]
    for run, rr in ((1, r1), (2, r2)):
        reps = [x for x in rr if x["repeat"]]
        base = {x["item"]: x for x in rr if not x["repeat"]}
        same = [x for x in reps if x["positive"] is not None and base[x["item"]]["positive"] is not None]
        eq = sum(x["positive"] == base[x["item"]]["positive"] for x in same)
        eqn = sum(x["natural"] == base[x["item"]]["natural"] for x in same)
        L.append(f"- run{run} 반복 {len(same)}문항 실행 내 일치: 양성 판정 {eq}/{len(same)}, natural 완전 일치 {eqn}/{len(same)}")
    for st in ("train", "test"):
        orig = [r for r in rows if r["set"] == st and r["is_original"] and r["label"] is not None]
        var = [r for r in rows if r["set"] == st and not r["is_original"] and r["label"] is not None]
        po = sum(r["label"] for r in orig)
        pv = sum(r["label"] for r in var)
        L.append(f"- {st}: 원문 양성 {po}/{len(orig)} = {100 * po / max(1, len(orig)):.1f}% (원문 기준선), "
                 f"변형 양성 {pv}/{len(var)}, 음성 {len(var) - pv}/{len(var)}")
        if st == "train" and (pv < 15 or len(var) - pv < 15):
            L.append("  - **주의: 학습 변형의 양성 또는 음성이 15개 미만 → 학습 불안정 가능(정의는 바꾸지 않고 진행)**")
    L += ["", "| 세트 | 순서 | 변형 수 | 최종 양성 | 양성률 |", "|---|---|---|---|---|"]
    for st in ("train", "test"):
        for o in ("SAO", "ASO", "SOA", "OSA", "OAS", "AOS"):
            rs = [r for r in rows if r["set"] == st and r["order"] == o and not r["is_original"] and r["label"] is not None]
            if rs:
                p = sum(r["label"] for r in rs)
                L.append(f"| {st} | {o} | {len(rs)} | {p} | {100 * p / len(rs):.1f}% |")
    meta = LAB / "claude_meta.json"
    if meta.exists():
        L += ["", "- 메타: " + meta.read_text(encoding="utf-8").replace("\n", " ")[:400]]
    (RESULTS / "labels_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("labels_summary.md 저장")


if __name__ == "__main__":
    {"prepare": prepare, "finalize": finalize}[sys.argv[1]]()
