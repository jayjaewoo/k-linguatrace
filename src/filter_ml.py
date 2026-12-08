"""§7 학습형 어순 필터. 사용: kl.py filter_ml train | eval | figs | all
- numpy L2 로지스틱 회귀(뉴턴법), 결측 = (학습 접힘) 평균, 표준화, leave-one-sentence-out 24겹
- λ ∈ grid 중 CV 로그 손실 최소, 임계값 = CV 정밀도 ≥0.90 최저(불가 시 F0.5 최대)
- 학습 후 results/v2/filters/<이름>.json 동결 → 시험 88개 평가(eval은 동결 파일만 읽음)"""
import hashlib
import json
import random
import sys

import numpy as np

from .common import DATA, RESULTS, load_config, log, read_csv, write_csv

FILT = RESULTS / "filters"
FILT.mkdir(exist_ok=True)
FAM_COLS = ["nat_mean", "nat_sd", "meaning_mean", "notice_rate", "role_any", "pair", "pair_cons"]
RULE_COLS = ["obj_before_subj", "subj_last", "adv_first", "kendall", "moved_len", "topic_obj", "has_prefix",
             "orig_is_canonical", "n_blocks"]
ORDERS = ["SAO", "ASO", "SOA", "OSA", "OAS", "AOS"]


def load():
    feats = read_csv(RESULTS / "features.csv")
    meta = json.loads((RESULTS / "features_meta.json").read_text(encoding="utf-8"))
    lab = {(r["sentence_id"], r["order"]): r for r in read_csv(DATA / "labels" / "labels_final.csv")}
    for r in feats:
        r["y"] = int(lab[(r["sentence_id"], r["order"])]["label"] == "True")
    return feats, meta


def fam_cols(f):
    return [f"{f}_{c}" for c in FAM_COLS] + [f"{f}_missing"]


def filter_specs(meta):
    fams = meta["families"]
    rr = ["rerank"] if meta["rerank"] else []
    llm = lambda fs: sum((fam_cols(f) for f in fs), [])
    specs = {"F5-all": llm(fams) + rr + RULE_COLS}
    for f in ("Q", "K", "G"):
        if f in fams:
            specs[f"F5-no{f}"] = llm([x for x in fams if x != f]) + rr + RULE_COLS
    specs["F5-LLM"] = llm(fams) + rr
    specs["F5-rule"] = list(RULE_COLS)
    for f in fams:
        specs[f"F5-{f}only"] = llm([f])
    return {k: v for k, v in specs.items() if v}  # 특징이 없는 필터(계열 없음)는 뺀다


def matrix(rows, cols):
    X = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = r.get(c, "")
            if v not in ("", None):
                X[i, j] = float(v)
    return X


def prep_fit(X):
    mean = np.nanmean(X, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    Xf = np.where(np.isnan(X), mean, X)
    sd = Xf.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return mean, sd


def prep(X, mean, sd):
    return (np.where(np.isnan(X), mean, X) - mean) / sd


def fit_lr(Z, y, lam, iters=100):
    """목적 = Σ 로그손실 + λ/2·‖w‖² (절편 제외). 뉴턴법."""
    n, d = Z.shape
    A = np.hstack([np.ones((n, 1)), Z])
    w = np.zeros(d + 1)
    R = lam * np.eye(d + 1)
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + R @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(Z, w):
    return 1 / (1 + np.exp(-(w[0] + Z @ w[1:])))


def logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def prf(y, approve):
    tp = int(np.sum(approve & (y == 1)))
    na = int(np.sum(approve))
    npos = int(np.sum(y == 1))
    prec = tp / na if na else float("nan")
    rec = tp / npos if npos else float("nan")
    b2 = 0.25
    f05 = (1 + b2) * prec * rec / (b2 * prec + rec) if na and tp else 0.0
    return {"approved": na, "tp": tp, "precision": prec, "recall": rec, "f05": f05}


def roc_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def pr_auc(y, s):
    """평균 정밀도(AP)."""
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec * ys) / max(1, ys.sum()))


def choose_threshold(y, p, min_prec=0.90):
    cands = np.unique(p)
    ok = [t for t in cands if prf(y, p >= t)["approved"] and prf(y, p >= t)["precision"] >= min_prec]
    if ok:
        return float(min(ok)), "cv_precision>=0.90"
    best = max(cands, key=lambda t: prf(y, p >= t)["f05"])
    return float(best), "max_F0.5 (precision 0.90 불가)"


def cv_oof(X, y, groups, lam):
    oof = np.zeros(len(y))
    for g in sorted(set(groups)):
        te = np.array([x == g for x in groups])
        mean, sd = prep_fit(X[~te])
        w = fit_lr(prep(X[~te], mean, sd), y[~te], lam)
        oof[te] = predict(prep(X[te], mean, sd), w)
    return oof


def train():
    cfg = load_config()["filter_model"]
    feats, meta = load()
    tr = [r for r in feats if r["set"] == "train"]
    y = np.array([r["y"] for r in tr])
    groups = [r["sentence_id"] for r in tr]
    specs = filter_specs(meta)
    out = {}
    for name, cols in specs.items():
        X = matrix(tr, cols)
        losses = {}
        oofs = {}
        for lam in cfg["lambda_grid"]:
            oofs[lam] = cv_oof(X, y, groups, lam)
            losses[lam] = logloss(y, oofs[lam])
        lam = min(losses, key=lambda k: (losses[k], k))
        oof = oofs[lam]
        thr, rule = choose_threshold(y, oof)
        mean, sd = prep_fit(X)
        w = fit_lr(prep(X, mean, sd), y, lam)
        cvm = prf(y, oof >= thr)
        spec = {"name": name, "features": cols, "lambda": lam, "cv_logloss": losses, "threshold": thr,
                "threshold_rule": rule, "mean": mean.tolist(), "sd": sd.tolist(), "intercept": float(w[0]),
                "coef": w[1:].tolist(), "n_train": len(y), "n_pos": int(y.sum()),
                "cv": {**cvm, "roc_auc": roc_auc(y, oof), "pr_auc": pr_auc(y, oof)},
                "cv_oof": {f"{r['sentence_id']}_{r['order']}": float(p) for r, p in zip(tr, oof)},
                "families": meta["families"], "rerank": meta["rerank"]}
        body = json.dumps(spec, ensure_ascii=False, indent=1)
        (FILT / f"{name}.json").write_text(body, encoding="utf-8")
        out[name] = hashlib.sha256(body.encode()).hexdigest()
        log(f"필터 {name}: 특징 {len(cols)}, λ={lam}, thr={thr:.3f} ({rule}), CV P={cvm['precision']:.3f} "
            f"R={cvm['recall']:.3f} F0.5={cvm['f05']:.3f} AUC={spec['cv']['roc_auc']:.3f}")
    (FILT / "hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def load_filter(name):
    return json.loads((FILT / f"{name}.json").read_text(encoding="utf-8"))


def score_rows(spec, rows):
    X = matrix(rows, spec["features"])
    Z = prep(X, np.array(spec["mean"]), np.array(spec["sd"]))
    return predict(Z, np.array([spec["intercept"]] + spec["coef"]))


def _i(v):
    return int(v) if v not in ("", None) else None


def hand(name, r):
    if name == "F0":
        return True
    if name == "F1":
        n, m, rc = _i(r.get("Q_nat_s1")), _i(r.get("Q_mea_s1")), _i(r.get("Q_rc_s1"))
        return n is not None and m is not None and rc is not None and n >= 4 and m >= 4 and rc == 0
    if name == "F2":
        vals = [(_i(r.get(f"Q_nat_s{j}")), _i(r.get(f"Q_nt_s{j}")), _i(r.get(f"Q_rc_s{j}"))) for j in (1, 2, 3)]
        return all(n == 5 and nt == 0 and rc == 0 for n, nt, rc in vals)
    raise KeyError(name)


def decisions():
    """모든 필터의 변형별 승인 여부(학습·시험) → filter_decisions.csv (embed가 읽음)."""
    feats, meta = load()
    names = [p.stem for p in sorted(FILT.glob("F5-*.json"))]
    specs = {n: load_filter(n) for n in names}
    scores = {n: score_rows(s, feats) for n, s in specs.items()}
    rows = []
    for i, r in enumerate(feats):
        row = {"set": r["set"], "sentence_id": r["sentence_id"], "pattern": r["pattern"], "order": r["order"], "y": r["y"]}
        for h in ("F0", "F1", "F2"):
            row[h] = int(hand(h, r))
        for n in names:
            row[f"{n}_score"] = round(float(scores[n][i]), 6)
            row[n] = int(scores[n][i] >= specs[n]["threshold"])
        rows.append(row)
    write_csv(RESULTS / "filter_decisions.csv", rows)
    return rows, names, specs


def bootstrap(rows, name, B=1000, seed=2026):
    sids = sorted({r["sentence_id"] for r in rows})
    by = {s: [r for r in rows if r["sentence_id"] == s] for s in sids}
    rng = random.Random(seed)
    stats = {"precision": [], "recall": [], "f05": [], "approved": []}
    for _ in range(B):
        sample = [r for s in (rng.choice(sids) for _ in sids) for r in by[s]]
        y = np.array([r["y"] for r in sample])
        a = np.array([r[name] == 1 for r in sample])
        m = prf(y, a)
        for k in stats:
            if not (isinstance(m[k], float) and np.isnan(m[k])):
                stats[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2
            for k, v in stats.items()}


def evaluate():
    rows, names, specs = decisions()
    te = [r for r in rows if r["set"] == "test"]
    tr = [r for r in rows if r["set"] == "train"]
    yt = np.array([r["y"] for r in te])
    ytr = np.array([r["y"] for r in tr])
    out = []
    for n in ["F0", "F1", "F2"] + names:
        a = np.array([r[n] == 1 for r in te])
        m = prf(yt, a)
        ci = bootstrap(te, n)
        row = {"filter": n, "test_n": len(te), "test_pos": int(yt.sum()), **{f"test_{k}": v for k, v in m.items()},
               **{f"test_{k}_ci": f"[{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in ci.items()}}
        if n in specs:
            s = np.array([r[f"{n}_score"] for r in te])
            row.update(test_roc_auc=roc_auc(yt, s), test_pr_auc=pr_auc(yt, s), threshold=specs[n]["threshold"],
                       threshold_rule=specs[n]["threshold_rule"], **{"lambda": specs[n]["lambda"]},
                       n_features=len(specs[n]["features"]),
                       **{f"cv_{k}": v for k, v in specs[n]["cv"].items()})
        else:  # 손 규칙: 학습 세트 결과를 CV 자리에
            mtr = prf(ytr, np.array([r[n] == 1 for r in tr]))
            row.update({f"cv_{k}": v for k, v in mtr.items()})
        for o in ORDERS:
            sub = [r for r in te if r["order"] == o]
            if sub:
                row[f"approve_{o}"] = f"{sum(r[n] for r in sub)}/{len(sub)}"
        out.append(row)
    write_csv(RESULTS / "expA_filter.csv", out)
    summary(out, te, specs)


def _fmt(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))


def summary(out, te, specs):
    labs = read_csv(DATA / "labels" / "labels_final.csv")
    orig_te = [r for r in labs if r["set"] == "test" and r["is_original"] == "True"]
    L = ["# 실험 A: 학습형 어순 필터 (expA_summary.md)", "",
         "> 라벨 = Claude 블라인드 판단(두 실행 모두 양성). 학습 = 학습 문장 24개 변형 112개, 시험 = 시험 문서 변형 88개(학습·조정에 안 씀).",
         "> CV = leave-one-sentence-out 24겹 예측(손 규칙 F0·F1·F2는 학습 없음 → 학습 세트 성능). CI = 시험 문장 단위 부트스트랩 1,000회.", "",
         f"- 시험 변형 88개 중 라벨 양성 {sum(r['y'] for r in te)}개; 원문 기준선(시험 원문 Claude 양성) "
         f"{sum(r['label'] == 'True' for r in orig_te)}/{len(orig_te)}", "",
         "| 필터 | 특징 수 | λ | 임계값 | 시험 승인 | 정밀도 [95% CI] | 재현율 [95% CI] | F0.5 | ROC-AUC | PR-AUC | CV 정밀도 | CV 재현율 | CV F0.5 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['filter']} | {r.get('n_features', '–')} | {r.get('lambda', '–')} | {_fmt(r.get('threshold'))} | "
                 f"{r['test_approved']}/{r['test_n']} | {_fmt(r['test_precision'])} {r['test_precision_ci']} | "
                 f"{_fmt(r['test_recall'])} {r['test_recall_ci']} | {_fmt(r['test_f05'])} | {_fmt(r.get('test_roc_auc'))} | "
                 f"{_fmt(r.get('test_pr_auc'))} | {_fmt(r['cv_precision'])} | {_fmt(r['cv_recall'])} | {_fmt(r['cv_f05'])} |")
    L += ["", "## 순서 유형별 시험 승인 수 (라벨 양성 수)", "",
          "| 필터 | " + " | ".join(ORDERS) + " |", "|---|" + "---|" * len(ORDERS)]
    pos = {o: f"{sum(r['y'] for r in te if r['order'] == o)}/{sum(1 for r in te if r['order'] == o)}" for o in ORDERS}
    L.append("| (라벨 양성) | " + " | ".join(pos[o] for o in ORDERS) + " |")
    for r in out:
        L.append(f"| {r['filter']} | " + " | ".join(r.get(f"approve_{o}", "–") for o in ORDERS) + " |")
    if "F5-all" in specs:
        s = specs["F5-all"]
        L += ["", f"## F5-all 표준화 계수 (λ={s['lambda']}, 절편 {s['intercept']:.3f}, 임계값 {s['threshold']:.3f}, {s['threshold_rule']})", "",
              "| 특징 | 계수 |", "|---|---|"]
        for c, w in sorted(zip(s["features"], s["coef"]), key=lambda t: -abs(t[1])):
            L.append(f"| {c} | {w:+.3f} |")
    (RESULTS / "expA_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("expA_filter.csv, expA_summary.md 저장")


# ---- 그림 (Pillow, 흰 배경·회색·남색·맑은 고딕) ----
def figs():
    from PIL import Image, ImageDraw, ImageFont
    font = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if b else "C:/Windows/Fonts/malgun.ttf", s)
    NAVY, GRAY, LIGHT, INK = (40, 70, 140), (130, 130, 130), (200, 200, 200), (30, 30, 30)
    rows = read_csv(RESULTS / "filter_decisions.csv")
    te = [r for r in rows if r["set"] == "test"]
    y = np.array([int(r["y"]) for r in te])

    def axes(d, box, xlabel, ylabel, title):
        x0, y0, x1, y1 = box
        d.rectangle(box, outline=INK, width=2)
        for t in range(0, 11, 2):
            v = t / 10
            xx = x0 + (x1 - x0) * v
            yy = y1 - (y1 - y0) * v
            d.line([(xx, y1), (xx, y1 + 6)], fill=INK, width=2)
            d.line([(x0 - 6, yy), (x0, yy)], fill=INK, width=2)
            d.line([(x0, yy), (x1, yy)], fill=(235, 235, 235))
            d.text((xx - 12, y1 + 10), f"{v:.1f}", font=font(18), fill=INK)
            d.text((x0 - 48, yy - 12), f"{v:.1f}", font=font(18), fill=INK)
        d.text(((x0 + x1) / 2 - d.textlength(xlabel, font=font(22)) / 2, y1 + 40), xlabel, font=font(22), fill=INK)
        d.text((x0 - 50, y0 - 40), ylabel, font=font(22), fill=INK)
        d.text((x0, 18), title, font=font(26, True), fill=INK)

    # 1) PR 곡선
    W, H = 1100, 820
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    box = (110, 90, 760, 720)
    axes(d, box, "재현율", "정밀도", "시험 문서 정밀도-재현율 (Claude 라벨 기준, 변형 88개)")
    styles = {"F5-all": (NAVY, 4), "F5-LLM": ((90, 140, 210), 3), "F5-rule": (GRAY, 3)}
    leg = []
    for n, (col, wd) in styles.items():
        k = f"{n}_score"
        if k not in te[0]:
            continue
        s = np.array([float(r[k]) for r in te])
        pts = []
        for t in sorted(set(s.tolist()), reverse=True):
            m = prf(y, s >= t)
            pts.append((box[0] + (box[2] - box[0]) * m["recall"], box[3] - (box[3] - box[1]) * m["precision"]))
        d.line(pts, fill=col, width=wd)
        spec = load_filter(n)
        m = prf(y, s >= spec["threshold"])
        if m["approved"]:
            cx, cy = box[0] + (box[2] - box[0]) * m["recall"], box[3] - (box[3] - box[1]) * m["precision"]
            d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=col, width=3)
        leg.append((f"{n} (○ = 동결 임계값)", col, "line"))
    for h, mark in (("F1", "■"), ("F2", "▲")):
        m = prf(y, np.array([int(r[h]) == 1 for r in te]))
        if m["approved"]:
            cx, cy = box[0] + (box[2] - box[0]) * m["recall"], box[3] - (box[3] - box[1]) * m["precision"]
            d.text((cx - 10, cy - 16), mark, font=font(24), fill=INK)
        leg.append((f"{h} 손 규칙 ({mark})", INK, "text"))
    base = y.mean()
    by = box[3] - (box[3] - box[1]) * base
    d.line([(box[0], by), (box[2], by)], fill=LIGHT, width=2)
    leg.append((f"양성 비율 {base:.2f} (무작위 기준)", LIGHT, "line"))
    for i, (t, col, kind) in enumerate(leg):
        yy = 120 + i * 40
        if kind == "line":
            d.line([(790, yy + 14), (840, yy + 14)], fill=col, width=4)
        d.text((850, yy), t, font=font(19), fill=INK)
    im.save(RESULTS / "fig_filter_pr.png")

    # 2) F5-all 계수
    s = load_filter("F5-all")
    items = sorted(zip(s["features"], s["coef"]), key=lambda t: -abs(t[1]))
    W, H = 1100, 120 + 34 * len(items)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((20, 18), f"F5-all 표준화 계수 (λ={s['lambda']})", font=font(26, True), fill=INK)
    cx = 640
    mx = max(abs(w) for _, w in items) or 1
    colors = {"Q": NAVY, "K": (60, 140, 120), "G": (170, 110, 40)}
    for i, (c, w) in enumerate(items):
        yy = 80 + i * 34
        col = colors.get(c.split("_")[0], GRAY if c != "rerank" else (120, 80, 160))
        d.text((20, yy), c, font=font(18), fill=INK)
        x1 = cx + 400 * w / mx
        d.rectangle([min(cx, x1), yy + 4, max(cx, x1), yy + 24], fill=col)
        d.text((max(cx, x1) + 6 if w >= 0 else min(cx, x1) - 70, yy), f"{w:+.2f}", font=font(16), fill=INK)
    d.line([(cx, 70), (cx, H - 20)], fill=INK, width=2)
    im.save(RESULTS / "fig_filter_coef.png")

    # 3) 임계값별 승인율·정밀도·유효 비트(=승인된 K4 순서 기준 log2(문장당 선택지 수) 합 / 시험 문장)
    sc = np.array([float(r["F5-all_score"]) for r in te])
    W, H = 1100, 820
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    box = (110, 90, 860, 720)
    axes(d, box, "임계값 (F5-all 점수)", "비율", "임계값별 승인율·정밀도·사본당 유효 비트 (시험 문서)")
    ts = np.linspace(0.02, 0.98, 49)
    sids = sorted({r["sentence_id"] for r in te})
    cap = []
    for t in ts:
        bits = 0.0
        for sid in sids:
            n = 1 + sum(1 for r, v in zip(te, sc) if r["sentence_id"] == sid and v >= t and r["order"] in ("SAO", "ASO", "SOA", "OSA"))
            bits += np.log2(n) if n >= 2 else 0.0
        cap.append(bits)
    capmax = max(cap) or 1
    lines = {"승인율": [(sc >= t).mean() for t in ts],
             "정밀도": [prf(y, sc >= t)["precision"] if (sc >= t).any() else np.nan for t in ts],
             f"유효 비트 (최대 {capmax:.1f}비트=1.0)": [c / capmax for c in cap]}
    cols = [GRAY, NAVY, (170, 110, 40)]
    for (name, vals), col in zip(lines.items(), cols):
        pts = [(box[0] + (box[2] - box[0]) * t, box[3] - (box[3] - box[1]) * v) for t, v in zip(ts, vals) if not np.isnan(v)]
        d.line(pts, fill=col, width=4)
    thr = s["threshold"]
    tx = box[0] + (box[2] - box[0]) * thr
    d.line([(tx, box[1]), (tx, box[3])], fill=LIGHT, width=2)
    d.text((tx + 4, box[1] + 4), f"동결 {thr:.2f}", font=font(18), fill=INK)
    for i, ((name, _), col) in enumerate(zip(lines.items(), cols)):
        d.line([(880, 134 + i * 40), (920, 134 + i * 40)], fill=col, width=4)
        d.text((925, 120 + i * 40), name, font=font(17), fill=INK)
    im.save(RESULTS / "fig_capacity_tradeoff.png")
    log("그림 3개 저장")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("train", "all"):
        train()
    if cmd in ("eval", "all"):
        evaluate()
    if cmd in ("figs", "all"):
        figs()


if __name__ == "__main__":
    main()
