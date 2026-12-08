"""§6.3 수신자 번호 생성·검증."""
import random
from itertools import combinations, permutations

from .crypto import bits_to_str, payload_for

RECIPIENTS = ["USER-A", "USER-B", "USER-C"]
SIMPLE = {"SIMPLE-1": 1, "SIMPLE-2": 2, "SIMPLE-3": 3}


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def frameproof_2(payloads):
    """어느 두 수신자가 같은 값을 갖는 위치들 중, 세 번째 수신자 값이 다른 위치가 최소 1개."""
    out = []
    for i, j in combinations(payloads, 2):
        for k in payloads:
            if k in (i, j):
                continue
            pi, pj, pk = payloads[i], payloads[j], payloads[k]
            ok = any(pi[t] == pj[t] and pk[t] != pi[t] for t in range(len(pi)))
            out.append((i, j, k, ok))
    return out


def master_dist(payloads, master_bits_by_config):
    """{(구성, 수신자): 원문(MASTER) 판독 비트열과의 거리(확정 비트 기준), 확정 비트 수}."""
    out = {}
    for cfg, bits in master_bits_by_config.items():
        known = [t for t, c in enumerate(bits) if c != "?"]
        for r, p in payloads.items():
            out[(cfg, r)] = (sum(int(bits[t]) != p[t] for t in known), len(known))
    return out


def master_conflict(payloads, master_bits_by_config, min_master_dist=1):
    """원문 판독 비트열과 거리 < min_master_dist 인 수신자가 있으면 True (v1 = 1, v2 = 4)."""
    return any(d < min_master_dist for d, k in master_dist(payloads, master_bits_by_config).values() if k)


def generate(seed, master_bits_by_config, n=3, min_dist=5, min_master_dist=1):
    rng = random.Random(seed)
    tries = 0
    while True:
        tries += 1
        ids = rng.sample(range(1, 256), n)
        pl = {name: payload_for(i) for name, i in zip(RECIPIENTS[:n], ids)}
        if any(sum(p) == 0 for p in pl.values()):
            continue
        if min(hamming(a, b) for a, b in combinations(pl.values(), 2)) < min_dist:
            continue
        if not all(ok for *_, ok in frameproof_2(pl)):
            continue
        if master_conflict(pl, master_bits_by_config, min_master_dist):
            continue
        return dict(zip(RECIPIENTS[:n], ids)), pl, tries


def simple_codebook():
    return dict(SIMPLE), {k: payload_for(v, with_crc=False) for k, v in SIMPLE.items()}


def report(ids, pl, tries, master_bits_by_config, min_master_dist=1):
    lines = ["# 수신자 번호 검증 (codebook_check)", "", f"seed 2026, 시도 {tries}회 만에 조건 1~4 충족", "",
             "| 수신자 | 번호 | 페이로드(번호8+CRC4) |", "|---|---|---|"]
    for r in ids:
        lines.append(f"| {r} | {ids[r]} | {bits_to_str(pl[r][:8])} {bits_to_str(pl[r][8:])} |")
    lines += ["", "## 조건", "1. 페이로드가 모두 0이 아님: " + str(all(sum(p) for p in pl.values()))]
    d = {f"{a}-{b}": hamming(pl[a], pl[b]) for a, b in combinations(pl, 2)}
    lines.append(f"2. 쌍별 해밍 거리 ≥ 5: {d}")
    fp = frameproof_2(pl)
    lines.append("3. 2인 공모 누명 방지: " + ", ".join(f"{i}+{j}→{k}:{'OK' if ok else '실패'}" for i, j, k, ok in fp))
    lines.append(f"4. 원문(MASTER)을 정답 주석으로 판독한 비트열과 거리 ≥ {min_master_dist} (모든 구성, 확정 비트 기준): "
                 + str(not master_conflict(pl, master_bits_by_config, min_master_dist)))
    md = master_dist(pl, master_bits_by_config)
    for c, b in master_bits_by_config.items():
        lines.append(f"   - {c}: MASTER 판독 비트 `{b}` → " + ", ".join(f"{r} 거리 {md[(c, r)][0]}/{md[(c, r)][1]}" for r in pl))
    sids, spl = simple_codebook()
    lines += ["", "## 비교용 단순 번호 (검사 비트 없음, 뒤 4비트는 0으로 채움)", "",
              "| 수신자 | 번호 | 페이로드 |", "|---|---|---|"]
    for r in sids:
        lines.append(f"| {r} | {sids[r]} | {bits_to_str(spl[r])} |")
    lines.append("2인 공모 누명 방지: " + ", ".join(
        f"{i}+{j}→{k}:{'OK' if ok else '실패(누명 가능)'}" for i, j, k, ok in frameproof_2(spl)))
    return "\n".join(lines) + "\n"
