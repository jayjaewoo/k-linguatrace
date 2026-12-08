"""§7.1 조사 규칙 판독기 (일부러 단순하게. 문장별로 맞춰 고치지 않음)."""
import re

CONJ = {"그러나", "또한", "따라서", "한편", "다만"}
AX_END = ("에는", "에서는", "때는")
S_END = ("은", "는", "이", "가", "도", "만")
O_END = ("을", "를")
A_END = ("에서", "에게", "까지", "부터", "마다", "별로", "시에", "없이", "으로", "에", "께", "로", "게", "히")
ADVERBS = {"즉시", "매우", "항상", "자주", "반드시", "어제", "오늘"}


def _strip(tok):
    return tok.rstrip(".?!")


def _is_sub(tok):
    t = _strip(tok)
    if t.endswith(("면", "지만", "니", "고")):
        return True
    return t.endswith("서") and not t.endswith("에서")


def _close_role(tok):
    t = tok.rstrip(".?!,")
    if re.fullmatch(r"\d+", t):
        return None
    if t.endswith("의") or t.endswith(("한", "된")):
        return None
    if t in ADVERBS:
        return "A"
    # 조사는 체언 뒤에 붙으므로 어절 전체가 조사 글자 하나뿐이면(예: 관형사 '이') 조사로 보지 않는다.
    for ends, role in ((O_END, "O"), (A_END, "A"), (S_END, "S")):
        if any(t.endswith(e) and len(t) > len(e) for e in ends):
            return role
    return None


def parse(sentence: str):
    toks = sentence.split()
    if not toks:
        return None
    blocks, i, n = [], 0, len(toks)
    while i < n - 1 and (toks[i] in CONJ or toks[i].endswith(",") or toks[i].endswith(AX_END)):
        blocks.append(["AX", toks[i]])
        i += 1
    for j in range(i, n - 1):
        if _is_sub(toks[j]):
            blocks.append(["SUB", " ".join(toks[i:j + 1])])
            i = j + 1
            break
    cur = []
    for j in range(i, n):
        cur.append(toks[j])
        if j == n - 1:
            break
        role = _close_role(toks[j])
        if role:
            blocks.append([role, " ".join(cur)])
            cur = []
    if cur:
        blocks.append(["V", " ".join(cur)])
    return blocks
