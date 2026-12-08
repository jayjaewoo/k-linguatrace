"""HMAC 기반 동기화, 기호 표, CRC-4, 알파벳."""
import hashlib
import hmac
import random
import re
import unicodedata

L = 12
ALPHABET_P3 = {"K4": ["SAO", "ASO", "SOA", "OSA"], "K2": ["SAO", "ASO"]}


def inv(text: str) -> str:
    """공백·마침표·쉼표를 지우고 글자를 정렬. 어순·띄어쓰기와 무관."""
    t = unicodedata.normalize("NFC", text)
    t = re.sub(r"[\s.,]", "", t)
    return "".join(sorted(t))


def hval(key: str, text: str) -> int:
    d = hmac.new(key.encode("utf-8"), inv(text).encode("utf-8"), hashlib.sha256).digest()
    return int.from_bytes(d[:8], "big")


def is_carrier(h: int, rate: float) -> bool:
    return h % 100 < round(rate * 100)


def slots_for(h: int, nbits: int):
    s = h % L
    return [s] if nbits == 1 else [s, (s + 1) % L]


def alphabet_for(pattern: str, roles, alphabet: str):
    """해당 문장(패턴·역할)에서 쓰는 순서 목록. 쓰지 않으면 None."""
    if pattern == "P3":
        return list(ALPHABET_P3[alphabet])
    if pattern == "P2":
        canon = "".join(sorted(roles))
        if alphabet == "K2" and set(roles) == {"S", "O"}:
            return None
        return [canon, canon[::-1]]
    return None


def symbol_table(h: int, orders):
    lst = list(orders)
    random.Random(h).shuffle(lst)
    return lst


def nbits_of(orders):
    return {2: 1, 4: 2}[len(orders)]


def crc4(bits):
    """생성다항식 x^4+x+1 (0b10011), 데이터 뒤에 0 네 개를 붙여 나눈 나머지."""
    reg = list(bits) + [0, 0, 0, 0]
    poly = [1, 0, 0, 1, 1]
    for i in range(len(bits)):
        if reg[i]:
            for j in range(5):
                reg[i + j] ^= poly[j]
    return reg[-4:]


def id_bits(n: int, width=8):
    return [(n >> (width - 1 - i)) & 1 for i in range(width)]


def payload_for(rid: int, with_crc=True):
    b = id_bits(rid)
    return b + (crc4(b) if with_crc else [0, 0, 0, 0])


def bits_to_str(bits):
    return "".join(str(b) for b in bits)


def key_id(key: str):
    return hashlib.sha256(key.encode()).hexdigest()[:8]
