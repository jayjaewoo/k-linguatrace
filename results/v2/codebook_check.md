# 수신자 번호 검증 (codebook_check)

seed 2026, 시도 9442회 만에 조건 1~4 충족

| 수신자 | 번호 | 페이로드(번호8+CRC4) |
|---|---|---|
| USER-A | 62 | 00111110 1110 |
| USER-B | 38 | 00100110 0000 |
| USER-C | 214 | 11010110 0110 |

## 조건
1. 페이로드가 모두 0이 아님: True
2. 쌍별 해밍 거리 ≥ 5: {'USER-A-USER-B': 5, 'USER-A-USER-C': 5, 'USER-B-USER-C': 6}
3. 2인 공모 누명 방지: USER-A+USER-B→USER-C:OK, USER-A+USER-C→USER-B:OK, USER-B+USER-C→USER-A:OK
4. 원문(MASTER)을 정답 주석으로 판독한 비트열과 거리 ≥ 4 (모든 구성, 확정 비트 기준): True
   - C0: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1a: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1b: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1-Q: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1-K: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C1-G: MASTER 판독 비트 `1?1??00????1` → USER-A 거리 4/5, USER-B 거리 4/5, USER-C 거리 4/5
   - C3: MASTER 판독 비트 `010?1?0????1` → USER-A 거리 4/6, USER-B 거리 5/6, USER-C 거리 4/6
   - C4: MASTER 판독 비트 `?111000??111` → USER-A 거리 5/9, USER-B 거리 7/9, USER-C 거리 4/9

## 비교용 단순 번호 (검사 비트 없음, 뒤 4비트는 0으로 채움)

| 수신자 | 번호 | 페이로드 |
|---|---|---|
| SIMPLE-1 | 1 | 000000010000 |
| SIMPLE-2 | 2 | 000000100000 |
| SIMPLE-3 | 3 | 000000110000 |
2인 공모 누명 방지: SIMPLE-1+SIMPLE-2→SIMPLE-3:실패(누명 가능), SIMPLE-1+SIMPLE-3→SIMPLE-2:OK, SIMPLE-2+SIMPLE-3→SIMPLE-1:OK
