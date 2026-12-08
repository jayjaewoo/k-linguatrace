# 수신자 번호 검증 (codebook_check)

seed 2026, 시도 1회 만에 조건 1~4 충족

| 수신자 | 번호 | 페이로드(번호8+CRC4) |
|---|---|---|
| USER-A | 31 | 00011111 0111 |
| USER-B | 82 | 01010010 0100 |
| USER-C | 129 | 10000001 1101 |

## 조건
1. 페이로드가 모두 0이 아님: True
2. 쌍별 해밍 거리 ≥ 5: {'USER-A-USER-B': 6, 'USER-A-USER-C': 7, 'USER-B-USER-C': 7}
3. 2인 공모 누명 방지: USER-A+USER-B→USER-C:OK, USER-A+USER-C→USER-B:OK, USER-B+USER-C→USER-A:OK
4. 원문(MASTER) 판독 비트(원문 참조 판독기 기준)와 거리 0인 수신자 없음: True
   - C1_K4_LLM_r100: MASTER 판독 비트 `1?1??00????1`
   - C2_K4_noLLM_r100: MASTER 판독 비트 `1?1??00????1`
   - C3_K2_LLM_r100: MASTER 판독 비트 `010?1?0????1`
   - C4_K4_LLM_r60: MASTER 판독 비트 `?111000??111`

## 비교용 단순 번호 (검사 비트 없음, 뒤 4비트는 0으로 채움)

| 수신자 | 번호 | 페이로드 |
|---|---|---|
| SIMPLE-1 | 1 | 000000010000 |
| SIMPLE-2 | 2 | 000000100000 |
| SIMPLE-3 | 3 | 000000110000 |
2인 공모 누명 방지: SIMPLE-1+SIMPLE-2→SIMPLE-3:실패(누명 가능), SIMPLE-1+SIMPLE-3→SIMPLE-2:OK, SIMPLE-2+SIMPLE-3→SIMPLE-1:OK
