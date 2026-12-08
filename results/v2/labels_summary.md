# Claude 블라인드 라벨 요약 (labels_summary.md)

> 라벨 = Claude 하위 에이전트의 판단(사람 판단 아님). 양성 = natural>=4 그리고 edited=n, 최종 = 두 실행 모두 양성.

- 문항: 실행당 266개(본 문항 246 + 반복 20), 배치 7개, 응답 문제 run1 없음, run2 없음
- 두 실행 양성/음성 일치율 239/246 = 97.2%, Cohen's κ = 0.943
- natural 차이 ≤1 비율 245/246 = 99.6%
- run1 반복 20문항 실행 내 일치: 양성 판정 20/20, natural 완전 일치 16/20
- run2 반복 20문항 실행 내 일치: 양성 판정 20/20, natural 완전 일치 17/20
- train: 원문 양성 24/24 = 100.0% (원문 기준선), 변형 양성 38/112, 음성 74/112
- test: 원문 양성 21/22 = 95.5% (원문 기준선), 변형 양성 27/88, 음성 61/88

| 세트 | 순서 | 변형 수 | 최종 양성 | 양성률 |
|---|---|---|---|---|
| train | SAO | 1 | 1 | 100.0% |
| train | ASO | 21 | 14 | 66.7% |
| train | SOA | 22 | 22 | 100.0% |
| train | OSA | 22 | 0 | 0.0% |
| train | OAS | 22 | 0 | 0.0% |
| train | AOS | 22 | 0 | 0.0% |
| test | SAO | 1 | 1 | 100.0% |
| test | ASO | 16 | 10 | 62.5% |
| test | SOA | 17 | 16 | 94.1% |
| test | OSA | 17 | 0 | 0.0% |
| test | OAS | 17 | 0 | 0.0% |
| test | AOS | 17 | 0 | 0.0% |

- 메타: {  "labeler": "Claude 하위 에이전트(general-purpose, 배치마다 새 에이전트, 도구 사용 금지 지시)",  "model": "claude-opus-5-5 (메인 세션 모델을 하위 에이전트가 기본 상속)",  "runs": [   {"run": 1, "seed": 2026, "batches": 7, "items_per_batch": 38, "received": "2026-12-08T09:52~09:53"},   {"run": 2, "seed": 2027, "batches": 7, "items_per_batch": 38, "received": "2026-12-08T09:55"}  ],  "given_to_labeler": "§5.2 지시문 + 번호 붙은 문장 목록만 (문장 ID·순서
