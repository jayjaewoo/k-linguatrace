# 사용하는 로컬 AI (K-LinguaTrace 2차 실험, v2)

| 구분 | 위치 | 용도 |
|---|---|---|
| 런타임 | `..\설치된 로컬 AI\runtime\python.exe` | 모든 코드 (표준 라이브러리 + numpy + Pillow + openvino_genai) |
| 모델 Q | `..\설치된 로컬 AI\models\Qwen3-14B-int4-ov` | Q 계열 특징(반복 채점·쌍 비교), hybrid 판독기 역할 선택 |
| 모델 J9 | `..\설치된 로컬 AI\models\Qwen3.5-9B-int4-ov` | Q 계열 판별기(비가시성), D7 의역 공격 |
| 모델 K | `..\설치된 로컬 AI\models\kanana-1.5-8b-instruct-int4-ov` | K 계열 특징·판별기 (kakaocorp, Apache-2.0, 2026-12-08 WSL에서 int4 변환) |
| (교체 전 K) | `..\설치된 로컬 AI\models\EXAONE-4.0-1.2B-int4-ov` | 적합성 검사만(형식 실패 19/20 → Kanana로 교체). 비상업 연구용 라이선스 |
| 모델 G | `..\설치된 로컬 AI\models\gemma-2-9b-it-int4-ov` | G 계열 특징·판별기 (2026-12-08 받음, OpenVINO 공식 변환본) |
| 리랭커 | `..\설치된 로컬 AI\models\Qwen3-Reranker-0.6B-int8-ov` | 원문-후보 의미·자연스러움 점수(rerank 특징) |

- 공용 runtime에 새로 설치한 파이썬 패키지 없음.
- EXAONE·Kanana 변환은 WSL Ubuntu-24.04 안의 별도 가상환경에서 했고, 결과 IR 폴더만 공용 models로 복사함(`_convert\` 참고).
- GPU에는 한 번에 한 모델만 올린다(단계별 로드·해제).
- 외부 모델은 라벨용 Claude 하위 에이전트뿐이며, 가상 문장(학습 24·시험 22)에만 썼다.
- 다른 PC로 옮길 때: 이 폴더 + `설치된 로컬 AI\runtime` + 위 모델 폴더(EXAONE 제외 5개).
