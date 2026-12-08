# K-LinguaTrace — 한국어 어순 순열 문서 지문: 실험 데이터와 통계 시각화

원문 없이 유출된 사본의 수신자를 찾기 위해, 한국어 문장의 주어(S)·부사어(A)·목적어(O) 순서에 수신자 번호를 숨기는 방식을 시험한 **탐색 실험의 데이터·통계·그림** 저장소입니다(컴퓨터보안 과제). 보고서 원고는 포함하지 않습니다.

- 문서: 가상 사내 보안 지침 22문장(시험) + 겹치지 않는 학습 문장 24개. 실제 기밀·개인정보 없음.
- 수신자 번호: 8비트 + CRC-4 = 12비트. 문장마다 키 해시(HMAC-SHA256)로 담을 위치와 순서↔기호 대응을 정함.
- 1차 실험(v1): LLM 하나(Qwen3-14B)의 채점 규칙으로 어색한 순서를 거름.
- 2차 실험(v2): 로컬 LLM 3계열(Qwen3-14B, Kanana-1.5-8B, Gemma 2 9B) + 리랭커 + 규칙 특징을 **로지스틱 회귀 필터**로 묶고, Claude 블라인드 판정으로 학습·평가.
- 사후 분석(v2 결과 확인 뒤 추가, LLM 없음): 페이로드·문서 길이별 시뮬레이션, 3순서 용량.

> 모든 수치의 출처는 [`results/v2/report_numbers.md`](results/v2/report_numbers.md) 한 파일입니다. 실행 중 바꾼 점은 [`results/v2/design_notes.md`](results/v2/design_notes.md)(전후 기록), 못 한 항목은 [`results/v2/not_run.md`](results/v2/not_run.md).

## 핵심 결과

| 지표 | 1차 (LLM 1개 규칙) | 2차 (학습 필터, C1) |
|---|---|---|
| 시험 변형 승인율 | 84.1% (74/88) | 40.9% (36/88) |
| 승인한 변형의 정밀도 (Claude 판정) | 36.5% (27/74) | 75.0% (27/36) |
| 사본당 오류 비트 | 1.67 | 7.00 |
| 사본당 유효 비트 | 35.3 | 30.0 |
| 원문(MASTER) 오인 일치 | 0/8 | 0/18 |
| 100명 시뮬레이션 오인 일치 (정답 주석 판독) | 0.1% (1/1,300) | 3.2% (42/1,300) |

필터가 어색한 순서를 잘 거르게 되자(정밀도 2배), 필요한 순서를 쓰지 못한 문장이 늘어 추적 신뢰도가 떨어졌습니다. 사후 계산으로는 수신자 100명에서 오인 0.1% 이하·정답 일치 90% 이상을 얻으려면 정확한 판독으로 약 100문장, 조사 규칙 판독으로 약 200문장이 필요했고, 22문장 문서로는 어떤 페이로드 길이로도 닿지 못했습니다.

## 그림

| | |
|---|---|
| ![](results/v2/figs/fig01_labels_by_order.png) 순서 유형별 Claude 양성 비율 | ![](results/v2/figs/fig02_filter_precision.png) 필터별 시험 정밀도와 95% CI |
| ![](results/v2/figs/fig03_tradeoff_configs.png) 구성별 어색함 vs 오류 비트 | ![](results/v2/figs/fig04_tracking_c1.png) C1 조건별 정답 일치(판독기별) |
| ![](results/v2/figs/fig05_sim100_v1_v2.png) 100명 시뮬레이션 1차 vs 2차 | ![](results/v2/figs/fig06_stealth_auc.png) 단일 문장 의심도 AUC |
| ![](results/v2/figs/fig07_post_correct_by_length.png) 문서 길이별 정답 일치(사후) | ![](results/v2/figs/fig08_post_false_by_length.png) 문서 길이별 오인 일치(사후) |
| ![](results/v2/figs/fig09_capacity_bits.png) 22문장 사본이 담는 비트 | ![](results/v2/fig_filter_pr.png) 정밀도-재현율 곡선 |

그림 파일: `results/v2/figs/fig01~09` (`src/figures_v2.py`), `results/v2/fig_filter_pr.png`·`fig_filter_coef.png` (`src/filter_ml.py`).

## 폴더

| 경로 | 내용 |
|---|---|
| `data/sentences.json` | 시험 문서 22문장 + 성분(블록·역할) 정답 주석 |
| `data/train_sentences.json` | 학습 문장 24개 |
| `data/labels/` | Claude 블라인드 판정: 배치 프롬프트, 원본 응답(2회 × 7배치), 숨긴 대응표, 최종 라벨 `labels_final.csv`, `claude_meta.json` |
| `results/v2/` | 2차 결과 표(CSV·JSON·MD). 주요 파일은 아래 표 |
| `results/v2/figs/` | 통계 그림 9개 |
| `results/v2/post/` | 사후 분석 결과 |
| `results/v2/filters/` | 동결된 필터(계수·임계값)와 해시 |
| `results/v1/` | 1차 실험 결과 요약(다시 실행하지 않음) |
| `output/v2/` | 구성별 수신자 사본(텍스트), 원문 `MASTER.txt`, 의역 공격 문서 D7 |
| `registry/v2/` | 레지스트리(수신자 토큰·번호만, 원문 없음, 데모 키) |
| `src/`, `kl.py`, `config_v2.json` | 재현 코드와 사전 고정 설정 |
| `_convert/` | Kanana·EXAONE int4 변환 스크립트(WSL) |
| `사용하는 로컬 AI.md` | 사용한 로컬 모델 목록 |

### 주요 결과 파일

| 파일 | 내용 |
|---|---|
| `labels_summary.md` | 라벨 일치율(97.2%), Cohen κ(0.943), 반복 문항 일치 |
| `model_check.md` | 모델 적합성 검사(한국어 답변·원문 선호율) |
| `features.csv` | 학습·시험 변형별 특징 34개(LLM 3계열·리랭커·규칙) |
| `filter_decisions.csv` | 필터별 점수·승인 |
| `expA_filter.csv`, `expA_summary.md` | 필터 성능(정밀도·재현율·F0.5·CI·교차검증) |
| `embed_log.csv`, `embed_summary.json`, `codebook_check.md` | 사본 생성 기록, 오류 비트, 번호 조건 |
| `expB_parse.csv` | 판독기(조사 규칙·혼합) 정확도 |
| `expD.csv` | 추적·공격(삭제·섞기·띄어쓰기·공모·정규화·의역) 판정, 판정 규칙 v1·v2 |
| `sim100.csv` | 수신자 100명 시뮬레이션 |
| `expE_*.csv`, `expE_summary.md` | 비가시성(단일 문장 의심도, AUC·CI), 문서 통계 |
| `post/sim_payload.csv`, `post/three_order_capacity.csv` | 사후 분석 |

## 재현

필요: Windows, Python 3.12, `numpy`, `Pillow`(그림), 한글 글꼴 맑은 고딕. 로컬 LLM 단계는 Intel GPU + `openvino_genai` 2026.4와 int4 모델이 필요합니다(**모델 파일은 수 GB라 저장소에 넣지 않음**, 목록은 `사용하는 로컬 AI.md`, 변환은 `_convert/`).

LLM이 필요 없는 단계는 이 저장소 파일만으로 다시 계산되며, 같은 숫자가 나오는 것을 확인했습니다(`expD.csv`는 처리 시간 열만 다름).

```powershell
python kl.py filter_ml all              # 특징 → 필터 학습·동결·시험 평가·그림
python kl.py embed                      # 수신자 사본 생성
python kl.py attacks build              # 공격 문서
python kl.py attacks decode gold rule hybrid
python kl.py attacks sim                # 100명 시뮬레이션
python kl.py post_capacity all          # 사후 분석
python kl.py figures_v2                 # 그림 9개
python kl.py report_numbers             # 수치 요약
```

LLM 단계(모델 적합성, 특징 계산, 의역, 혼합 판독, 비가시성 판별)를 포함한 전체 순서는 `python kl.py run_all --version v2`입니다.

## 해석할 때 주의

- **라벨은 사람 판단이 아닙니다.** Claude 하위 에이전트가 문장 ID·원문 여부·실험 목적을 모른 채 두 번 판정한 결과이며, 실험 코드를 작성한 에이전트와 같은 모델 계열이라 독립 평가자라고 할 수 없습니다. 외부 모델은 이 가상 문장 판정에만 썼고, 필터·판독·복원·판별은 모두 PC 안의 로컬 모델로 처리했습니다.
- 학습 112개·시험 88개 변형, 수신자 3명, 22문장 문서 규모의 **탐색 실험**입니다. 신뢰구간이 넓습니다.
- K 계열은 처음 정한 EXAONE-4.0-1.2B가 적합성 검사에서 형식 오류 19/20이라 필터 학습 전에 Kanana-1.5-8B로 바꿨습니다(`design_notes.md` 16).
- 사후 분석은 결과를 본 뒤 추가했고 시험 문서를 다시 썼습니다(`design_notes.md` 19).
- 키(`config_v2.json`의 `key`)는 데모용입니다.

## 라이선스

코드: MIT (`LICENSE`). 모델 가중치는 포함하지 않으며 각 모델의 라이선스를 따릅니다(Qwen3: Apache-2.0, Kanana-1.5: Apache-2.0, Gemma 2: Gemma Terms of Use, EXAONE: 비상업 연구용).
