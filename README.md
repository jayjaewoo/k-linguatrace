# K-LinguaTrace

**한국어 어순 순열로 수신자를 표시하는 문서 유출자 추적 실험**
(서울과학기술대학교 컴퓨터보안 개인과제 #2 · 탐색 실험 코드와 데이터)

화면 워터마크는 사진·캡처 이미지에는 남지만, 문서를 옮겨 적거나 텍스트만 복사해 붙여 넣으면 사라진다.
K-LinguaTrace는 표식을 **문장 자체**에 넣는다. 한국어 문장의 주어(S)·부사어(A)·목적어(O) 순서를 수신자마다 다르게 배치하고, 유출된 텍스트만으로 사본을 받은 사람을 찾는다. 목적은 유출 차단이 아니라 문서가 조직 밖으로 나간 뒤의 **책임추적**에 있다.

> 보고서 원고는 이 저장소에 포함하지 않았다. 모든 수치의 출처는 [`results/v2/report_numbers.md`](results/v2/report_numbers.md) 한 파일이다.

---

## 1. 아이디어

![원리](results/v2/figs/figR1_concept.png)

- 서술어(V)는 문장 끝에 고정하고 S·A·O 세 블록만 이동한다. 여섯 순서 중 **SAO, ASO, SOA, OSA** 네 순서를 2비트 기호로 사용한다(블록이 둘이면 1비트).
- 순서↔기호 대응과 문장이 맡을 자리(슬롯)는 `HMAC-SHA256(비밀 키, 어순 무관 문장 키)`로 정한다. 어순 무관 키는 공백·문장 부호를 지우고 글자를 정렬한 문자열이므로 어순이 바뀌어도 값이 같다. 따라서 **추적 시 원문이 필요하지 않다.**
- 페이로드: 수신자 번호 8비트 + CRC-4(x⁴+x+1) = 12비트. 슬롯별 다수결 → CRC → 레지스트리(토큰·번호만 저장)와 해밍 거리 비교 → 일치 / 근접 / 판정 보류(확정 비트 < 8) / 실패.
- 어색한 어순은 표식의 존재를 드러내므로 **PC 안에서 실행되는 로컬 LLM**으로 후보를 거른다. 원문은 외부 API로 전송하지 않는다.

![서비스 흐름](results/v2/figs/figR2_service_flow.png)

## 2. 학습 필터

로컬 LLM 3계열(Qwen3-14B, Kanana-1.5-8B, Gemma-2-9B, 모두 OpenVINO int4)과 Qwen3-Reranker-0.6B의 점수와 규칙 특징을 합친 **34개 특징**으로 L2 로지스틱 회귀를 학습하였다(numpy 구현, 학습 문장 단위 leave-one-sentence-out 교차검증, CV 정밀도 ≥ 0.90인 최소 임계값).
정답 라벨은 Claude 하위 에이전트의 블라인드 판정 2회가 모두 "자연스러움"인 경우로 정하였다(두 실행 일치 97.2%, Cohen κ 0.943). **사람의 판정이 아니다.**

## 3. 핵심 결과 (가상 보안 지침 22문장, 수신자 3명)

| 지표 | 값 |
|---|---|
| 필터 정밀도 (시험 변형 88개, 양성 27개) | 필터 없음 0.307 → 학습 필터 **0.750** [95% CI 0.535, 0.969], 재현율 1.000, ROC-AUC 0.984 |
| 사본에서 바뀐 문장 중 어색 판정 | 53.1% (C0) → **13.2%** (C1) |
| 목적어가 주어 앞인 순서(OSA·OAS·AOS) | 시험 0/51, 학습 0/66 자연스러움 |
| 사본당 유효 비트 | 37.0 (C0) → **30.0** (C1), 오류 비트 7.0 |
| 독립 판별기 AUC (필터 학습에 안 쓴 Qwen3.5-9B) | 0.594 (C0) → **0.500** (C1-Q) |
| 수정 없는 사본 추적 (C1) | 정답 주석 3/3, 조사 규칙 판독 **1/3** |
| 원문 입력 시 오인 일치 | 0/18 |
| 어순 되돌리기·한 순서로 통일·LLM 의역 | 모든 구성에서 추적 불가 |
| 키를 아는 공모(공통 문장 삭제) | 제3자 지목: 정답 주석 3/3, 조사 규칙 2/3 |

| 필터 정밀도 | 자연스러움 vs 유효 비트 |
|---|---|
| ![](results/v2/figs/figR3_filter_precision.png) | ![](results/v2/figs/figR4_tradeoff.png) |

**맞교환:** 필터가 어색한 순서를 잘 거를수록 필요한 기호를 싣지 못하는 문장이 늘어 추적 신뢰도가 떨어졌다.

### 사후 분석: 필요한 문서 길이 (결과 확인 뒤 추가, LLM 없음)

![문서 길이](results/v2/figs/figR5_length.png)

수신자 100명에서 오인 일치 ≤ 0.1%와 정답 일치 ≥ 90%를 함께 만족하려면 정답 주석 판독 **100문장**, 조사 규칙 판독 **200문장**이 필요하였다. 수신자 1,000명은 조사 규칙 판독으로 200문장 안에서 조건을 만족하지 못하였다.

## 4. 한계

- 라벨은 Claude 판정이며, 사람 대상 평가는 수행하지 못하였다(후속 과제).
- 문서 하나, 수신자 3명, 판별기 3개 규모의 **탐색 실험**이며 신뢰구간이 넓다.
- 지문을 의심해 어순을 정리하거나 의역하는 유출자, 키를 가진 공모자는 막지 못한다.
- 사진 촬영 후 OCR, 손으로 옮겨 적은 문서는 시험하지 않았다.
- K 계열은 처음 정한 EXAONE-4.0-1.2B가 적합성 검사에서 형식 오류 19/20이라 필터 학습 전에 Kanana-1.5-8B로 교체하였다(`results/v2/design_notes.md`).
- `config_v2.json`의 키는 데모용이다.

## 5. 폴더 구성

| 경로 | 내용 |
|---|---|
| `data/sentences.json`, `data/train_sentences.json` | 시험 문서 22문장(블록·역할 정답 주석 포함), 학습 문장 24개 |
| `data/labels/` | Claude 블라인드 판정 프롬프트·원본 응답(2회 × 7배치)·최종 라벨 |
| `src/`, `kl.py`, `config_v2.json` | 재현 코드와 사전 고정 설정 |
| `src/report_figures/` | 보고서용 그림(figR1~R5) 생성 스크립트 |
| `results/v2/` | 2차 실험 결과 표(CSV·JSON·MD), `report_numbers.md`, `design_notes.md` |
| `results/v2/figs/` | `fig01~09`(실험 통계 그림), `figR1~R5`(보고서 그림) |
| `results/v2/filters/` | 동결된 필터(계수·임계값)와 해시 |
| `results/v2/post/` | 사후 분석 결과 |
| `results/v1/` | 예비 실험(v1) 결과 요약 |
| `output/v2/` | 구성별 수신자 사본·원문·공격 문서(텍스트) |
| `registry/v2/` | 레지스트리(수신자 토큰·번호만) |
| `_convert/` | Kanana int4 변환 스크립트(WSL) |
| `사용하는 로컬 AI.md` | 사용한 로컬 모델 목록 |

### 주요 결과 파일

| 파일 | 내용 |
|---|---|
| `results/v2/report_numbers.md` | 모든 수치 요약 |
| `results/v2/labels_summary.md` | 라벨 일치율·κ |
| `results/v2/expA_filter.csv`, `expA_summary.md` | 필터 성능(정밀도·재현율·CI·교차검증) |
| `results/v2/embed_summary.json`, `codebook_check.md` | 사본 생성, 오류 비트, 번호 조건 |
| `results/v2/expB_parse.csv` | 판독기 정확도 |
| `results/v2/expD.csv` | 추적·공격 판정 |
| `results/v2/expE_*.csv`, `expE_summary.md` | 비가시성(의심도 AUC) |
| `results/v2/post/` | 페이로드·문서 길이 시뮬레이션, 3순서 용량 |

## 6. 재현

필요: Windows, Python 3.12, `numpy`, `Pillow`. LLM 단계는 Intel GPU + `openvino_genai` 2026.4와 int4 모델이 필요하다(모델 파일은 수 GB이므로 저장소에 포함하지 않음).
LLM이 필요 없는 단계는 저장소 파일만으로 같은 수치가 재현된다(`expD.csv`는 처리 시간 열만 다름).

```powershell
python kl.py filter_ml all              # 특징 → 필터 학습·동결·시험 평가
python kl.py embed                      # 수신자 사본 생성
python kl.py attacks build              # 공격 문서
python kl.py attacks decode gold rule hybrid
python kl.py attacks sim                # 100명 시뮬레이션
python kl.py post_capacity all          # 사후 분석
python kl.py figures_v2                 # 그림 fig01~09
python kl.py report_numbers             # 수치 요약
```

전체(LLM 포함): `python kl.py run_all --version v2`
보고서 그림 figR1~R5: `python src/report_figures/make_diagrams.py`, `python src/report_figures/make_charts.py` (Noto Sans CJK 글꼴 경로를 환경에 맞게 수정, 수치는 `report_numbers.md`에서 옮겨 적음)

## 7. 참고한 연구

- M. J. Atallah et al., "Natural Language Watermarking: Design, Analysis, and a Proof-of-Concept Implementation," IH 2001, LNCS 2137.
- 김미영, "구문요소의 전치에 기반한 문서 워터마킹," 정보처리학회논문지 B, 16-B(1), 2009.
- M.-Y. Kim, R. Goebel, "Adaptive-capacity and Robust Natural Language Watermarking for Agglutinative Languages," Security and Communication Networks, 5(3), 2012.
- K. Yoo et al., "Robust Multi-bit Natural Language Watermarking through Invariant Features," ACL 2023.
- M. Steinebach, R. A. Frick, "Natural Language Watermarking with ChatGPT," Electronic Imaging 2025 (MWSF-298).
- D. Boneh, J. Shaw, "Collusion-Secure Fingerprinting for Digital Data," IEEE Trans. Inf. Theory, 44(5), 1998.

## 라이선스

코드: MIT (`LICENSE`). 모델 가중치는 포함하지 않으며 각 모델의 라이선스를 따른다(Qwen3: Apache-2.0, Kanana-1.5: Apache-2.0, Gemma 2: Gemma Terms of Use).
