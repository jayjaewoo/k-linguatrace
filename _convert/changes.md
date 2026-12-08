- 09:49 스크립트 수정: optimum-intel이 transformers 4.57.x를 요구(5.15.1 설치되어 EXAONE 3.5·4.0 변환 실패) → transformers>=4.57,<=4.57.6 고정. HyperCLOVAX는 gated repo(401).
- 09:52 K 계열 = EXAONE-4.0-1.2B-int4-ov (후보 2순위). EXAONE-3.5-2.4B는 원격 코드가 transformers 4.57에서 import 오류(RopeParameters) → 실패. WSL 변환 OpenVINO 2026.4.1(Windows와 같음).
11:04:46 Kanana 다운로드 시작 (사용자 승인: 2026-12-08 11:0x)

## Kanana-1.5-8B (2026-12-08 11:0x~12:01, 사용자 결정으로 K 계열 교체)
- 이유: EXAONE-4.0-1.2B가 §2.5 적합성 검사에서 쌍 비교 JSON 형식 실패 19/20.
- 받기: kakaocorp/kanana-1.5-8b-instruct-2505 (Apache-2.0, 접근 제한 없음, 15GB) → WSL HF 캐시 (`kanana_download.sh`, 4분 44초).
- 변환: `kanana_convert.sh` (기존 ~/kl_convert/.venv, optimum-intel int4 group 128 ratio 1.0), 11:58~12:00, 메모리 설정 변경 없이 성공.
- 확인(CPU): "한국의 수도는 어디인가요?" → "한국의 수도는 서울입니다." 결과 4.4GB를 공용 models로 복사.
