# 저장소 구조 (MAP)

| 경로 | 내용 |
|---|---|
| `README.md` | 연구 개요, 방법, 결과 요약, 재현 방법 |
| `configs/` | 데이터셋·학습 하이퍼파라미터 설정 |
| `docs/DATASET_CARD.md` | 데이터 구성·라벨 규칙·권리와 배포 범위 |
| `docs/EVALUATION_PLAN.md` | 평가 단위·지표 정의·판정 기준·실험 매트릭스 |
| `docs/REPORT_4차보고서.pdf` | 제출용 A4 5페이지 보고서(문서형) |
| `docs/WORKLOG_2026-11-20.md` | 2026-11-20 작업 정리(한 일·수치·제출 이력·남은 일) |
| `docs/DIRECTION_2026-12-01.md` | 교수님 피드백 반영 방향(규칙 기반 판정 실측·의의·관련 연구·12/9 초안 계획) |
| `docs/EXTENSION_DESIGN.md` | 번호판/차량속성/통계 확장 설계와 판독 가능성 실측(번호판 3~5px) |
| `docs/EXTENSION_CATALOG.md` | 확장 후보 실측 카탈로그(이벤트 통계·이상탐지·화질 게이팅·배포) |
| `docs/EXPERIMENT_LOG.md` | 실험별 조건·수치·관찰 기록 |
| `docs/MAP.md` | 이 문서. 저장소 구조 안내 |
| `results/metrics_summary.md` | 실험 5종 결과 요약표 |
| `src/` | 데이터 구축·학습·평가 스크립트 |
| `docs/ERROR_POLICY.md` | 오인식·미인식 대응 정책(사유 코드·확정 조건·검토 루프) |
| `src/error_policy.py` | 정책 엔진(확정/검토/보류/거부/운영알림) |
| `docs/PROJECT_MEANING.md` | 프로젝트의 의미 재정의(관측 가능성 지도·2채널 모델·오경보 계량) |
| `src/lamp_contrast_model.py` | 대비(contrast) 채널 — 밝기 불변 등화 판정, 로지스틱 |
| `src/lamp_stack_model.py` | CNN+대비 스택 및 OFF 오판 재검토 |
| `app/state_models.py` | 프로그램용 상태 모델(규칙·CNN·대비·스택) |
| `docs/DIRECTIONS_2026-12-06.md` | 방향성 5개(A~E) 구체화 — 실현 가능성·필요 데이터·2주 실행안 |
| `docs/WORKLOG_2026-12-06.md` | 2026-12-06 작업 정리(평가 재구성·모델·프로그램·보고서, 재사용 교훈) |
| `report/최종보고서_초안_2026-12-06.pdf` | 최종보고서 초안(A4 11쪽, 표지+초록 포함) |
| `report/최종보고서_초안_2026-12-06.docx` | 같은 내용의 Word 판(편집용) |
| `report/report_content_kr.py` | 보고서 본문 원본 — DOCX/PDF를 같은 원본에서 생성 |
| `report/figs/` | 보고서 그림 7종 |
| `app/stealth_lamp_watch.py` | 감시 프로그램(검출→규칙→CNN→추적→이벤트→HTML 리포트) |
| `app/run_watch.bat` | 실행 런처(ASCII) |
| `models/` | ONNX 배포 모델(차량 검출기 960px, 램프 CNN 96px) |
| `src/lamp_features.py` | 등화 증거 특징·화질 게이트·3분류 규칙(공용 모듈) |

## 작업 흐름
1. `src/build_dataset_from_generated_scenes.py` — 생성 장면/합성본에서 2클래스 데이터셋 구성
2. `src/train_detector_its_composite.py` — ITS 합성본 2클래스 학습 + 실제 프레임 평가
3. `src/train_detector_lighting_variants.py` — 조도·노출·색온도 변형 7종 + 실제 OFF 혼합 학습
4. `src/train_detector_photometric_off.py` — 실제 프레임 차량의 램프만 광도 변환해 소등 표본 생성 후 학습
5. `src/eval_on_its_frames.py` — 실제 프레임 추론·주석 이미지 생성
6. `src/evaluate_predictions.py` — 라벨/예측 CSV로 계획서 지표 계산(재현율·정밀도·F1·FP/frame·Wilson 95%)





