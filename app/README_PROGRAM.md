# 스텔스 차량 감시 프로그램 (사용 설명)

야간 CCTV 프레임·동영상에서 차량을 검출하고, 등화(전조등·후미등) 점등 여부를 판정해
무등화 의심 차량의 지속 이벤트를 뽑아내는 CLI 프로그램입니다.

## 실행

```bat
run_watch.bat "D:\Cache\its_night\2026-12-06_0430"
run_watch.bat "D:\video\night.mp4" --stride 10 --fps 3
```

또는 직접:

```bat
D:\Cache\stealth_env\Scripts\python.exe app\stealth_lamp_watch.py --input <경로> [옵션]
```

## 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--input` | (필수) | 프레임 폴더 · 이미지 · mp4 |
| `--out` | `runs_out/run_<시각>` | 산출물 폴더 |
| `--detector` | `models/vehicle_coco_yolov8n_960.onnx` | 차량 검출기(ONNX) |
| `--lamp-cnn` | `models/lamp_cnn_96.onnx` | 보조 등화 CNN(ONNX) |
| `--state-model` | `stack` | `rule`(규칙) · `cnn`(v1) · `contrast`(v2, 밝기 불변) · `stack`(v3, CNN+대비 결합) |
| `--combine` | `rescue` | `state-model=rule`일 때만 사용: `rule`·`cnn`·`and`·`or`·`rescue` |
| `--min-judge-width` | 0 | 이 폭(px)보다 작은 차량은 UNKNOWN으로 보류. 720×480 ITS 권장값 60 |
| `--view` | `rear` | `rear`(후면, 붉은 후미등) · `front`(정면, 흰 전조등) |
| `--conf` | 0.30 | 검출 신뢰도 임계 |
| `--imgsz` | 960 | 검출 입력 해상도(모델과 일치해야 함) |
| `--stride` | 1 | 동영상에서 N프레임마다 처리 |
| `--no-cnn` | off | CNN 없이 규칙만 |

## 산출물

| 파일 | 내용 |
|---|---|
| `annotated/` 또는 `annotated.mp4` | 판정 오버레이(초록 ON / 빨강 OFF / 노랑 UNKNOWN) |
| `events.jsonl` | 확정 이벤트(무등화 2프레임 지속) |
| `summary.json` | 검출 차량 수, 판정 분포, 이벤트 수, 지연 |
| `frames.csv` | 프레임별 판정 수·지연 |
| `report.html` | 요약 대시보드(브라우저로 열기) |

## 모델 구성

| 모델 | 근거 | 특징 |
|---|---|---|
| `rule` | 사전 지정 임계(설명 가능) | 붉은 후미등·흰 전조등 픽셀 증거 |
| `cnn` | 소형 CNN 96px(자체 학습) | 커버리지 높음, 통제쌍 취약 |
| `contrast` | 차체 대비 등화 대비(밝기 불변) | 램프만 바뀐 장면에서 가장 강함 |
| `stack` | 위 두 확률의 로지스틱 결합(기본) | 자연 대응쌍 0.931로 최고 |

`--min-judge-width 60`을 함께 쓰는 것이 권장 설정입니다. 이 경우 판정 커버리지는 4~9%로 줄지만,
OFF 오경보가 3~13건 수준으로 억제되고 나머지는 UNKNOWN으로 남습니다.

## 판정 규칙 요약

- 화질 게이트(폭 40px 미만·너무 어두움·과노출·흐림)에 걸리면 **UNKNOWN**.
- 후면: 하단 붉은 비율 ≥0.006 또는 (붉은 점광 ≥6px 그리고 붉은 비율 ≥0.004) 또는 흰 점광 ≥0.02 → **ON**.
- 정면: 흰 점광 ≥0.02 → **ON**.
- 그 외 **OFF**. UNKNOWN은 `--combine rescue`에서 CNN이 재판정합니다.

## 주의

정답 라벨이 없는 영상에서는 판정 분포가 정확도가 아닙니다. 실제 성능은 라벨링된 이벤트로만 측정할 수 있습니다.
자세한 수치와 한계는 `report/최종보고서_초안_2026-12-06.pdf` 5~6장을 참고하세요.
