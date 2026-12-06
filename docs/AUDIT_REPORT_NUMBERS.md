# 보고서 수치 독립 감사

검사 97개 / 일치 96개 / 불일치 1개. 표기 자릿수 기준 반올림 허용. 동일 지표의 반복 문장도 별도 항목으로 셈.

출처 약칭: hybrid=final_hybrid_eval.json, its=final_its_eval.json, lamp=final_lamp_cnn.json, latency=final_latency.json.

| 본문 문장 요지 | 본문 값 | JSON 값 | JSON 경로 | 판정 |
|---|---:|---:|---|---|
| 표 5 규칙(사전 지정 임계) on_acc | 0.606 | 0.6064 | hybrid.clean.rule.on_acc | 일치 |
| 표 5 규칙(사전 지정 임계) off_acc | 0.617 | 0.617 | hybrid.clean.rule.off_acc | 일치 |
| 표 5 규칙(사전 지정 임계) balanced_acc | 0.612 | 0.6117 | hybrid.clean.rule.balanced_acc | 일치 |
| 표 5 규칙(사전 지정 임계) UNKNOWN | 26.6 | 26.6 | hybrid.clean.rule.unknown_rate ×100 | 일치 |
| 표 5 규칙 — 판정 사례만 on_acc | 0.826 | 0.8261 | hybrid.clean.rule_decisive_only.on_acc | 일치 |
| 표 5 규칙 — 판정 사례만 off_acc | 0.478 | 0.4783 | hybrid.clean.rule_decisive_only.off_acc | 일치 |
| 표 5 규칙 — 판정 사례만 balanced_acc | 0.652 | 0.6522 | hybrid.clean.rule_decisive_only.balanced_acc | 일치 |
| 표 5 학습 CNN on_acc | 0.894 | 0.8936 | hybrid.clean.cnn.on_acc | 일치 |
| 표 5 학습 CNN off_acc | 0.947 | 0.9468 | hybrid.clean.cnn.off_acc | 일치 |
| 표 5 학습 CNN balanced_acc | 0.920 | 0.9202 | hybrid.clean.cnn.balanced_acc | 일치 |
| 표 5 학습 CNN UNKNOWN | 25.0 | 25.0 | hybrid.clean.cnn.unknown_rate ×100 | 일치 |
| 표 5 결합 AND on_acc | 0.553 | 0.5532 | hybrid.clean.hybrid_and.on_acc | 일치 |
| 표 5 결합 AND off_acc | 0.947 | 0.9468 | hybrid.clean.hybrid_and.off_acc | 일치 |
| 표 5 결합 AND balanced_acc | 0.750 | 0.75 | hybrid.clean.hybrid_and.balanced_acc | 일치 |
| 표 5 결합 OR on_acc | 0.947 | 0.9468 | hybrid.clean.hybrid_or.on_acc | 일치 |
| 표 5 결합 OR off_acc | 0.617 | 0.617 | hybrid.clean.hybrid_or.off_acc | 일치 |
| 표 5 결합 OR balanced_acc | 0.782 | 0.7819 | hybrid.clean.hybrid_or.balanced_acc | 일치 |
| 표 5 결합 rescue on_acc | 0.872 | 0.8723 | hybrid.clean.hybrid_rescue.on_acc | 일치 |
| 표 5 결합 rescue off_acc | 0.617 | 0.617 | hybrid.clean.hybrid_rescue.off_acc | 일치 |
| 표 5 결합 rescue balanced_acc | 0.745 | 0.7447 | hybrid.clean.hybrid_rescue.balanced_acc | 일치 |
| 표 6 규칙 단독 veh | 166 | 166 | its.agg.rule.veh | 일치 |
| 표 6 규칙 단독 on | 53 | 53 | its.agg.rule.on | 일치 |
| 표 6 규칙 단독 off | 15 | 15 | its.agg.rule.off | 일치 |
| 표 6 규칙 단독 unk | 98 | 98 | its.agg.rule.unk | 일치 |
| 표 6 규칙 단독 ev | 2 | 2 | its.agg.rule.ev | 일치 |
| 표 6 UNKNOWN % | 59 | 59.036144578313255 | its.agg.rule.unk/veh ×100 | 일치 |
| 표 6 rescue veh | 166 | 166 | its.agg.rescue.veh | 일치 |
| 표 6 rescue on | 114 | 114 | its.agg.rescue.on | 일치 |
| 표 6 rescue off | 49 | 49 | its.agg.rescue.off | 일치 |
| 표 6 rescue unk | 3 | 3 | its.agg.rescue.unk | 일치 |
| 표 6 rescue ev | 3 | 3 | its.agg.rescue.ev | 일치 |
| 표 6 OR veh | 166 | 166 | its.agg.or.veh | 일치 |
| 표 6 OR on | 117 | 117 | its.agg.or.on | 일치 |
| 표 6 OR off | 48 | 48 | its.agg.or.off | 일치 |
| 표 6 OR unk | 1 | 1 | its.agg.or.unk | 일치 |
| 표 6 OR ev | 3 | 3 | its.agg.or.ev | 일치 |
| 표 6 AND(3세트) veh | 147 | 147 | its.agg.and.veh | 일치 |
| 표 6 AND(3세트) on | 32 | 32 | its.agg.and.on | 일치 |
| 표 6 AND(3세트) off | 115 | 115 | its.agg.and.off | 일치 |
| 표 6 AND(3세트) unk | 0 | 0 | its.agg.and.unk | 일치 |
| 표 6 AND(3세트) ev | 8 | 8 | its.agg.and.ev | 일치 |
| 초록 규칙/CNN 1 | 0.612 | 0.6117 | hybrid.clean.rule.balanced_acc | 일치 |
| 초록 규칙/CNN 2 | 26.6 | 26.6 | hybrid.clean.rule.unknown_rate ×100 | 일치 |
| 초록 규칙/CNN 3 | 0.920 | 0.9202 | lamp.test.balanced_acc | 일치 |
| 초록 규칙/CNN 4 | 0.894 | 0.8936 | lamp.test.on_acc | 일치 |
| 초록 규칙/CNN 5 | 0.947 | 0.9468 | lamp.test.off_acc | 일치 |
| 초록 통제쌍 1 | 20 | 20 | hybrid.control_pairs.n_pairs | 일치 |
| 초록 통제쌍 2 | 0.725 | 0.725 | hybrid.control_pairs.rule.balanced_acc | 일치 |
| 초록 통제쌍 3 | 0.600 | 0.6 | hybrid.control_pairs.cnn.balanced_acc | 일치 |
| 초록 통제쌍 4 | 0.20 | 0.2 | hybrid.control_pairs.cnn.on_acc | 일치 |
| 초록 ITS 1 | 166 | 166 | its.agg.rule.veh | 일치 |
| 초록 ITS 2 | 53 | 53 | its.agg.rule.on | 일치 |
| 초록 ITS 3 | 15 | 15 | its.agg.rule.off | 일치 |
| 초록 ITS 4 | 98 | 98 | its.agg.rule.unk | 일치 |
| 초록 ITS 5 | 59 | 59.036144578313255 | its.agg.rule.unk/veh ×100 | 일치 |
| 초록 결합 OFF 범위 1 | 47 | 48 | its.agg.or.off | 불일치 |
| 초록 결합 OFF 범위 2 | 49 | 49 | its.agg.rescue.off | 일치 |
| 4.4 CNN 학습 1 | 96 | 96 | lamp.size | 일치 |
| 4.4 CNN 학습 2 | 30 | 30 | lamp.epochs | 일치 |
| 4.4 CNN 학습 3 | 898 | 898 | lamp.train.n | 일치 |
| 4.4 CNN 학습 4 | 46 | 46.4 | lamp.train_seconds | 일치 |
| 5.3 통제쌍 1 | 20 | 20 | hybrid.control_pairs.n_pairs | 일치 |
| 5.3 통제쌍 2 | 0.725 | 0.725 | hybrid.control_pairs.rule.balanced_acc | 일치 |
| 5.3 통제쌍 3 | 0.55 | 0.55 | hybrid.control_pairs.rule.on_acc | 일치 |
| 5.3 통제쌍 4 | 0.90 | 0.9 | hybrid.control_pairs.rule.off_acc | 일치 |
| 5.3 통제쌍 5 | 0.600 | 0.6 | hybrid.control_pairs.cnn.balanced_acc | 일치 |
| 5.3 통제쌍 6 | 0.20 | 0.2 | hybrid.control_pairs.cnn.on_acc | 일치 |
| 5.3 통제쌍 7 | 1.00 | 1.0 | hybrid.control_pairs.cnn.off_acc | 일치 |
| 5.3 통제쌍 8 | 80 | 80.0 | hybrid.control_pairs.1-cnn.on_acc ×100 | 일치 |
| 5.4 열화 1 | 0.569 | 0.5691 | hybrid.degraded.rule.min | 일치 |
| 5.4 열화 2 | 0.606 | 0.6064 | hybrid.degraded.rule.max | 일치 |
| 5.4 열화 3 | 0.803 | 0.8032 | hybrid.degraded.cnn.min | 일치 |
| 5.4 열화 4 | 0.915 | 0.9149 | hybrid.degraded.cnn.max | 일치 |
| 5.4 열화 5 | 0.920 | 0.9202 | hybrid.clean.cnn.balanced_acc | 일치 |
| 5.4 열화 6 | 0.803 | 0.8032 | hybrid.dark.cnn.balanced_acc | 일치 |
| 5.5 ITS 1 | 166 | 166 | its.agg.rule.veh | 일치 |
| 5.5 ITS 2 | 98 | 98 | its.agg.rule.unk | 일치 |
| 5.5 ITS 3 | 59 | 59.036144578313255 | its.agg.rule.unk/veh ×100 | 일치 |
| 5.5 ITS 4 | 3 | 3 | its.agg.rescue.unk | 일치 |
| 5.5 ITS 5 | 48 | 48 | its.agg.or.off | 일치 |
| 5.5 ITS 6 | 49 | 49 | its.agg.rescue.off | 일치 |
| 5.6 지연 1 | 327 | 327.4 | latency.det_mean | 일치 |
| 5.6 지연 2 | 460 | 459.8 | latency.det_p90 | 일치 |
| 5.6 지연 3 | 6.7 | 6.7 | latency.post_mean | 일치 |
| 5.6 지연 4 | 16.0 | 16.0 | latency.post_p90 | 일치 |
| 5.2 본문 1 | 0.612 | 0.6117 | hybrid.clean.rule.balanced_acc | 일치 |
| 5.2 본문 2 | 0.826 | 0.8261 | hybrid.clean.rule_decisive_only.on_acc | 일치 |
| 5.2 본문 3 | 0.920 | 0.9202 | hybrid.clean.cnn.balanced_acc | 일치 |
| 5.2 본문 4 | 0.782 | 0.7819 | hybrid.clean.hybrid_or.balanced_acc | 일치 |
| 5.2 본문 5 | 0.617 | 0.617 | hybrid.clean.hybrid_or.off_acc | 일치 |
| 6.2 CNN 1 | 0.920 | 0.9202 | lamp.test.balanced_acc | 일치 |
| 6.2 CNN 2 | 0.20 | 0.2 | hybrid.control_pairs.cnn.on_acc | 일치 |
| 결론 1 | 0.826 | 0.8261 | hybrid.clean.rule_decisive_only.on_acc | 일치 |
| 결론 2 | 26.6 | 26.6 | hybrid.clean.rule.unknown_rate ×100 | 일치 |
| 결론 3 | 59 | 59.036144578313255 | its.agg.rule.unk/veh ×100 | 일치 |
| 결론 4 | 0.920 | 0.9202 | lamp.test.balanced_acc | 일치 |
| 결론 5 | 0.600 | 0.6 | hybrid.control_pairs.cnn.balanced_acc | 일치 |

## 수치 불일치 목록
- 초록 결합 OFF 범위 1: 47 vs 48

## 지표 정의와 구현의 별도 감사 (수치 일치와 별개)
- 규칙 clean 혼동 집계: ON 정답 94장 중 ON 57, OFF 12, UNKNOWN 25; OFF 정답 94장 중 ON 36, OFF 33, UNKNOWN 25.
- final_hybrid_eval.py는 UNKNOWN을 0(OFF)으로 매핑한다. JSON 방식 balanced accuracy 0.6117, 보고서 정의(UNKNOWN 오답) 재계산 ON 0.6064, OFF 0.3511, balanced accuracy 0.4787.
- CNN 0.5 이진 분류와 0.3~0.7 UNKNOWN 비율을 혼용한다. 실제 deadband 적용시 ON 0.7553, OFF 0.7447, balanced accuracy 0.7500.
- 통제쌍/열화 조건 규칙도 UNKNOWN→OFF 동일 구현이며 원시 행은 clean만 저장되어 해당 조건의 보수적 수치는 이 감사에서 미재산출.
- AND/OR 역시 UNKNOWN을 OFF로 이진화한 결과이며 ITS 운용 3분류와 정의를 구분해야 한다.
- 자료 분할, 모델 크기, 외부 연구·법령, 동영상 시연 등 네 지정 JSON으로 확인 불가능한 수치는 본 감사 건수에서 제외. 원본 JSON의 진실성/실제 차량 독립성은 별도 검증 필요.
- 수치 비교는 명시적으로 매핑한 표/문장에 한정되며 전체 본문의 모든 숫자를 자동 의미 연결한 것이 아님.
