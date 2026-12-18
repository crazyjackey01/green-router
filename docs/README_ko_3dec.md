# Green Router MVP

AI 사용의 환경 부담을 줄이고, 줄인 양을 데이터로 보여주는 프록시입니다.
환경 비용(추정 전력)이 가장 낮은 모델이 먼저 답하고, 사용자가 "부족해요"를 누르면 한 단계 위 모델이 다시 답합니다(사다리).
모든 시도의 전력·탄소·물을 기록해 기준선(gpt-4o, 지시 없음) 대비 절감량을 리포트로 남기고, 재요청 기록으로 예측기를 다시 학습합니다.

**결과 요약과 한계는 [`results/REPORT.md`](results/REPORT.md)** 에 있습니다. 전력 수치는 모두 EcoLogits 추정값이며 실측이 아닙니다.

## 학습 라우터 (2026-12-03, 지금 사이트가 쓰는 방식)

`GR_MODE=learn`. 질문의 종류마다 모델별 "충분했던 비율·비용·전력"을 계속 갱신하고, 정확도 기준을 지키면서 가격과 전력을 함께 본
비용이 가장 낮은 모델에서 시작한다. 재요청·'충분해요'·침묵이 곧바로 표를 고친다. 일부 요청은 탐색에 쓴다.

- 에코 단계 `GR_ECO_LEVEL=auto|0..4`: 0 = 가격만(일반 가격 라우터), auto(=2) = 정확도 2%p·비용 20%까지 내주고 전력 최소화.
- `python learning.py show` 지금 종류별로 무엇을 고르는지 · `python route_demo.py "질문"` 질문 하나의 결정
- `python feedback.py relearn [--cluster]` 라벨+사용 로그로 표를 다시 만들고 새 버전으로 (이전 버전은 `data/router_versions/`)
- `python simulate_learning.py final` 재생 실험 · `python results/make_learning_results.py` 표·그래프
- 재생 결과(API, 추정 전력): 자동 단계가 가격 단계보다 전력 24%↓, 비용 7%↓, 첫 답 정확도 1.9%p↓. 기준 모델 우선 대비 전력 56%↓.
  부주의한 사용자(틀린 답의 절반만 재요청) 조건에서는 처음엔 잘 배우지 못했고, 답 점검기(`checker.py`, `GR_USE_CHECKER`)로
  침묵을 해석하게 한 뒤에는 배웠다. 자세한 내용과 한계는 `results/REPORT.md` 8절.

## 이전 구성: 고정 사다리 (2026-12-02, `GR_MODE=ladder`)

| 단계 | 모델 | 정답률 | 답 하나당 추정 전력 |
|---|---|---|---|
| 1 | gpt-4o-mini | 65% | 0.008 Wh |
| 2 | Gemini 3.1 Flash-Lite | 81% | 0.042 Wh |
| 3 | GPT-5.6 Luna | 92% | 0.227 Wh |
| 4 | GPT-5.6 Terra | 94% | 0.664 Wh |
| 기준선 | gpt-4o (지시 없음) | — | 0.471 Wh |

라벨 249문항 재생 결과: 추정 전력 79.1% 절감, 정답 98.4%, 재요청 46회/100건 (틀린 답마다 재요청한다고 가정).

## 구조

| 파일 | 역할 |
|---|---|
| `config.py` | 모델 목록과 전력 계수(출처 주석), 환경 계수, 사다리 구성, 심판 모델 |
| `ladder.py` | 사다리 규칙(시작 단계 결정)과 라벨 재생 시뮬레이션 |
| `predictors.py` | 모델별 "충분할 확률" 예측기 (질문 특징 + RouteLLM 점수 → 로지스틱 회귀) |
| `router.py` | 유형 판별(키워드), 임계값 라우터(비교용, `GR_MODE=router`) |
| `energy.py` | 전력 → 탄소·물 환산 (원본 그대로) |
| `backends.py` | Ollama / OpenAI 호환 API 호출, MOCK |
| `db.py`, `service.py` | SQLite 로그(단계별), 결정 → 호출 → 계산 → 로그, 리포트 집계 |
| `app.py`, `static/chat.html` | FastAPI 서버, 채팅 화면(`/`), 집계 화면(`/dashboard`) |
| `chat.py` | 터미널 채팅 |
| `feedback.py` | 라벨 + 재요청 신호로 예측기 재학습, 건너뛰기 기준 선택 |
| `eval.py` | 라벨 만들기(`prepare`, `label`, `add`), 비교(`sweep`, `compare`, `ladder`), 검수(`audit`) |
| `measure.py` | 로컬 모델 전력 실측 (GPU + CPU 패키지) — 참고용 |
| `results/` | 결과 표(CSV), 그래프(PNG), 리포트, 심판 검수 25건 |

## 실행

```bash
python -m venv .venv && .venv/bin/pip install fastapi uvicorn scikit-learn requests matplotlib ecologits joblib transformers sentencepiece
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# .env : OPENAI_BASE_URL, 키(GR_EXTRA_DOTENV 로 다른 .env 의 OPENROUTER_API_KEY 를 빌려 쓸 수 있음), OLLAMA_URL, GR_PASSWORD

GR_MOCK=1 python demo.py                 # 모델 없이 흐름 확인
./serve.sh                               # 서버 + 공개 링크 시도 (http://localhost:8000). 끄기: ./serve.sh stop
python chat.py                           # 터미널 채팅 (/retry 로 한 단계 위)

python feedback.py stats                 # 사용 로그 요약
python feedback.py retrain               # 라벨 + 재요청 신호로 예측기 재학습 → data/predictor.joblib, data/calibration.json
python feedback.py export                # 로그의 질문 내보내기

python eval.py prepare Q.csv L.csv       # 새 질문: 기준 답 생성
GR_ONLY=mid_api,flashlite python eval.py add L.csv   # 지정한 모델만 답·판정 추가 (config.MODELS 에 모델을 넣은 뒤)
python eval.py ladder                    # 사다리 + 건너뛰기 평가
python results/make_results.py           # 결과 표·그래프 다시 만들기
```

주요 환경변수: `GR_LADDER`(예: `flashlite,luna,terra`), `GR_STYLE`(`ab`/`concise`/`sufficient`), `GR_SKIP_BELOW`, `GR_MAX_SAVING_LOSS`, `GR_MODE`, `GR_PASSWORD`, `GR_DB`.

## 알아 둘 한계

- 전력·탄소·물은 전부 추정값입니다. 사다리의 모든 모델과 기준선은 크기가 공개되지 않아 EcoLogits 가 추정합니다.
- 품질은 AI 심판(Claude Sonnet) 한 개의 판정입니다. `results/judge_audit_25.md` 로 사람이 확인해야 합니다.
- 사다리 수치는 "틀린 답마다 재요청한다"는 가정의 재생 결과입니다. 그럴듯하게 틀린 답은 재요청되지 않습니다.
- 예측기는 부분적으로만 작동합니다 (검증 AUC 0.71). 데이터 300개까지는 올랐고 그 뒤로는 평평합니다.
- 질문은 실제 사용자 트래픽이 아닙니다 (Claude 작성 100 + 공개 한국어 질문 449).
- 스트리밍, 다중 사용자 인증, 캐싱, 여러 턴 대화는 없습니다.
- 원본 README 와 첫 실험(길이 상한 + gpt-4o 자기 채점)은 `data/v1_hardcap/` 에 보관했습니다.

## 12월 3일 추가분 (자세한 내용: `results/REPORT.md` 9절)

- 가격과 전력이 엇갈리는 로컬 모델 5개로 실측 비교: `python results/run_measured_price.py`, 그림 `results/fig6_measured_price_vs_energy.png`
- '정확도 동급 대체' 규칙 시험 (실서비스 규칙은 그대로): `python results/run_equal_accuracy.py`
- 환산 계수 점검: `results/constants_check.md`. 물 계수(WUE)를 0.84 → 0.36 L/kWh 로 바꿨다 (출처: LBNL 미국 평균 2023). 바꾸기 전 `config.py` 는 `data/backup_0312/config_before_wue.py`.
- 쓴 모델 전체 목록: `results/MODELS.md` · 외부 Claude 에 줄 요약: `results/BRIEF_for_claude.md`
- README 7행의 "전력 수치는 모두 추정값" 은 API 모델에 해당한다. 로컬 모델 전력은 실측이다.

