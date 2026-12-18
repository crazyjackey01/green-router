"""설정: 모델 목록, 환경 계수, 품질 기준.

wh_per_1k_out: 네 모델 모두 EcoLogits 추정값. 로컬 모델의 노트북 실측값은 참고용으로 따로 둔다 (MODELS 주석 참고).
"""
import os


def _load_dotenv(path=os.path.join(os.path.dirname(__file__), ".env")):
    """프로젝트 폴더의 .env 를 읽어 환경변수로 넣는다 (이미 설정된 값은 덮어쓰지 않음)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
# 다른 .env 에서 키를 빌려 쓸 때 (예: GR_EXTRA_DOTENV=../trend-signals/.env). 키를 복사하지 않기 위함.
if os.environ.get("GR_EXTRA_DOTENV"):
    _load_dotenv(os.path.join(os.path.dirname(__file__), os.environ["GR_EXTRA_DOTENV"]))

# 1이면 실제 모델을 부르지 않고 가짜 응답을 돌려준다 (Ollama/API 없이 흐름 확인용)
MOCK = os.environ.get("GR_MOCK", "0") == "1"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
# OpenRouter 경유 시 OPENROUTER_API_KEY 를 쓰고, 모델 이름 앞에 "openai/" 를 붙인다.
VIA_OPENROUTER = "openrouter.ai" in OPENAI_BASE_URL
OPENAI_API_KEY = (os.environ.get("OPENROUTER_API_KEY", "") if VIA_OPENROUTER else "") \
    or os.environ.get("OPENAI_API_KEY", "")
API_PREFIX = "openai/" if VIA_OPENROUTER else ""

# Mock mode (fake model replies) never writes to the real request log or the real learned state.
DB_PATH = os.environ.get("GR_DB", "mock_green_router.db" if MOCK else "green_router.db")
SEED_PATH = os.path.join(os.path.dirname(__file__), "data", "seed_questions.csv")
# feedback.py retrain 이 만드는 학습 데이터 (라벨 + 재요청 신호). 있으면 분류기가 이걸로 학습한다.
TRAIN_PATH = os.path.join(os.path.dirname(__file__), "data", "train.csv")

# 품질 기준: "이 모델로 충분할 확률"이 이 값 이상인 모델만 후보가 된다.
# eval.py 로 곡선을 그린 뒤, 목표(예: 대형 대비 품질 95%)에 맞는 값으로 바꾼다.
QUALITY_THRESHOLD = float(os.environ.get("GR_THRESHOLD", "0.90"))

# 환경 계수 (출처와 버전을 로그에 함께 남긴다)
COEF = {
    "version": "2026-12-03",
    "pue": 1.15,                 # 데이터센터 전력 오버헤드 (AWS 2024 공개 평균)
    "ef_kg_per_kwh": 0.4173,     # 전력배출계수, 2023년 공표값 (tCO2eq/MWh = kg/kWh)
    "wue_l_per_kwh": 0.36,       # 냉각수 사용(현장). 미국 데이터센터 2023년 평균, LBNL 추정 (2026-12-03 에 0.84 에서 변경: 0.84 는 출처를 찾지 못함)
}

# 환경 점수 = 탄소(g) + WATER_WEIGHT * 물(mL). 기본은 탄소만 본다.
WATER_WEIGHT = float(os.environ.get("GR_WATER_WEIGHT", "0"))

# tier: 1 소형, 2 중형, 3 대형.
# price_rel: 출력 100만 토큰당 USD, price_in: 입력 100만 토큰당 USD (OpenRouter 공개 가격. 사다리·계획에 쓰는
#   모델은 2026-12-03 조회값. 가격표는 수시로 바뀐다: gpt-oss-120b 는 12-01 에 $0.25, 12-03 에 $0.187 이었다).
#   EXAONE 은 호스팅 가격이 없어 같은 크기급 호스팅 모델 가격을 대용(proxy)으로 썼다.
# wh_per_1k_out: 서버(IT) 전력, PUE 적용 전. energy.py 가 PUE 를 곱한다.
#   네 모델 모두 EcoLogits 0.12.0 추정 (같은 기준; datacenter_pue=1.0 으로 계산해 PUE 중복 적용을 피함).
#   로컬 모델의 노트북 실측값은 wh_measured_laptop 에 따로 두고 계산에는 쓰지 않는다.
#   (노트북은 요청을 하나씩 처리해 토큰당 전력이 높다. 데이터센터 추정치와 섞으면 비교가 성립하지 않는다.)
MODELS = [
    {"id": "small", "price_in": 0.05, "label": "소형 EXAONE 2.4B (로컬)", "tier": 1, "backend": "ollama",
     "model": "exaone3.5:2.4b", "measured": False,
     # 라우팅·절감 계산용: EcoLogits 0.12.0 공식으로 데이터센터 호스팅을 가정한 추정 (API 모델과 같은 기준).
     #   dense 2.4B, GPU 1장, 배치 64, 지연은 EcoLogits 회귀식(41.1s/1k) → GPU 0.0419 + 서버 0.0267
     "wh_per_1k_out": 0.069,
     # 참고 실측 (계산에 쓰지 않음): 이 노트북, 2026-12-01 measure.py. GPU 0.116 + CPU 0.064, 3라운드 0.151~0.200
     "wh_measured_laptop": 0.180,
     "price_rel": 0.10},   # 가격 proxy: google/gemma-3-4b-it $0.10 (EXAONE 미호스팅)
    {"id": "mid_local", "price_in": 0.05, "label": "중형 EXAONE 7.8B (로컬, 저가·고전력)", "tier": 2, "backend": "ollama",
     "model": "exaone3.5:7.8b", "measured": False,
     # 라우팅·절감 계산용: EcoLogits 추정 (위와 같은 가정). dense 7.8B, 44.7s/1k → GPU 0.0450 + 서버 0.0291
     "wh_per_1k_out": 0.074,
     # 참고 실측 (계산에 쓰지 않음): 이 노트북. GPU 0.293 + CPU 0.110, 3라운드 0.390~0.423
     "wh_measured_laptop": 0.403,
     "price_rel": 0.08},   # 가격 proxy: meta-llama/llama-3.1-8b-instruct $0.08 (EXAONE 미호스팅)
    {"id": "mid_api", "price_in": 0.15, "label": "중형 gpt-4o-mini (API)", "tier": 2, "backend": "openai",
     "model": API_PREFIX + "gpt-4o-mini", "measured": False, "price_rel": 0.60,
     # EcoLogits 추정 1k 출력토큰 0.0545~0.0659 Wh (중앙 0.060). 가정: dense 8~28B(비공개, 추정),
     # 72 tok/s, TTFT 0.56s, PUE=1.0. 경고: model-arch-not-released, multimodal
     "wh_per_1k_out": 0.060},
    # 사다리 중간 단계 (2026-12-01 파일럿 15문항으로 고름). 둘 다 공개 모델이라 크기가 알려져 있다.
    {"id": "gemma27", "price_in": 0.08, "label": "중형 Gemma 3 27B (API)", "tier": 2, "backend": "openai",
     "model": "google/gemma-3-27b-it", "measured": False, "price_rel": 0.45,
     # EcoLogits 공식 추정: dense 27B, GPU 1장, 회귀 지연 → GPU 0.056 + 서버 0.038
     "wh_per_1k_out": 0.094},
    {"id": "gptoss120", "price_in": 0.03, "label": "중대형 gpt-oss-120b (API)", "tier": 2, "backend": "openai",
     "model": "openai/gpt-oss-120b", "measured": False, "price_rel": 0.187,
     # EcoLogits 공식 추정: MoE 활성 5.1B / 전체 117B, GPU 4장, 회귀 지연 → GPU 0.174 + 서버 0.112
     # 답하기 전 추론 토큰도 출력 토큰으로 세어지므로 답 하나당 전력은 토큰 수만큼 더 든다.
     "wh_per_1k_out": 0.285},
    # 2026-12-02 추가: gpt-4o-mini 가 틀린 40문항 시험에서 고른 최신 모델. 크기는 EcoLogits 의 추정(비공개 모델).
    {"id": "flashlite", "price_in": 0.25, "label": "Gemini 3.1 Flash-Lite (API)", "tier": 2, "backend": "openai",
     "model": "google/gemini-3.1-flash-lite", "measured": False, "price_rel": 1.50,
     # EcoLogits 추정 0.06~0.43 Wh/1k (중앙 0.245). 가정: dense 30~105B(추정), 106 tok/s, GPU 1~4장
     "wh_per_1k_out": 0.245},
    {"id": "luna", "price_in": 0.2, "label": "GPT-5.6 Luna (API, 중대형)", "tier": 2, "backend": "openai",
     "model": "openai/gpt-5.6-luna", "measured": False, "price_rel": 1.20, "max_out": 3000,
     # EcoLogits 추정 0.47~0.66 Wh/1k (중앙 0.569). 가정: MoE 활성 18~60B / 전체 180B(추정), 78 tok/s, GPU 8장
     # 2026-12-02 파일럿: Flash-Lite 가 틀린 44문항 중 36개를 맞힘 (Terra 37, gpt-4o 31). 추론 토큰 포함.
     "wh_per_1k_out": 0.569},
    {"id": "terra", "price_in": 2.0, "label": "GPT-5.6 Terra (API, 최신 대형)", "tier": 3, "backend": "openai",
     "model": "openai/gpt-5.6-terra", "measured": False, "price_rel": 12.0, "max_out": 3000,
     # EcoLogits 추정 1.21~2.17 Wh/1k (중앙 1.688). 가정: MoE 활성 45~150B / 전체 450B(추정), 69 tok/s, GPU 16장
     # 답하기 전 추론 토큰도 출력 토큰으로 센다 (max_out 을 넉넉히).
     "wh_per_1k_out": 1.688},
    {"id": "large", "price_in": 2.5, "label": "대형 gpt-4o (API, 기준선)", "tier": 3, "backend": "openai",
     "model": API_PREFIX + "gpt-4o", "measured": False, "price_rel": 10.0,
     # EcoLogits 추정 1k 출력토큰 1.211~2.012 Wh (중앙 1.61). 가정: MoE 440B, 활성 44~132B(비공개, 추정),
     # 67 tok/s, TTFT 0.57s, PUE=1.0. 경고: model-arch-not-released, multimodal
     "wh_per_1k_out": 1.61},
]
# 참고 실측 (MODELS 에 넣지 않음): gemma3:27b 로컬, VRAM 초과로 대부분 CPU 실행
#   2026-12-01 measure.py: 2.235 Wh/1k (GPU 0.853 + CPU 1.382), 3라운드 1.729~2.556, 3.1 tok/s
#   → 호스팅 가격은 $0.45/1M 으로 싸지만, 이 PC 에서는 gpt-4o 추정치(1.61)보다 전력을 더 쓴다.
BASELINE_ID = "large"

# ---- 사다리 모드 (기본): 환경 비용이 가장 낮은 모델이 먼저 답하고, 사용자가 '다시'를 누르면 한 단계씩 올라간다.
# 재요청은 "그 모델로는 부족했다"는 실사용 라벨이 되어 예측기 재학습에 쓰인다 (feedback.py retrain).
# 예측기가 "첫 단계는 실패할 것"이라고 확신하면(충분할 확률 < SKIP_BELOW) 그 단계를 건너뛴다.
MODE = os.environ.get("GR_MODE", "ladder")           # learn(학습 라우터) | ladder(고정 사다리) | router(임계값, 비교용)

# ---- 학습 모드 (GR_MODE=learn): 질문 종류별로 정확도·비용·전력을 배우며, 가격과 전력을 함께 보고 고른다 (learner.py).
LEARN_POOL = ["mid_api", "gptoss120", "flashlite", "luna", "large", "terra"]    # 후보 모델. 기준 모델은 BASELINE_ID
ROUTER_STATE_PATH = os.environ.get("GR_STATE") or os.path.join(
    os.path.dirname(__file__), "data", "mock_router_state.json" if MOCK else "router_state.json")
AUTO_ECO_LEVEL = 2                                    # '자동'이 뜻하는 단계 (재생 실험으로 정한 기본값)
_lvl = os.environ.get("GR_ECO_LEVEL", "auto")        # auto | 0(가격만) | 1 | 2 | 3 | 4(전력 최우선)
ECO_LEVEL = AUTO_ECO_LEVEL if _lvl == "auto" else int(_lvl)
EXPLORE = float(os.environ.get("GR_EXPLORE", "0.05"))  # 탐색 최소 비율
# 라우팅 자체가 쓰는 전력 (Wh, 요청 하나당). 이 노트북에서 실측한 값이다 (measure_overhead.py, results/routing_overhead.csv, 2026-12-18).
# 절감량을 계산할 때 사용 전력에 더한다. 데이터센터 서버라면 더 적게 들 것이므로 보수적인 값이다.
ROUTER_OVERHEAD_WH = {"table": 0.00000003,          # 종류 판별 + 표 조회
                      "preference": 0.00017,        # RouteLLM 라우터 1회 통과(CPU, 0.165 mWh) + 분류기 계산(0.003 mWh).
                                                    # bge-m3 임베딩으로 학습한 분류기를 쓰면 0.00064 (질문 임베딩 0.634 mWh)
                      "checker": 0.00079}           # 답 임베딩 + RouteLLM BERT 1회 (침묵을 해석할 때)
# 선호 분류기(preference.py): 켜면 학습 모드에서 종류별 표 대신 질문별 예측으로 시작 모델을 고른다 (탐색 요청은 그대로 표가 고른다).
# 학습된 모델(data/preference.joblib)과 임베딩 서버가 필요하며, 없으면 표로 돌아간다.
USE_PREFERENCE = os.environ.get("GR_USE_PREFERENCE", "0") == "1"
# 침묵(아무 반응 없음)을 반영할 때 답 점검기(checker.py)의 의견을 쓴다. 임베딩 서버(Ollama bge-m3)가 필요하며, 없으면 건너뛴다.
USE_CHECKER = os.environ.get("GR_USE_CHECKER", "1") == "1"
# 4단 사다리 (2026-12-02, 라벨 249문항 기준. 답 하나당 추정 전력 / 정답률):
#   gpt-4o-mini 0.009 Wh / 67%  →  Gemini 3.1 Flash-Lite 0.039 / 81%  →  GPT-5.6 Luna 0.227 / 92%  →  GPT-5.6 Terra 0.664 / 94%
# 재생 결과: 실패한 시도까지 포함해 절감 79.1%, 정답 98.4%, 재요청 46회/100건 (틀린 답마다 재요청한다고 가정).
# 절감의 기준선은 사다리와 무관하게 BASELINE_ID(gpt-4o, 지시 없음)다.
# 재요청을 줄이려면 GR_LADDER=flashlite,luna,terra (절감 70.2%, 정답 98.4%, 재요청 24회/100건).
LADDER = [x for x in os.environ.get("GR_LADDER", "mid_api,flashlite,luna,terra").split(",") if x]
PREDICTOR_PATH = os.path.join(os.path.dirname(__file__), "data", "predictor.joblib")
CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "data", "calibration.json")
SKIP_BELOW = float(os.environ.get("GR_SKIP_BELOW", "0"))   # 0 이면 건너뛰지 않음. 보정 파일이 있으면 그 값을 쓴다.
if "GR_SKIP_BELOW" not in os.environ and os.path.exists(CALIBRATION_PATH):
    import json as _json
    with open(CALIBRATION_PATH, encoding="utf-8") as _f:
        SKIP_BELOW = float(_json.load(_f).get("skip_below", 0))

# 심판: 답을 만든 모델과 다른 회사 모델을 쓴다 (자기 답을 자기가 채점하지 않도록).
JUDGE = {"id": "judge", "tier": 0, "backend": "openai",
         "model": "anthropic/claude-sonnet-5.5" if VIA_OPENROUTER else "gpt-4o"}

# 응답 길이는 강제로 자르지 않는다. 간결 지시만 하고, 폭주 방지용 안전 상한만 둔다.
SAFETY_MAX_TOKENS = 1500

# 답변 지시: concise(간결) | sufficient(충분성 우선) | ab(질문마다 무작위로 하나, 로그에 기록해 재요청률 비교)
STYLE = os.environ.get("GR_STYLE", "ab")

# 웹 화면·API 를 팀 밖에 열 때 쓰는 공용 비밀번호. 비어 있으면 검사하지 않는다 (내 PC 에서만 쓸 때).
PASSWORD = os.environ.get("GR_PASSWORD", "")

# 질문 유형별 예상 응답 길이(토큰). max_tokens 는 더 이상 답을 자르는 상한이 아니라,
# 호출 전에 모델별 환경 비용을 비교하기 위한 '간결 지시 시 예상 길이'다.
# baseline_tokens 는 대형 모델이 제한 없이 답했을 때의 길이.
# 2026-12-01 보정: 라벨 249문항에서 유형별 평균 (baseline_tokens = gpt-4o 제한 없음, max_tokens = gpt-4o-mini 지시 적용).
# 유형별 표본 수: 번역 14, 요약 15, 교정 13, 코딩 17, 추론 35, 일반 155. 표본이 적은 유형은 값이 흔들릴 수 있다.
TASKS = {
    "translate": {"label": "번역", "max_tokens": 47, "baseline_tokens": 64,
                  "keywords": ["번역", "영어로", "한국어로", "translate"]},
    "summarize": {"label": "요약", "max_tokens": 116, "baseline_tokens": 170,
                  "keywords": ["요약", "줄여", "정리해", "세 줄"]},
    "proofread": {"label": "교정", "max_tokens": 53, "baseline_tokens": 76,
                  "keywords": ["맞춤법", "다듬", "교정", "고쳐", "문법"]},
    "code": {"label": "코딩", "max_tokens": 211, "baseline_tokens": 417,
             "keywords": ["코드", "구현", "함수", "오류", "에러", "버그", "파이썬", "자바"]},
    "reason": {"label": "추론·계산", "max_tokens": 290, "baseline_tokens": 463,
               "keywords": ["증명", "계산", "풀이", "분석", "비교", "왜"]},
    "general": {"label": "일반", "max_tokens": 123, "baseline_tokens": 291, "keywords": []},
}
