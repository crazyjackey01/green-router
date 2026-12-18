"""모델 호출. Ollama와 OpenAI 호환 API 두 가지, 그리고 연결 없이 도는 MOCK."""
import time

import requests

import config

CONCISE = "필요한 내용만 간결하게 답하세요. 서론과 맺음말은 쓰지 마세요."
SUFFICIENT = ("질문이 요구한 것을 빠짐없이, 정확하게 답하세요. 증명·풀이 과정·코드·예시·개수를 요청받았다면 모두 포함하세요. "
              "질문을 되풀이하는 서론이나 형식적인 맺음말 같은 군더더기만 빼세요. 질문과 같은 언어로 답하세요.")
STYLES = {"concise": CONCISE, "sufficient": SUFFICIENT}


def _mock(model: dict, messages: list, max_tokens: int) -> dict:
    if model["id"] == "judge":   # 심판은 YES/NO 형식으로 답해야 한다 (MOCK 에서는 의미 없는 값)
        return {"text": "NO\n[MOCK 심판]", "out_tokens": 5, "truncated": False, "in_tokens": 0}
    words = max(20, int(min(max_tokens, 400) * (0.5 + 0.1 * model["tier"])))   # capped: some models allow 3000 tokens for reasoning
    text = f"[MOCK {model['id']}] " + "예시 응답 " * (words // 3)
    return {"text": text, "out_tokens": words, "truncated": False, "in_tokens": sum(len(m["content"]) for m in messages) // 2}


def call(model: dict, messages: list, max_tokens: int, concise: bool = True, style: str | None = None) -> dict:
    """모델을 불러 {'text', 'out_tokens', 'in_tokens'} 를 돌려준다.
    concise=False 면 지시 없이(기준선). style: 'concise'(기본) | 'sufficient'."""
    if concise:
        messages = [{"role": "system", "content": STYLES.get(style) or CONCISE}] + messages
    if config.MOCK:
        return _mock(model, messages, max_tokens)

    if model["backend"] == "ollama":
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=300, json={
            "model": model["model"], "messages": messages, "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0},
        })
        r.raise_for_status()
        d = r.json()
        return {"text": d["message"]["content"], "truncated": d.get("done_reason") == "length",
                "out_tokens": d.get("eval_count", 0), "in_tokens": d.get("prompt_eval_count", 0)}

    # max_tokens 는 항상 건다 (OpenRouter 는 상한이 없으면 최대 길이만큼 크레딧을 잡아 둔다).
    for attempt in range(4):
        r = requests.post(f"{config.OPENAI_BASE_URL}/chat/completions", timeout=300,
                          headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                          json={"model": model["model"], "messages": messages,
                                "max_tokens": max_tokens, "temperature": 0})
        if r.status_code not in (429, 502, 503) or attempt == 3:
            break
        time.sleep(2 ** (attempt + 1))   # 속도 제한·일시 오류: 기다렸다 다시
    r.raise_for_status()
    d = r.json()
    return {"text": d["choices"][0]["message"]["content"] or "",
            "truncated": d["choices"][0].get("finish_reason") == "length",
            "out_tokens": d["usage"]["completion_tokens"], "in_tokens": d["usage"]["prompt_tokens"]}
