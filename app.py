"""FastAPI 서버. 실행: uvicorn app:app --host 0.0.0.0 --port 8000

GET  /                     채팅 화면 (팀 실사용·재요청 수집용)
GET  /dashboard            절감 집계를 보여주는 한 장짜리 화면
POST /v1/chat/completions  OpenAI 호환 형태. 응답에 green_router 필드로 결정과 절감량이 붙는다.
POST /feedback/escalate    '다시 답변': 사다리에서 한 단계 위 모델로
POST /feedback/ok          '충분해요': 마지막 답이 충분했다는 신호
POST /route                결정만 보기 (모델 호출 없음)
GET  /report               ESG 리포트용 집계 (JSON)

GR_PASSWORD 를 설정하면 POST 요청에 X-GR-Password 헤더가 필요하다.
"""
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import config
import service

app = FastAPI(title="Green Router MVP")


def auth(x_gr_password: str | None = Header(default=None)):
    if config.PASSWORD and x_gr_password != config.PASSWORD:
        raise HTTPException(401, "비밀번호가 필요합니다.")


class ChatIn(BaseModel):
    messages: list[dict]
    threshold: float | None = None
    user: str | None = None


class RouteIn(BaseModel):
    question: str
    threshold: float | None = None


class EscalateIn(BaseModel):
    request_id: int
    messages: list[dict]


class OkIn(BaseModel):
    request_id: int


@app.post("/v1/chat/completions", dependencies=[Depends(auth)])
def chat(body: ChatIn):
    try:
        r = service.chat(body.messages, body.threshold, (body.user or "").strip()[:40] or None)
    except Exception as e:      # 모델 호출 실패 등
        raise HTTPException(502, f"{type(e).__name__}: {str(e)[:200]}")
    return {
        "id": f"gr-{r['request_id']}", "object": "chat.completion", "model": r["decision"]["chosen"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": r["text"]}}],
        "usage": {"prompt_tokens": r["usage"]["in_tokens"], "completion_tokens": r["usage"]["out_tokens"]},
        "green_router": {k: r[k] for k in ("request_id", "decision", "actual", "saved", "wh_source",
                                           "cost_usd", "baseline_cost_usd")},
    }


@app.post("/route")
def route(body: RouteIn):
    return service.route_only(body.question, body.threshold)


@app.post("/feedback/ok", dependencies=[Depends(auth)])
def ok(body: OkIn):
    service.mark_ok(body.request_id)
    return {"ok": True}


@app.post("/feedback/escalate", dependencies=[Depends(auth)])
def escalate(body: EscalateIn):
    try:
        r = service.escalate(body.request_id, body.messages)
    except Exception as e:
        raise HTTPException(502, f"{type(e).__name__}: {str(e)[:200]}")
    return r or {"text": None, "at_top": True, "detail": "이미 가장 높은 단계(기준선 모델)의 답입니다."}


@app.get("/report")
def report():
    return service.report()


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>Green Router 리포트</title>
<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 16px;color:#17211B}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}
.n{font-size:28px;font-weight:800;color:#1F6B4A}</style>
<h1>Green Router 리포트</h1><p><a href='/'>← 채팅으로</a></p><p id="s">불러오는 중</p><table id="t"></table>
<script>
fetch('/report').then(r=>r.json()).then(d=>{
 if(!d.requests){document.getElementById('s').textContent='아직 기록이 없습니다.';return}
 const f=(x,n=2)=>x.toFixed(n);
 document.getElementById('s').innerHTML='질문 '+d.requests+'건 · 전력 절감률 <span class="n">'+f(d.saving_rate*100,1)+'%</span>';
 const rows=[['절감 전력 (시설 기준)',f(d.saved.facility_wh)+' Wh'],['절감 탄소',f(d.saved.carbon_g)+' g'],
 ['절감 물',f(d.saved.water_ml)+' mL'],['재요청한 질문 비율',f(d.escalation_rate*100,1)+'%'],['재요청 횟수 (100건당)',f(d.retries_per_100,1)],['‘충분해요’를 누른 비율',f(d.satisfied_rate*100,1)+'%'],
 ['가격 기준 라우터와 선택이 달랐던 비율',f(d.differs_from_price_router*100,1)+'%'],
 ['추정값 비율 (실측 아님)',f(d.estimated_share*100,0)+'%'],
 ['계수','PUE '+d.coefficients.pue+' · 배출계수 '+d.coefficients.ef_kg_per_kwh+' · WUE '+d.coefficients.wue_l_per_kwh+' ('+d.coefficients.version+')']];
 rows.push(['비용 (실제 / 기준 모델이었다면)','$'+f(d.cost_usd,4)+' / $'+f(d.baseline_cost_usd,4)+' · 절감 '+f(d.cost_saving_rate*100,1)+'%']);
 if(d.learning){const L=d.learning; rows.push(['학습 라우터','버전 '+L.version+' · 반영한 사용자 반응 '+L.interactions_learned+'건 · 에코 단계 '+L.eco_level+' · 탐색 '+f(d.explored_share*100,0)+'%']);
  for(const [k,v] of Object.entries(L.kinds)) rows.push(['· '+k+' ('+v.requests+'건)','고르는 모델 '+(L.plan[k]||'-')+' · 가격 라우터라면 '+(L.price_router_plan[k]||'-')]);}
 for(const [k,v] of Object.entries(d.by_style||{})) rows.push(['답변 지시 '+k+' ('+v.requests+'건)','재요청 '+f(v.retried_share*100,0)+'% · 충분해요 '+f(v.satisfied_share*100,0)+'% · 평균 '+f(v.mean_out_tokens,0)+'토큰 · 절감 '+f(v.saving_rate*100,0)+'%']);
 document.getElementById('t').innerHTML=rows.map(r=>'<tr><th>'+r[0]+'</th><td>'+r[1]+'</td></tr>').join('');
});
</script></html>"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return PAGE


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "static", "chat.html"), encoding="utf-8") as f:
        return f.read().replace("__NEEDS_PASSWORD__", "true" if config.PASSWORD else "false")
