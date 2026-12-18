#!/usr/bin/env bash
# 서버와 공개 링크를 켠다.  ./serve.sh        (끄기: ./serve.sh stop)
# 채팅 화면: 아래에 출력되는 https://....trycloudflare.com  (비밀번호는 .env 의 GR_PASSWORD)
# 이 PC 가 켜져 있고 잠들지 않아야 한다. 터널을 다시 켜면 주소가 바뀐다.
cd "$(dirname "$0")"  # 모드·에코 단계는 .env 의 GR_MODE, GR_ECO_LEVEL 을 따른다
mkdir -p logs
pkill -f "uvicorn app:app --host 127.0.0.1 --port 8000" 2>/dev/null
pkill -f "cloudflared tunnel --url http://127.0.0.1:8000" 2>/dev/null
[ "$1" = "stop" ] && { echo "stopped"; exit 0; }
sleep 1
GR_DB="$PWD/green_router.db" nohup setsid .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 >> logs/server.log 2>&1 &
: > logs/tunnel.log
nohup setsid bin/cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate >> logs/tunnel.log 2>&1 &
for i in $(seq 60); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' logs/tunnel.log | head -1)
  [ -n "$URL" ] && curl -s -m 2 http://127.0.0.1:8000/report >/dev/null && break
  sleep 1
done
echo "local : http://localhost:8000"
echo "public: ${URL:-(터널 주소를 아직 못 받았습니다. logs/tunnel.log 확인)}"
