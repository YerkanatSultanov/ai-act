#!/bin/bash
# Скрипт подготовки демо-окружения.
# Запускать за 1 час до показа.
# Usage: ./scripts/prepare_demo.sh

set -e

# Цвета для вывода
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

cd "$(dirname "$0")/.."

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Подготовка демо для презентации${NC}"
echo -e "${BLUE}========================================${NC}"
echo

# 1. Проверка Docker
echo -e "${YELLOW}[1/6]${NC} Проверка Docker..."
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker не запущен. Запустите Docker Desktop и повторите.${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Docker работает${NC}"
echo

# 2. Чистый старт
echo -e "${YELLOW}[2/6]${NC} Очистка старых контейнеров..."
docker compose down 2>&1 | tail -3
echo -e "${GREEN}✅ Очищено${NC}"
echo

# 3. Сборка образов
echo -e "${YELLOW}[3/6]${NC} Сборка образов (это может занять 3-5 минут)..."
docker compose build 2>&1 | tail -5
echo -e "${GREEN}✅ Образы собраны${NC}"
echo

# 4. Запуск стека
echo -e "${YELLOW}[4/6]${NC} Запуск стека..."
docker compose up -d
echo -e "${GREEN}✅ Контейнеры стартуют${NC}"
echo

# 5. Ожидание готовности
echo -e "${YELLOW}[5/6]${NC} Ожидание готовности сервисов..."
echo -n "  Postgres "
for i in {1..30}; do
    if docker compose exec -T db pg_isready -U postgres > /dev/null 2>&1; then
        echo -e "${GREEN}готов${NC}"
        break
    fi
    echo -n "."
    sleep 2
done

echo -n "  init (ETL + train) "
for i in {1..120}; do
    STATUS=$(docker compose ps init --format json 2>/dev/null | grep -o '"State":"[^"]*"' | head -1 | cut -d'"' -f4)
    if [ "$STATUS" = "exited" ]; then
        EXIT_CODE=$(docker compose ps init --format json 2>/dev/null | grep -o '"ExitCode":[0-9]*' | head -1 | cut -d':' -f2)
        if [ "$EXIT_CODE" = "0" ]; then
            echo -e "${GREEN}готов${NC}"
            break
        else
            echo -e "${RED}упал (exit=$EXIT_CODE)${NC}"
            docker compose logs init --tail=20
            exit 1
        fi
    fi
    echo -n "."
    sleep 3
done

echo -n "  API "
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo -e "${GREEN}готов${NC}"
        break
    fi
    echo -n "."
    sleep 2
done

echo -n "  Dashboard "
for i in {1..30}; do
    if curl -s http://localhost:8501 > /dev/null 2>&1; then
        echo -e "${GREEN}готов${NC}"
        break
    fi
    echo -n "."
    sleep 2
done
echo

# 6. Финальная проверка
echo -e "${YELLOW}[6/6]${NC} Smoke-проверка эндпоинтов..."

HEALTH=$(curl -s http://localhost:8000/health | python3 -c "import sys,json; print(json.load(sys.stdin).get('connected', False))" 2>/dev/null)
echo "  /health → connected: $HEALTH"

curl -s -X POST http://localhost:8000/api/train > /tmp/train.json 2>&1
ACC=$(python3 -c "import json; d=json.load(open('/tmp/train.json')); print(d.get('metrics',{}).get('accuracy','?'))" 2>/dev/null)
echo "  /api/train → accuracy: $ACC"

curl -s http://localhost:8000/api/risk-score > /tmp/risk.json 2>&1
SCORE=$(python3 -c "import json; d=json.load(open('/tmp/risk.json')); print(d.get('assessment',{}).get('overall_score','?'))" 2>/dev/null)
EU=$(python3 -c "import json; d=json.load(open('/tmp/risk.json')); print(d.get('assessment',{}).get('eu_ai_act_class','?'))" 2>/dev/null)
echo "  /api/risk-score → score: $SCORE"
echo "  /api/risk-score → EU AI Act: $EU"

echo
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}✅ Демо-окружение готово к защите!${NC}"
echo -e "${BLUE}========================================${NC}"
echo
echo "Откройте в браузере:"
echo -e "  ${BLUE}Streamlit:${NC} http://localhost:8501"
echo -e "  ${BLUE}Swagger:  ${NC} http://localhost:8000/docs"
echo -e "  ${BLUE}MLflow:   ${NC} http://localhost:5000  (если запущен)"
echo
echo "Если что-то не работает — см. docs/DEFENSE_PLAN.md → Backup-план"
