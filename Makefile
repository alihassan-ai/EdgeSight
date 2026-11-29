# EdgeSight — one-command demo.  make demo | make stop | make test | make smoke
PY      ?= .venv/bin/python
SITES   ?= site_a site_b site_c site_traffic
SENSORS ?= site_c
COMPOSE ?= docker compose

.PHONY: demo stop up down provision nodes sensors smoke test cov clean-logs status

provision:
	@$(PY) -m scripts.provision
	@[ -f certs/server.crt ] || bash scripts/gen_certs.sh
	@$(PY) -m scripts.gen_mqtt_auth

up: provision
	@mkdir -p logs data/ota models/forecaster
	$(COMPOSE) up -d --build
	@docker kill -s HUP edgesight-mosquitto >/dev/null 2>&1 || true   # reload passwd/acl
	@echo "waiting for InfluxDB..."; for i in $$(seq 1 60); do \
	  [ "$$(docker inspect -f '{{.State.Health.Status}}' edgesight-influxdb 2>/dev/null)" = healthy ] && break; sleep 1; done

nodes:
	@mkdir -p logs
	@for s in $(SITES); do \
	  if [ -f logs/$$s.pid ] && ps -p $$(cat logs/$$s.pid) >/dev/null 2>&1; then echo "  $$s already running"; continue; fi; \
	  nohup $(PY) -m tier1_node.run --site $$s > logs/$$s.log 2>&1 & echo $$! > logs/$$s.pid; \
	  echo "  started $$s (pid $$(cat logs/$$s.pid))"; done

sensors:
	@for s in $(SENSORS); do \
	  nohup $(PY) -m tier0_esp32.sim_sensor --site $$s --pattern demo > logs/sensor_$$s.log 2>&1 & echo $$! > logs/sensor_$$s.pid; \
	  echo "  tier0 sensor sim for $$s"; done

demo: up nodes sensors
	@echo ""; echo "EdgeSight running. Grafana: http://localhost:3000 (admin / GF_ADMIN_PASSWORD in .env)"
	@echo "Logs: logs/*.log   Stop: make stop"

stop:
	@for f in logs/*.pid; do [ -f "$$f" ] || continue; p=$$(cat $$f); \
	  if ps -p $$p >/dev/null 2>&1; then kill $$p 2>/dev/null; echo "  stopped $$(basename $$f .pid)"; fi; rm -f $$f; done
	@sleep 2
	$(COMPOSE) --profile fl down

status:
	@$(COMPOSE) ps; for f in logs/*.pid; do [ -f "$$f" ] && (ps -p $$(cat $$f) >/dev/null && echo "UP   $$f" || echo "DOWN $$f"); done; true

smoke:
	bash scripts/smoke_test.sh

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m pytest -q --cov=common --cov=tier1_node --cov=tier2_fog --cov=tier3_cloud --cov=tier0_esp32 \
	  --cov-report=term > results/coverage.txt; tail -25 results/coverage.txt
