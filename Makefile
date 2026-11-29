.PHONY: demo stop clean

demo:
	@echo "Starting EdgeSight multi-site demo..."
	@mkdir -p logs
	@echo "Starting Docker stack..."
	docker-compose up -d --build
	@sleep 3
	@echo "Docker stack running (mosquitto, influxdb, grafana, fog_subscriber)"
	@echo ""
	@echo "Starting billboard sites in background..."
	@echo "  site_a (webcam + display)..."
	@nohup python3 -m tier1_node.run --source 0 --site billboard_a > logs/site_a.log 2>&1 & echo $$! > logs/site_a.pid
	@if [ -f data/videos/street_b.mp4 ]; then \
		echo "  site_b (video loop)..."; \
		nohup python3 -m tier1_node.run --source data/videos/street_b.mp4 --site billboard_b > logs/site_b.log 2>&1 & echo $$! > logs/site_b.pid; \
	else \
		echo "  site_b: data/videos/street_b.mp4 not found, skipping"; \
	fi
	@if [ -f data/videos/street_c.mp4 ]; then \
		echo "  site_c (video loop)..."; \
		nohup python3 -m tier1_node.run --source data/videos/street_c.mp4 --site billboard_c > logs/site_c.log 2>&1 & echo $$! > logs/site_c.pid; \
	else \
		echo "  site_c: data/videos/street_c.mp4 not found, skipping"; \
	fi
	@if [ -f data/videos/traffic.mp4 ]; then \
		echo "  site_traffic (traffic video)..."; \
		nohup python3 -m tier1_node.run --source data/videos/traffic.mp4 --site site_traffic > logs/site_traffic.log 2>&1 & echo $$! > logs/site_traffic.pid; \
	else \
		echo "  site_traffic: data/videos/traffic.mp4 not found, skipping"; \
	fi
	@sleep 2
	@echo ""
	@echo "Demo running! Logs in logs/*.log"
	@echo "Grafana: http://localhost:3000 (admin/admin)"
	@echo "Run: make stop  to stop all services"

stop:
	@echo "Stopping all services..."
	@for pidfile in logs/*.pid; do \
		if [ -f "$$pidfile" ]; then \
			pid=$$(cat "$$pidfile"); \
			if ps -p $$pid > /dev/null 2>&1; then \
				echo "Killing process $$pid"; \
				kill $$pid 2>/dev/null || true; \
			fi; \
			rm -f "$$pidfile"; \
		fi; \
	done
	docker-compose down
	@echo "Stopped."

clean:
	@echo "Cleaning up..."
	@$(MAKE) stop
	docker-compose down -v
	rm -rf logs/ tier1_node/*.db tier1_node/bandit_sim.db
	@echo "Cleaned."
