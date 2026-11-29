.PHONY: demo stop clean

demo:
	@echo "Starting EdgeSight multi-site demo..."
	docker-compose up -d --build
	@echo "Docker stack running (mosquitto, influxdb, grafana, fog_subscriber)"
	@echo ""
	@echo "Starting billboard sites..."
	@echo "  site_a (webcam + display): python -m tier1_node.run --source 0 --site billboard_a"
	@echo "  site_b (video loop): python -m tier1_node.run --source data/videos/street_b.mp4 --site billboard_b"
	@echo "  site_c (video loop): python -m tier1_node.run --source data/videos/street_c.mp4 --site billboard_c"
	@echo "  site_traffic (traffic video): python -m tier1_node.run --source data/videos/traffic.mp4 --site site_traffic"
	@echo ""
	@echo "NOTE: Video files must be in data/videos/ (street_b.mp4, street_c.mp4, traffic.mp4)"
	@echo "Run: make stop  to stop all services"
	@echo "Grafana: http://localhost:3000 (admin/admin)"

stop:
	@echo "Stopping all services..."
	docker-compose down
	@echo "Stopped."

clean:
	@echo "Cleaning up..."
	docker-compose down -v
	rm -f tier1_node/*.db tier1_node/bandit_sim.db
	@echo "Cleaned."
