.PHONY: install test smoke experiment report figures sdn-install sdn-up sdn-down live docker-up docker-live docker-down

install:
	pip install -e ".[dev]"

test:
	pytest -q

smoke:
	ttgov experiment -c configs/default.yaml -c configs/smoke.yaml

experiment:
	ttgov experiment -c configs/default.yaml --workers $${WORKERS:-4}

report:
	ttgov report runs/sdn_iot_two_timescale

figures:
	ttgov figures runs/sdn_iot_two_timescale

sdn-install:
	sudo bash sdn/install_ubuntu.sh

sdn-up:
	sudo bash sdn/run_stack.sh

sdn-down:
	sudo bash sdn/stop_stack.sh

live:
	/opt/ttgov/agent/bin/ttgov experiment -c configs/default.yaml -c configs/live.yaml --modes proposed

docker-up:
	docker compose up -d --build ryu mininet

docker-live:
	docker compose --profile live up --build agent

docker-down:
	docker compose --profile live --profile sim down
