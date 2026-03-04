SHELL := /bin/bash

.PHONY: setup data train api ui demo

setup:
	python3 -m venv training/.venv
	training/.venv/bin/python -m pip install --upgrade pip
	training/.venv/bin/pip install -r training/requirements.txt
	python3 -m venv backend/.venv
	backend/.venv/bin/python -m pip install --upgrade pip
	backend/.venv/bin/pip install -r backend/requirements.txt
	python3 -m venv frontend/.venv
	frontend/.venv/bin/python -m pip install --upgrade pip
	frontend/.venv/bin/pip install -r frontend/requirements.txt

data:
	training/.venv/bin/python training/generate_data.py

train:
	training/.venv/bin/python training/train_models.py

api:
	cd backend && ../backend/.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

ui:
	cd frontend && ../frontend/.venv/bin/streamlit run streamlit_app.py --server.port 8501

demo: data train
	@echo "Demo assets are ready."
	@echo "Start API in terminal 1:"
	@echo "  make api"
	@echo "Start UI in terminal 2:"
	@echo "  make ui"
