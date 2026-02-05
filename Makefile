.PHONY: dev start test clean install models analyze help

# Default target
help:
	@echo "RoomSurveyor Commands:"
	@echo ""
	@echo "  make dev        - Start development server with hot reload"
	@echo "  make start      - Start production server"
	@echo "  make test       - Run tests"
	@echo "  make install    - Install dependencies"
	@echo "  make models     - Download AI models"
	@echo "  make analyze    - Analyze test images"
	@echo "  make clean      - Clean cache and temp files"
	@echo ""

# Start dev server (like npm run dev)
dev:
	python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Start production server (like npm start)
start:
	python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run tests (like npm test)
test:
	pytest tests/ -v

# Install dependencies (like npm install)
install:
	pip install -r requirements.txt

# Download models
models:
	python3 scripts/download_models.py

# Analyze test images
analyze:
	./analyze_images.sh ./test_images

# Clean cache files (like npm run clean)
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleaned cache files"
