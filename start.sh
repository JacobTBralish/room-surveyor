#!/bin/bash

# Room Surveyor Startup Script

echo "========================================"
echo "Room Vision Analysis Service"
echo "========================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import fastapi" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Check if models are downloaded
if [ ! -d "models" ] || [ -z "$(ls -A models 2>/dev/null)" ]; then
    echo "Downloading models..."
    python scripts/download_models.py
fi

# Create log directory
mkdir -p logs

# Start the service
echo "Starting service on http://localhost:8000"
echo "API documentation: http://localhost:8000/docs"
echo ""
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
