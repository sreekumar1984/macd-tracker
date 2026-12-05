#!/bin/bash

# Navigate to the project directory
cd "$(dirname "$0")"

# Pull latest changes from git
echo "=========================================================="
echo "🔄 Pulling latest changes from Git..."
echo "=========================================================="
git pull

echo "=========================================================="
echo "📦 Setting up isolated environment for MACD Momentum Tracker..."
echo "=========================================================="

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment 'venv'..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies (requirements.txt)..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
pip install -r /Users/sree/options-oi-tracker/requirements.txt -q

echo "=========================================================="
echo "🧹 Checking for existing server on port 8080..."
echo "=========================================================="
EXISTING_PIDS=$(lsof -ti :8080 2>/dev/null || true)
if [ -n "$EXISTING_PIDS" ]; then
    echo "Stopping stale process(es) on port 8080: $EXISTING_PIDS"
    kill $EXISTING_PIDS 2>/dev/null || true
    for _ in 1 2 3 4 5; do
        sleep 1
        if ! lsof -ti :8080 >/dev/null 2>&1; then
            break
        fi
    done
    REMAINING_PIDS=$(lsof -ti :8080 2>/dev/null || true)
    if [ -n "$REMAINING_PIDS" ]; then
        echo "Force stopping remaining process(es) on port 8080: $REMAINING_PIDS"
        kill -9 $REMAINING_PIDS 2>/dev/null || true
        sleep 1
    fi
fi

echo "=========================================================="
echo "🧹 Checking for existing Options OI server on port 8000..."
echo "=========================================================="
EXISTING_OI_PIDS=$(lsof -ti :8000 2>/dev/null || true)
if [ -n "$EXISTING_OI_PIDS" ]; then
    echo "Stopping stale Options OI process(es) on port 8000: $EXISTING_OI_PIDS"
    kill $EXISTING_OI_PIDS 2>/dev/null || true
    sleep 1
fi

echo "=========================================================="
echo "📈 Starting Options OI Tracker (will open browser for login)..."
echo "=========================================================="
uvicorn backend:app --app-dir /Users/sree/options-oi-tracker --port 8000 &
OI_PID=$!
trap "kill $OI_PID 2>/dev/null || true" EXIT

echo "=========================================================="
echo "🚀 Starting MACD Momentum Tracker Daemon..."
echo "=========================================================="
# Run the tracker
python -u tracker.py
