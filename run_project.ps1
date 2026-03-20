# Run ClinicalLens Project
Write-Host "Starting ClinicalLens backend and frontend..." -ForegroundColor Cyan

# Set PYTHONPATH
$env:PYTHONPATH = "e:\project\NLP_Medical Note Classifier"

# Kill existing processes if any
Write-Host "Cleaning up old processes..."
Stop-Process -Name "python" -Force -ErrorAction SilentlyContinue

# Start FastAPI Backend
Write-Host "Launching Backend (FastAPI)..."
Start-Process python -ArgumentList "-m", "uvicorn", "src.api.main:app", "--port", "8000", "--host", "127.0.0.1"

# Start Streamlit Frontend
Write-Host "Launching Frontend (Streamlit)..."
Start-Process python -ArgumentList "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501"

Write-Host "All components started! Wait a moment for ML models to load." -ForegroundColor Green
Write-Host "Dashboard: http://localhost:8501" -ForegroundColor Yellow
Write-Host "API Docs: http://localhost:8000/docs" -ForegroundColor Yellow
