# Launch Smart Agri RAG in strict offline mode
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:SMART_AGRI_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# Check if local Ollama is running and pick first model if OLLAMA_MODEL isn't set
if (-not $env:OLLAMA_MODEL) {
    try {
        $resp = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 2
        if ($resp.models -and $resp.models.Count -gt 0) {
            $env:OLLAMA_MODEL = $resp.models[0].name
            Write-Host "Using local Ollama model: $($env:OLLAMA_MODEL)" -ForegroundColor Green
        } else {
            Write-Host "Ollama running with no pulled models; using offline extractive summary." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "Ollama not detected on localhost:11434; using offline extractive summary." -ForegroundColor Yellow
    }
}

Write-Host "Starting Smart Agri RAG (Strict Offline Mode)..." -ForegroundColor Cyan
streamlit run app.py
