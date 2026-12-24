# Launch the local Forensic ML Suite web app (FastAPI + Uvicorn on 127.0.0.1:8765)
param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Create it with uv first (see docs/demo-setup.md)."
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
Write-Host "Starting Forensic ML Suite at http://127.0.0.1:$Port/web/index.html" -ForegroundColor Cyan
& $Python -m uvicorn web_api.app:app --host 127.0.0.1 --port $Port
