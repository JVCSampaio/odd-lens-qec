# build_windows.ps1 — Build C++20 lens_qec.dll and run unit tests + verification on Windows
# If PowerShell blocks unsigned scripts, run:
#   powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
# Or run `python scripts/verify_all_2min.py` directly (auto-compiles lens_qec.dll).
$ErrorActionPreference = "Stop"

$cxx = if (Get-Command clang++ -ErrorAction SilentlyContinue) { "clang++" } elseif (Get-Command g++ -ErrorAction SilentlyContinue) { "g++" } else { throw "No C++20 compiler (clang++ or g++) found on PATH." }
Write-Host "[1/3] Compiling C++20 Min-Sum BP + OSD-0 & Exact Distance Certifier ($cxx) -> lens_qec.dll..." -ForegroundColor Cyan
$extra = if ($cxx -eq "g++") { @("-static") } else { @() }
& $cxx -O3 -march=native -std=c++20 -shared @extra -Iinclude src/lens_qec_c_api.cpp -o python/odd_lens_qec/lens_qec.dll
if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }

Write-Host "[2/3] Running unit tests..." -ForegroundColor Green
$env:PYTHONPATH = "python"
python tests/test_qec_suite.py
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }

Write-Host "[3/3] Running end-to-end certification, Stim export & BP+OSD-0 benchmark..." -ForegroundColor Green
python scripts/verify_all_2min.py
if ($LASTEXITCODE -ne 0) { throw "Verification script failed" }
