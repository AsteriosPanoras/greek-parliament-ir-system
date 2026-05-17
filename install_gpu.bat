@echo off
REM Installation script για GPU dependencies (CUDA + RAPIDS) - Windows

echo ==========================================
echo GPU Acceleration Setup για IR Project
echo ==========================================
echo.

REM Έλεγχος CUDA
echo Checking CUDA installation...
where nvcc >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] CUDA not found!
    echo Install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads
    pause
    exit /b 1
)

echo [OK] CUDA detected:
nvcc --version | findstr "release"

echo.
echo Checking NVIDIA GPU...
where nvidia-smi >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] nvidia-smi not found!
    echo Install NVIDIA drivers
    pause
    exit /b 1
)

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo.
echo Installing GPU dependencies...
echo.

REM Εγκατάσταση CuPy (CUDA arrays)
echo Installing CuPy...
pip install cupy-cuda12x

REM Εγκατάσταση RAPIDS cuML (GPU ML)
echo.
echo Installing RAPIDS cuML...
pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com

echo.
echo ==========================================
echo [SUCCESS] GPU Setup Complete!
echo ==========================================
echo.
echo Test with:
echo   python extract_keywords_gpu.py
echo.
pause
