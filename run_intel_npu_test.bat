@echo off
echo ========================================
echo TEST ESPECÍFICO NPU INTEL
echo ========================================
echo.

if not exist "npu_env" (
    echo ❌ Entorno virtual no encontrado. Ejecuta setup.bat primero.
    pause
    exit /b 1
)

echo 📦 Activando entorno virtual...
call npu_env\Scripts\activate.bat

echo.
echo 🔧 Instalando dependencias necesarias...
pip install opencv-python --quiet

echo.
echo 🎯 Ejecutando test específico para NPU Intel...
echo    - CNN optimizada para NPU
echo    - Operaciones matriciales
echo    - Red tipo MobileNet
echo.

python intel_npu_specific_test.py

echo.
echo ✅ Test completado. Presiona cualquier tecla para salir...
pause