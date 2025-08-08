@echo off
echo ========================================
echo TEST SIMPLIFICADO NPU INTEL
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
echo 🧪 Ejecutando test simplificado...
python simple_npu_test.py

echo.
echo ✅ Test completado. Presiona cualquier tecla para salir...
pause