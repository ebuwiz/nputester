@echo off
echo ========================================
echo TEST NPU INTEL SIMPLIFICADO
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
echo 🎯 Ejecutando test simplificado para NPU Intel...
echo    - Operaciones matriciales optimizadas
echo    - Convoluciones simples
echo.

python intel_npu_simple_test.py

echo.
echo ✅ Test completado. Presiona cualquier tecla para salir...
pause