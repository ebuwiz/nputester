@echo off
echo ========================================
echo TEST FINAL INTEL: CPU vs iGPU vs NPU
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
echo 🎯 Ejecutando benchmark completo Intel...
echo    💻 CPU Intel
echo    🎮 iGPU Intel Arc (si está disponible)
echo    📱 NPU Intel (si está disponible)
echo.
echo 🧪 Tests incluidos:
echo    - Multiplicaciones matriciales
echo    - Perceptrón multicapa (MLP)
echo    - Operaciones elemento a elemento
echo.

python intel_npu_final_test.py

echo.
echo ✅ Test completado. Presiona cualquier tecla para salir...
pause