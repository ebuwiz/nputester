@echo off
echo ========================================
echo TEST HUGGING FACE + NPU INTEL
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
echo 📥 Instalando dependencias adicionales...
pip install -r requirements.txt

echo.
echo 🤖 Ejecutando test de Hugging Face...
python hf_npu_test.py

echo.
echo ✅ Test completado. Presiona cualquier tecla para salir...
pause