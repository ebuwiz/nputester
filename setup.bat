@echo off
echo ========================================
echo CONFIGURACION DEL ENTORNO NPU TESTER
echo ========================================
echo.

echo 🐍 Creando entorno virtual de Python...
python -m venv npu_env

echo.
echo 📦 Activando entorno virtual...
call npu_env\Scripts\activate.bat

echo.
echo 📥 Instalando dependencias...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ✅ Configuracion completada!
echo.
echo Para usar el script:
echo 1. Activa el entorno: npu_env\Scripts\activate.bat
echo 2. Ejecuta el script: python npu_detector.py
echo.
pause