@echo off
echo ========================================
echo CONFIGURACION DE EXPORTACION XML
echo ========================================
echo.

echo 📦 Activando entorno virtual...
call npu_env\Scripts\activate.bat

echo.
echo 📥 Instalando dependencias adicionales...
pip install py-cpuinfo>=9.0.0
pip install WMI>=1.5.1

echo.
echo 🧪 Probando detección de hardware y exportación XML...
python test_xml_export.py

echo.
echo ✅ Configuración completada!
echo.
pause