@echo off
echo ========================================
echo   BENCHMARK EXTENSO INTEL: CPU vs iGPU vs NPU
echo ========================================
echo.
echo 🚀 Iniciando benchmark comprensivo EXTENDIDO con TOPS...
echo 📊 Tests incluidos (1 minuto cada uno por dispositivo):
echo    - CNN Muy Grande (224x224, ~12 GFLOPS)
echo    - Computación Pesada (MLP 2048->4096->..., ~67 MFLOPS)
echo    - CNN Mediana (64x64, ~2 GFLOPS)
echo    - Batch Processing Grande (32 muestras, ~16 GFLOPS)
echo    - Transformer Grande (seq=128, dim=512, ~1.5 GFLOPS)
echo.
echo ⚡ NUEVAS CARACTERÍSTICAS:
echo    - Cálculo de TOPS (Tera Operations Per Second)
echo    - Comparación con especificaciones oficiales Intel
echo    - Progreso optimizado (sin sobreescribir líneas)
echo    - Estadísticas más detalladas
echo.
echo ⏱️  Tiempo estimado: 15-25 minutos TOTAL
echo    (5-8 minutos por dispositivo)
echo.
echo ⚠️  ADVERTENCIA: Este es un benchmark MUY extenso
echo    Asegúrate de tener tiempo suficiente
echo.

echo 🔧 Activando entorno virtual...
call venv\Scripts\activate.bat

echo 🚀 Ejecutando benchmark comprensivo extendido...
python intel_comprehensive_benchmark.py

echo.
echo ✅ Benchmark comprensivo extendido completado!
pause