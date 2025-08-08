# NPU Tester - Detector de NPU Intel

Este proyecto detecta y hace benchmark de la NPU (Neural Processing Unit) de Intel, específicamente diseñado para Intel Comet Lake (155H).

## 🚀 Inicio Rápido

### Opción 1: Configuración Automática (Recomendada)
```bash
# Ejecutar configuración automática
setup.bat

# Ejecutar el test
run_test.bat
```

### Opción 2: Configuración Manual
```bash
# Crear entorno virtual
python -m venv npu_env

# Activar entorno virtual
npu_env\Scripts\activate.bat

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el script
python npu_detector.py
```

## 📋 Requisitos

- Python 3.8 o superior
- Windows 10/11
- Intel Comet Lake (155H) con NPU
- Drivers de Intel actualizados

## 🔧 Funcionalidades

- ✅ Detección automática de dispositivos OpenVINO
- ✅ Identificación específica de NPU Intel
- ✅ Benchmark de rendimiento
- ✅ Información detallada del sistema
- ✅ Métricas de rendimiento (latencia, FPS)

## 📊 Salida del Test

El script proporciona:
- Lista de dispositivos detectados
- Información detallada de cada dispositivo
- Benchmark de rendimiento en cada dispositivo
- Confirmación de funcionamiento de la NPU

## 🐛 Solución de Problemas

### NPU no detectada
- Verificar que los drivers de Intel estén actualizados
- Asegurar que OpenVINO soporte tu versión de NPU
- Verificar en el Administrador de dispositivos que la NPU esté habilitada

### Error de instalación de OpenVINO
- Actualizar pip: `pip install --upgrade pip`
- Instalar manualmente: `pip install openvino --upgrade`

### Problemas de rendimiento
- Cerrar aplicaciones innecesarias
- Verificar que el sistema no esté en modo de ahorro de energía
- Asegurar que la NPU no esté siendo utilizada por otras aplicaciones

## 📝 Archivos del Proyecto

- `npu_detector.py` - Script principal de detección y benchmark
- `requirements.txt` - Dependencias de Python
- `setup.bat` - Configuración automática del entorno
- `run_test.bat` - Ejecución rápida del test
- `README.md` - Esta documentación

## 🔍 Interpretación de Resultados

### Resultados Exitosos
- ✅ NPU detectada y funcionando
- Tiempos de inferencia bajos (< 50ms típicamente)
- FPS alto (> 20 FPS)

### Posibles Problemas
- ❌ NPU no detectada: Problema de drivers o hardware
- ⚠️ Tiempos altos: Posible problema de configuración
- 🐛 Errores de inferencia: Incompatibilidad de modelo

## 📞 Soporte

Si encuentras problemas:
1. Verifica que tu hardware sea compatible
2. Actualiza los drivers de Intel
3. Revisa los logs de error del script
4. Consulta la documentación de OpenVINO