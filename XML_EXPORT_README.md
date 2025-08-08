# 📊 Sistema de Exportación XML - Intel NPU Tester

## 🎯 Descripción

Este sistema exporta automáticamente los resultados del benchmark y la información completa del hardware a un archivo XML con un hash único que identifica la configuración del hardware.

## 🔧 Componentes

### 1. `hardware_detector.py`
- **Función**: Detecta información completa del hardware del sistema
- **Detecta**:
  - 💻 **CPU**: Modelo, cores, threads, frecuencias, cache, fabricante
  - 🎮 **GPU**: Modelo, memoria, drivers, resolución
  - 📱 **NPU**: Detección de NPU Intel, drivers, estado
  - 💾 **RAM**: Capacidad total, módulos, velocidades, fabricantes
  - 🏠 **Sistema**: Modelo del ordenador, fabricante, BIOS, placa base
  - 💻 **Tipo**: Detecta automáticamente si es portátil o escritorio

### 2. `xml_exporter.py`
- **Función**: Exporta toda la información a XML estructurado
- **Incluye**:
  - Información completa del hardware
  - Resultados detallados del benchmark
  - Resumen por dispositivo (CPU/GPU/NPU)
  - Rankings y comparaciones
  - Metadatos del test

### 3. `test_xml_export.py`
- **Función**: Script de prueba para verificar el sistema
- **Prueba**:
  - Detección de hardware
  - Exportación XML
  - Generación del hash único

## 🔑 Sistema de Hash Único

### ¿Cómo se genera el hash?

El hash se calcula usando **SHA-256** de los siguientes componentes del hardware:

1. 🖥️ **Nombre del CPU**
2. 🔢 **Número de cores del CPU**
3. 🔢 **Número de threads del CPU**
4. 🏠 **Modelo del ordenador**
5. 🏭 **Fabricante del ordenador**
6. 💾 **Cantidad total de RAM (GB)**
7. 🎮 **Nombre de la GPU principal**
8. 🔐 **Número de serie del BIOS**
9. 🔐 **Número de serie de la placa base**

### Proceso de generación:
```
Componentes → Concatenación con "|" → SHA-256 → Primeros 16 caracteres
```

### Ejemplo:
```
Hardware: Intel i7-1365U|10|12|ThinkPad X1|Lenovo|32|Intel Iris Xe|ABC123|DEF456
Hash: a1b2c3d4e5f6g7h8
```

## 🎯 Propósito del Hash

### ✅ **Ventajas**:
- **Identificación única**: Cada configuración de hardware tiene un hash único
- **Anti-duplicados**: Evita subir resultados duplicados a la web
- **Verificación**: La web puede verificar que los resultados pertenecen al hardware reportado
- **Seguridad**: Detecta intentos de manipulación de datos

### 🔒 **Privacidad**:
- **No contiene información personal**
- **Solo identifica la configuración del hardware**
- **No incluye números de serie completos**
- **Es anónimo pero único**

## 📁 Estructura del XML

```xml
<intel_npu_benchmark_report version="1.0" hardware_hash="a1b2c3d4e5f6g7h8">
  <test_metadata>
    <benchmark_version>1.0</benchmark_version>
    <test_duration_seconds>60</test_duration_seconds>
    <total_tests>5</total_tests>
  </test_metadata>
  
  <hardware_information>
    <system>
      <manufacturer>Lenovo</manufacturer>
      <model>ThinkPad X1</model>
      <is_laptop>true</is_laptop>
    </system>
    
    <cpu>
      <name>Intel Core i7-1365U</name>
      <cores>10</cores>
      <threads>12</threads>
    </cpu>
    
    <gpu_devices>
      <gpu index="0">
        <name>Intel Iris Xe Graphics</name>
        <memory>8 GB</memory>
      </gpu>
    </gpu_devices>
    
    <npu>
      <detected>true</detected>
      <name>Intel NPU</name>
    </npu>
    
    <memory>
      <total_gb>32.0</total_gb>
      <modules>
        <module index="0">
          <capacity_gb>16.0</capacity_gb>
          <speed_mhz>4800</speed_mhz>
        </module>
      </modules>
    </memory>
  </hardware_information>
  
  <benchmark_results>
    <device_summary>
      <device name="CPU">
        <avg_tops>10.675</avg_tops>
        <tests_completed>5</tests_completed>
      </device>
    </device_summary>
    
    <detailed_results>
      <test name="Very Large CNN" status="completed">
        <device_result device="CPU">
          <fps>336.9</fps>
          <tops>4.043</tops>
        </device_result>
      </test>
    </detailed_results>
    
    <final_ranking>
      <rank position="1" device="GPU">
        <avg_tops>12.644</avg_tops>
      </rank>
    </final_ranking>
  </benchmark_results>
</intel_npu_benchmark_report>
```

## 🚀 Uso

### 1. **Instalación de dependencias**:
```bash
setup_xml_export.bat
```

### 2. **Ejecutar benchmark con exportación**:
```bash
run_comprehensive_benchmark.bat
```

### 3. **Solo probar exportación**:
```bash
python test_xml_export.py
```

## 📂 Archivos generados

Los archivos XML se guardan en la carpeta `exports/` con el formato:
```
intel_npu_benchmark_{HASH}_{TIMESTAMP}.xml
```

Ejemplo:
```
intel_npu_benchmark_a1b2c3d4e5f6g7h8_20241201_143022.xml
```

## 🌐 Integración Web

### Para la página web:

1. **Validación del hash**:
   - Verificar que el hash coincide con el hardware reportado
   - Detectar intentos de manipulación

2. **Prevención de duplicados**:
   - Usar el hash como identificador único
   - Permitir actualizaciones pero no duplicados

3. **Verificación de integridad**:
   - Comprobar que todos los datos son consistentes
   - Validar rangos de valores esperados

### Ejemplo de validación web:
```javascript
function validateBenchmarkData(xmlData) {
    const hardwareHash = xmlData.hardware_hash;
    const hardwareInfo = xmlData.hardware_information;
    
    // Recalcular hash para verificar integridad
    const calculatedHash = calculateHardwareHash(hardwareInfo);
    
    if (hardwareHash !== calculatedHash) {
        throw new Error("Hash de hardware no válido");
    }
    
    return true;
}
```

## 🔧 Personalización

### Modificar componentes del hash:
Editar la función `generate_hardware_hash()` en `hardware_detector.py`:

```python
def generate_hardware_hash(self, hardware_info):
    hash_components = [
        # Agregar o quitar componentes aquí
        hardware_info["cpu"]["name"],
        # ... más componentes
    ]
    # ...
```

### Cambiar formato XML:
Modificar la función `create_xml_structure()` en `xml_exporter.py`.

## 🐛 Solución de problemas

### Error: "No se pudo importar WMI"
```bash
pip install WMI>=1.5.1
```

### Error: "No se pudo detectar hardware"
- Ejecutar como administrador
- Verificar que WMI esté funcionando

### Error: "No se pudo generar XML"
- Verificar permisos de escritura en la carpeta
- Comprobar espacio en disco

## 📞 Soporte

Para problemas o preguntas sobre el sistema de exportación XML, revisar:
1. Los logs de error en la consola
2. El archivo `test_xml_export.py` para diagnóstico
3. Los permisos de archivo y carpeta