"""
Script de prueba para la detección de hardware y exportación XML
"""

import sys
import os

def test_hardware_detection():
    """Prueba la detección de hardware"""
    print("🔍 Probando detección de hardware...")
    
    try:
        from hardware_detector import HardwareDetector
        
        detector = HardwareDetector()
        hardware_info = detector.get_complete_hardware_info()
        
        print(f"\n✅ Detección de hardware exitosa!")
        print(f"🔑 Hash del hardware: {hardware_info['hardware_hash']}")
        print(f"💻 CPU: {hardware_info['cpu']['name']}")
        print(f"🎮 GPU: {hardware_info['gpu'][0]['name'] if hardware_info['gpu'] else 'No detectada'}")
        print(f"📱 NPU: {'Detectada' if hardware_info['npu']['detected'] else 'No detectada'} - {hardware_info['npu']['name']}")
        print(f"💾 RAM: {hardware_info['memory']['total_gb']} GB")
        print(f"🏠 Modelo: {hardware_info['system']['manufacturer']} {hardware_info['system']['model_name']}")
        print(f"💻 Tipo: {'Portátil' if hardware_info['system']['is_laptop'] else 'Escritorio'}")
        
        return hardware_info
        
    except Exception as e:
        print(f"❌ Error en detección de hardware: {e}")
        return None

def test_xml_export():
    """Prueba la exportación XML"""
    print("\n📊 Probando exportación XML...")
    
    try:
        from xml_exporter import XMLExporter
        
        # Crear resultados de ejemplo
        sample_results = {
            "Test CNN Ejemplo": {
                "CPU": {
                    "success": True,
                    "compile_time": 25.5,
                    "iterations": 1000,
                    "total_time": 60000,
                    "avg_time": 1.5,
                    "std_time": 0.1,
                    "min_time": 1.2,
                    "max_time": 2.0,
                    "p95_time": 1.8,
                    "p99_time": 1.9,
                    "fps": 666.7,
                    "tops": 8.0,
                    "stability_score": 0.95
                },
                "GPU": {
                    "success": True,
                    "compile_time": 85.2,
                    "iterations": 2000,
                    "total_time": 60000,
                    "avg_time": 0.8,
                    "std_time": 0.05,
                    "min_time": 0.7,
                    "max_time": 1.1,
                    "p95_time": 0.9,
                    "p99_time": 1.0,
                    "fps": 1250.0,
                    "tops": 15.0,
                    "stability_score": 0.98
                },
                "NPU": {
                    "success": True,
                    "compile_time": 150.0,
                    "iterations": 800,
                    "total_time": 60000,
                    "avg_time": 2.0,
                    "std_time": 0.2,
                    "min_time": 1.8,
                    "max_time": 2.5,
                    "p95_time": 2.3,
                    "p99_time": 2.4,
                    "fps": 500.0,
                    "tops": 6.0,
                    "stability_score": 0.92
                }
            },
            "Test Transformer Ejemplo": {
                "CPU": {
                    "success": True,
                    "compile_time": 30.0,
                    "iterations": 500,
                    "total_time": 60000,
                    "avg_time": 3.0,
                    "std_time": 0.3,
                    "min_time": 2.5,
                    "max_time": 4.0,
                    "p95_time": 3.5,
                    "p99_time": 3.8,
                    "fps": 333.3,
                    "tops": 4.0,
                    "stability_score": 0.88
                },
                "GPU": {
                    "success": True,
                    "compile_time": 120.0,
                    "iterations": 1500,
                    "total_time": 60000,
                    "avg_time": 1.2,
                    "std_time": 0.1,
                    "min_time": 1.0,
                    "max_time": 1.5,
                    "p95_time": 1.4,
                    "p99_time": 1.45,
                    "fps": 833.3,
                    "tops": 10.0,
                    "stability_score": 0.96
                }
            },
            "Test Con Error": {
                "error": "Error de ejemplo: Input shape mismatch"
            }
        }
        
        exporter = XMLExporter()
        result = exporter.export_to_xml(sample_results, "test_exports")
        
        if result["export_success"]:
            print(f"✅ Exportación XML exitosa!")
            print(f"📁 Archivo: {result['filename']}")
            print(f"🔑 Hash: {result['hardware_hash']}")
            print(f"📍 Ruta: {result['filepath']}")
            
            # Mostrar contenido del archivo
            print(f"\n📄 Primeras líneas del XML:")
            try:
                with open(result['filepath'], 'r', encoding='utf-8') as f:
                    lines = f.readlines()[:20]
                    for i, line in enumerate(lines, 1):
                        print(f"   {i:2d}: {line.rstrip()}")
                    if len(lines) >= 20:
                        print("   ... (archivo completo)")
            except Exception as e:
                print(f"   ⚠️  No se pudo leer el archivo: {e}")
            
            return result
        else:
            print(f"❌ Error en exportación XML")
            return None
            
    except Exception as e:
        print(f"❌ Error en exportación XML: {e}")
        return None

def explain_hash_generation():
    """Explica cómo se genera el hash"""
    print("\n🔍 EXPLICACIÓN DEL HASH DE HARDWARE:")
    print("=" * 50)
    print("El hash se genera usando SHA-256 de los siguientes componentes:")
    print("1. 🖥️  Nombre del CPU")
    print("2. 🔢 Número de cores del CPU")
    print("3. 🔢 Número de threads del CPU")
    print("4. 🏠 Modelo del ordenador")
    print("5. 🏭 Fabricante del ordenador")
    print("6. 💾 Cantidad total de RAM (GB)")
    print("7. 🎮 Nombre de la GPU principal")
    print("8. 🔐 Número de serie del BIOS")
    print("9. 🔐 Número de serie de la placa base")
    print()
    print("📝 Proceso:")
    print("• Se concatenan todos los valores con '|' como separador")
    print("• Se calcula SHA-256 de la cadena resultante")
    print("• Se toman los primeros 16 caracteres del hash")
    print()
    print("🎯 Propósito:")
    print("• Identificar únicamente cada configuración de hardware")
    print("• Evitar duplicados en la base de datos web")
    print("• Verificar que los resultados pertenecen al hardware reportado")
    print("• Detectar intentos de manipulación de datos")
    print()
    print("🔒 Seguridad:")
    print("• No contiene información personal identificable")
    print("• Solo identifica la configuración del hardware")
    print("• Es prácticamente imposible de falsificar sin el hardware real")

def main():
    """Función principal de prueba"""
    print("🧪 PRUEBA DE DETECCIÓN DE HARDWARE Y EXPORTACIÓN XML")
    print("=" * 60)
    
    # Probar detección de hardware
    hardware_info = test_hardware_detection()
    
    if hardware_info:
        # Probar exportación XML
        export_result = test_xml_export()
        
        if export_result:
            # Explicar generación del hash
            explain_hash_generation()
            
            print(f"\n🎉 ¡Todas las pruebas completadas exitosamente!")
            print(f"🔑 Tu hash de hardware es: {export_result['hardware_hash']}")
            print(f"📁 Archivo XML de prueba: {export_result['filename']}")
        else:
            print(f"\n⚠️  La exportación XML falló")
    else:
        print(f"\n⚠️  La detección de hardware falló")
    
    print(f"\n" + "=" * 60)

if __name__ == "__main__":
    main()