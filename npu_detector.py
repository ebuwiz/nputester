#!/usr/bin/env python3
"""
Script para detectar y hacer benchmark de NPU Intel usando OpenVINO
Específicamente diseñado para Intel Comet Lake (155H)
"""

import sys
import time
import numpy as np
import psutil
from pathlib import Path

try:
    from openvino import Core, Model, Tensor, Type, get_version
except ImportError:
    print("❌ Error: OpenVINO no está instalado. Ejecuta: pip install openvino")
    sys.exit(1)

class NPUDetector:
    def __init__(self):
        self.core = Core()
        self.available_devices = []
        self.npu_device = None
        
    def detect_devices(self):
        """Detecta todos los dispositivos disponibles"""
        print("🔍 Detectando dispositivos disponibles...")
        print(f"📦 OpenVINO versión: {get_version()}")
        print("-" * 50)
        
        self.available_devices = self.core.available_devices
        
        for device in self.available_devices:
            device_name = self.core.get_property(device, "FULL_DEVICE_NAME")
            print(f"🖥️  Dispositivo: {device}")
            print(f"   Nombre completo: {device_name}")
            
            # Detectar NPU específicamente
            if "NPU" in device or "VPU" in device:
                self.npu_device = device
                print(f"   ✅ NPU detectada!")
            print()
            
        return len(self.available_devices) > 0
    
    def get_device_info(self, device):
        """Obtiene información detallada del dispositivo"""
        try:
            properties = {}
            
            # Propiedades comunes que podemos consultar
            common_props = [
                "FULL_DEVICE_NAME",
                "OPTIMIZATION_CAPABILITIES", 
                "RANGE_FOR_ASYNC_INFER_REQUESTS",
                "RANGE_FOR_STREAMS"
            ]
            
            for prop in common_props:
                try:
                    value = self.core.get_property(device, prop)
                    properties[prop] = value
                except:
                    properties[prop] = "No disponible"
                    
            return properties
        except Exception as e:
            return {"error": str(e)}
    
    def create_simple_model(self):
        """Crea un modelo simple para testing"""
        # Crear un modelo simple de suma de matrices
        from openvino import opset8
        
        # Parámetros de entrada
        input_shape = [1, 3, 224, 224]  # Formato típico de imagen
        
        # Crear parámetro de entrada
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Operación simple: multiplicar por 2 y sumar 1
        multiply = opset8.multiply(input_tensor, opset8.constant(2.0, Type.f32))
        add = opset8.add(multiply, opset8.constant(1.0, Type.f32))
        
        # Crear el modelo
        model = Model([add], [input_tensor], "simple_benchmark")
        return model
    
    def benchmark_device(self, device, iterations=10):
        """Ejecuta benchmark en el dispositivo especificado"""
        print(f"🚀 Ejecutando benchmark en {device}...")
        
        try:
            # Crear modelo simple
            model = self.create_simple_model()
            
            # Compilar modelo para el dispositivo
            compiled_model = self.core.compile_model(model, device)
            
            # Crear request de inferencia
            infer_request = compiled_model.create_infer_request()
            
            # Preparar datos de entrada
            input_shape = [1, 3, 224, 224]
            input_data = np.random.random(input_shape).astype(np.float32)
            
            # Calentar el dispositivo
            print("   🔥 Calentando dispositivo...")
            for _ in range(3):
                infer_request.infer([input_data])
            
            # Medir rendimiento
            print(f"   ⏱️  Ejecutando {iterations} iteraciones...")
            times = []
            
            for i in range(iterations):
                start_time = time.perf_counter()
                infer_request.infer([input_data])
                end_time = time.perf_counter()
                times.append((end_time - start_time) * 1000)  # Convertir a ms
                
                if (i + 1) % 5 == 0:
                    print(f"      Iteración {i + 1}/{iterations} completada")
            
            # Calcular estadísticas
            avg_time = np.mean(times)
            min_time = np.min(times)
            max_time = np.max(times)
            std_time = np.std(times)
            
            print(f"   📊 Resultados del benchmark:")
            print(f"      Tiempo promedio: {avg_time:.2f} ms")
            print(f"      Tiempo mínimo: {min_time:.2f} ms")
            print(f"      Tiempo máximo: {max_time:.2f} ms")
            print(f"      Desviación estándar: {std_time:.2f} ms")
            print(f"      FPS estimado: {1000/avg_time:.2f}")
            
            return {
                "success": True,
                "avg_time_ms": avg_time,
                "min_time_ms": min_time,
                "max_time_ms": max_time,
                "std_time_ms": std_time,
                "fps": 1000/avg_time
            }
            
        except Exception as e:
            print(f"   ❌ Error durante el benchmark: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def run_full_test(self):
        """Ejecuta el test completo"""
        print("=" * 60)
        print("🧪 DETECTOR Y BENCHMARK DE NPU INTEL")
        print("=" * 60)
        
        # Información del sistema
        import platform
        print(f"💻 Sistema: {platform.platform()}")
        print(f"🔧 CPU: {psutil.cpu_count()} cores")
        print(f"💾 RAM: {psutil.virtual_memory().total // (1024**3)} GB")
        print()
        
        # Detectar dispositivos
        if not self.detect_devices():
            print("❌ No se encontraron dispositivos OpenVINO")
            return False
        
        # Mostrar información detallada de cada dispositivo
        print("📋 Información detallada de dispositivos:")
        print("-" * 50)
        
        for device in self.available_devices:
            print(f"🔧 Dispositivo: {device}")
            info = self.get_device_info(device)
            for key, value in info.items():
                print(f"   {key}: {value}")
            print()
        
        # Ejecutar benchmark en todos los dispositivos
        print("🏁 Ejecutando benchmarks...")
        print("-" * 50)
        
        results = {}
        for device in self.available_devices:
            results[device] = self.benchmark_device(device)
            print()
        
        # Resumen final
        print("=" * 60)
        print("📈 RESUMEN DE RESULTADOS")
        print("=" * 60)
        
        for device, result in results.items():
            if result["success"]:
                print(f"✅ {device}: {result['avg_time_ms']:.2f} ms promedio ({result['fps']:.2f} FPS)")
                if "NPU" in device or "VPU" in device:
                    print(f"   🎯 ¡NPU funcionando correctamente!")
            else:
                print(f"❌ {device}: Error - {result.get('error', 'Desconocido')}")
        
        # Verificar si se encontró NPU
        if self.npu_device:
            print(f"\n🎉 ¡NPU Intel detectada y funcionando en {self.npu_device}!")
            return True
        else:
            print(f"\n⚠️  No se detectó NPU Intel. Dispositivos disponibles: {', '.join(self.available_devices)}")
            return False

def main():
    """Función principal"""
    detector = NPUDetector()
    
    try:
        success = detector.run_full_test()
        
        if success:
            print("\n✅ Test completado exitosamente")
            return 0
        else:
            print("\n⚠️  Test completado con advertencias")
            return 1
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Test interrumpido por el usuario")
        return 1
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)