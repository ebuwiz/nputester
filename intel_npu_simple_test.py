#!/usr/bin/env python3
"""
Test específico simplificado para NPU Intel
Enfocado en operaciones que funcionan bien en NPU
"""

import os
import sys
import time
import numpy as np

try:
    from openvino import Core, Model, Tensor, Type, opset8
except ImportError as e:
    print(f"❌ Error: Falta OpenVINO: {e}")
    sys.exit(1)

class SimpleNPUTester:
    def __init__(self):
        self.core = Core()
        self.npu_available = "NPU" in self.core.available_devices
        
    def create_matrix_model(self):
        """Crea un modelo simple de multiplicaciones matriciales"""
        print("🏗️  Creando modelo de operaciones matriciales...")
        
        input_shape = [1, 256]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Red neuronal simple con multiplicaciones matriciales
        weights1 = opset8.constant(np.random.randn(256, 128).astype(np.float32), Type.f32)
        mm1 = opset8.matmul(input_tensor, weights1, False, False)
        relu1 = opset8.relu(mm1)
        
        weights2 = opset8.constant(np.random.randn(128, 64).astype(np.float32), Type.f32)
        mm2 = opset8.matmul(relu1, weights2, False, False)
        relu2 = opset8.relu(mm2)
        
        weights3 = opset8.constant(np.random.randn(64, 10).astype(np.float32), Type.f32)
        output = opset8.matmul(relu2, weights3, False, False)
        
        model = Model([output], [input_tensor], "matrix_ops")
        return model
    
    def create_simple_conv_model(self):
        """Crea un modelo convolucional muy simple"""
        print("🏗️  Creando modelo convolucional simple...")
        
        input_shape = [1, 3, 32, 32]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Una sola convolución seguida de pooling promedio
        conv_weights = opset8.constant(
            np.random.randn(16, 3, 3, 3).astype(np.float32),
            Type.f32
        )
        conv = opset8.convolution(
            input_tensor,
            conv_weights,
            strides=[1, 1],
            pads_begin=[1, 1],
            pads_end=[1, 1],
            dilations=[1, 1]
        )
        relu = opset8.relu(conv)
        
        # Pooling promedio (más simple que max_pool)
        avg_pool = opset8.avg_pool(
            relu,
            strides=[2, 2],
            pads_begin=[0, 0],
            pads_end=[0, 0],
            kernel_shape=[2, 2],
            exclude_pad=True
        )
        
        # Flatten simple
        flatten = opset8.reshape(
            avg_pool,
            opset8.constant([1, -1], Type.i32),
            special_zero=False
        )
        
        # Clasificación directa (sin global average pooling)
        fc_weights = opset8.constant(np.random.randn(3136, 5).astype(np.float32), Type.f32)  # 16*14*14 = 3136
        output = opset8.matmul(flatten, fc_weights, False, False)
        
        model = Model([output], [input_tensor], "simple_conv")
        return model
    
    def benchmark_model(self, model, input_data, model_name):
        """Hace benchmark del modelo en CPU y NPU"""
        print(f"\n🚀 Benchmarking {model_name}...")
        
        devices_to_test = ["CPU"]
        if self.npu_available:
            devices_to_test.append("NPU")
        
        results = {}
        
        for device in devices_to_test:
            print(f"   🔧 Probando en {device}...")
            
            try:
                # Compilar modelo
                compiled_model = self.core.compile_model(model, device)
                infer_request = compiled_model.create_infer_request()
                
                # Calentar
                for _ in range(3):
                    infer_request.infer([input_data])
                
                # Benchmark
                times = []
                iterations = 30
                
                for i in range(iterations):
                    start_time = time.perf_counter()
                    infer_request.infer([input_data])
                    end_time = time.perf_counter()
                    times.append((end_time - start_time) * 1000)
                
                avg_time = np.mean(times)
                fps = 1000 / avg_time
                
                results[device] = {
                    "avg_time": avg_time,
                    "fps": fps,
                    "success": True
                }
                
                print(f"      ✅ Promedio: {avg_time:.2f}ms ({fps:.1f} FPS)")
                
            except Exception as e:
                print(f"      ❌ Error: {str(e)[:80]}...")
                results[device] = {"success": False, "error": str(e)}
        
        return results
    
    def run_tests(self):
        """Ejecuta todos los tests"""
        print("🎯 TEST ESPECÍFICO SIMPLIFICADO PARA NPU INTEL")
        print("=" * 60)
        
        # Información del sistema
        print(f"🔍 Dispositivos disponibles: {self.core.available_devices}")
        if self.npu_available:
            print("✅ NPU Intel detectada")
            try:
                npu_name = self.core.get_property("NPU", "FULL_DEVICE_NAME")
                print(f"📱 NPU: {npu_name}")
            except:
                print("📱 NPU: Intel NPU")
        else:
            print("⚠️  NPU no detectada")
        
        print()
        
        # Test 1: Operaciones Matriciales
        print("🧪 TEST 1: Operaciones Matriciales")
        print("-" * 40)
        
        matrix_model = self.create_matrix_model()
        matrix_input = np.random.random([1, 256]).astype(np.float32)
        matrix_results = self.benchmark_model(matrix_model, matrix_input, "Operaciones Matriciales")
        
        # Test 2: Convolución Simple
        print("\n🧪 TEST 2: Convolución Simple")
        print("-" * 40)
        
        conv_model = self.create_simple_conv_model()
        conv_input = np.random.random([1, 3, 32, 32]).astype(np.float32)
        conv_results = self.benchmark_model(conv_model, conv_input, "Convolución Simple")
        
        # Resumen
        print("\n" + "=" * 60)
        print("📊 RESUMEN DE RENDIMIENTO NPU INTEL")
        print("=" * 60)
        
        all_results = {
            "Operaciones Matriciales": matrix_results,
            "Convolución Simple": conv_results
        }
        
        npu_working = False
        successful_tests = 0
        
        for test_name, results in all_results.items():
            print(f"\n🔬 {test_name}:")
            
            if "CPU" in results and results["CPU"]["success"]:
                cpu_time = results["CPU"]["avg_time"]
                print(f"   CPU: {cpu_time:.2f}ms ({results['CPU']['fps']:.1f} FPS)")
            
            if "NPU" in results:
                if results["NPU"]["success"]:
                    npu_time = results["NPU"]["avg_time"]
                    npu_fps = results["NPU"]["fps"]
                    print(f"   NPU: {npu_time:.2f}ms ({npu_fps:.1f} FPS)")
                    successful_tests += 1
                    npu_working = True
                    
                    # Calcular aceleración
                    if "CPU" in results and results["CPU"]["success"]:
                        speedup = cpu_time / npu_time
                        if speedup > 1:
                            print(f"   🚀 Aceleración NPU: {speedup:.2f}x más rápida")
                        else:
                            print(f"   📊 CPU es {1/speedup:.2f}x más rápida")
                else:
                    print(f"   ❌ NPU: Error - {results['NPU']['error'][:50]}...")
        
        # Conclusiones
        print(f"\n🎯 CONCLUSIONES:")
        
        if self.npu_available:
            if npu_working:
                print(f"✅ NPU Intel funcionando correctamente: {successful_tests}/2 tests exitosos")
                print(f"🎯 Tu NPU Intel está lista para acelerar modelos de IA")
                print(f"💡 Recomendación: Usa modelos optimizados para NPU para mejor rendimiento")
            else:
                print(f"⚠️  NPU detectada pero con problemas de compatibilidad")
                print(f"💡 Recomendación: Actualizar drivers de Intel NPU")
        else:
            print(f"❌ NPU no detectada en el sistema")
            print(f"💡 Verifica que los drivers de Intel NPU estén instalados")
        
        return npu_working

def main():
    """Función principal"""
    tester = SimpleNPUTester()
    
    try:
        success = tester.run_tests()
        if success:
            print(f"\n🎉 ¡Test completado exitosamente!")
        else:
            print(f"\n⚠️  Test completado con advertencias")
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)[:100]}...")
        print(f"❌ Error inesperado: {str(e)[:100]}...")
    
    input("\nPresiona Enter para salir...")

if __name__ == "__main__":
    main()