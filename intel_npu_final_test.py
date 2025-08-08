#!/usr/bin/env python3
"""
Test final específico para NPU Intel
Solo operaciones que sabemos que funcionan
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

class FinalNPUTester:
    def __init__(self):
        self.core = Core()
        self.npu_available = "NPU" in self.core.available_devices
        self.gpu_available = "GPU" in self.core.available_devices
        
    def create_simple_matrix_model(self):
        """Crea un modelo muy simple de multiplicación matricial"""
        print("🏗️  Creando modelo de multiplicación matricial simple...")
        
        input_shape = [1, 128]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Una sola multiplicación matricial
        weights = opset8.constant(np.random.randn(128, 64).astype(np.float32), Type.f32)
        output = opset8.matmul(input_tensor, weights, False, False)
        
        model = Model([output], [input_tensor], "simple_matrix")
        return model
    
    def create_mlp_model(self):
        """Crea un perceptrón multicapa simple"""
        print("🏗️  Creando perceptrón multicapa...")
        
        input_shape = [1, 64]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Primera capa
        weights1 = opset8.constant(np.random.randn(64, 32).astype(np.float32), Type.f32)
        bias1 = opset8.constant(np.random.randn(32).astype(np.float32), Type.f32)
        mm1 = opset8.matmul(input_tensor, weights1, False, False)
        add1 = opset8.add(mm1, bias1)
        relu1 = opset8.relu(add1)
        
        # Segunda capa
        weights2 = opset8.constant(np.random.randn(32, 16).astype(np.float32), Type.f32)
        bias2 = opset8.constant(np.random.randn(16).astype(np.float32), Type.f32)
        mm2 = opset8.matmul(relu1, weights2, False, False)
        add2 = opset8.add(mm2, bias2)
        relu2 = opset8.relu(add2)
        
        # Capa de salida
        weights3 = opset8.constant(np.random.randn(16, 8).astype(np.float32), Type.f32)
        output = opset8.matmul(relu2, weights3, False, False)
        
        model = Model([output], [input_tensor], "mlp")
        return model
    
    def create_element_wise_model(self):
        """Crea un modelo con operaciones elemento a elemento"""
        print("🏗️  Creando modelo de operaciones elemento a elemento...")
        
        input_shape = [1, 256]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Operaciones elemento a elemento
        const1 = opset8.constant(np.random.randn(256).astype(np.float32), Type.f32)
        const2 = opset8.constant(np.random.randn(256).astype(np.float32), Type.f32)
        
        add_op = opset8.add(input_tensor, const1)
        mul_op = opset8.multiply(add_op, const2)
        relu_op = opset8.relu(mul_op)
        
        # Reducción simple
        weights = opset8.constant(np.random.randn(256, 10).astype(np.float32), Type.f32)
        output = opset8.matmul(relu_op, weights, False, False)
        
        model = Model([output], [input_tensor], "element_wise")
        return model
    
    def benchmark_model(self, model, input_data, model_name):
        """Hace benchmark del modelo en CPU, NPU e iGPU"""
        print(f"\n🚀 Benchmarking {model_name}...")
        
        devices_to_test = ["CPU"]
        if self.gpu_available:
            devices_to_test.append("GPU")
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
                for _ in range(5):
                    infer_request.infer([input_data])
                
                # Benchmark
                times = []
                iterations = 50
                
                for i in range(iterations):
                    start_time = time.perf_counter()
                    infer_request.infer([input_data])
                    end_time = time.perf_counter()
                    times.append((end_time - start_time) * 1000)
                
                avg_time = np.mean(times)
                min_time = np.min(times)
                fps = 1000 / avg_time
                
                results[device] = {
                    "avg_time": avg_time,
                    "min_time": min_time,
                    "fps": fps,
                    "success": True
                }
                
                print(f"      ✅ Promedio: {avg_time:.2f}ms ({fps:.1f} FPS)")
                print(f"      📊 Mejor: {min_time:.2f}ms")
                
            except Exception as e:
                print(f"      ❌ Error: {str(e)[:60]}...")
                results[device] = {"success": False, "error": str(e)}
        
        return results
    
    def run_tests(self):
        """Ejecuta todos los tests"""
        print("🎯 TEST FINAL ESPECÍFICO PARA NPU INTEL")
        print("=" * 60)
        
        # Información del sistema
        print(f"🔍 Dispositivos disponibles: {self.core.available_devices}")
        
        if self.gpu_available:
            print("✅ iGPU Intel Arc detectada")
            try:
                gpu_name = self.core.get_property("GPU", "FULL_DEVICE_NAME")
                print(f"🎮 iGPU: {gpu_name}")
            except:
                print("🎮 iGPU: Intel Arc Graphics")
        else:
            print("⚠️  iGPU no detectada")
            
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
        
        # Test 1: Multiplicación Matricial Simple
        print("🧪 TEST 1: Multiplicación Matricial Simple")
        print("-" * 50)
        
        matrix_model = self.create_simple_matrix_model()
        matrix_input = np.random.random([1, 128]).astype(np.float32)
        matrix_results = self.benchmark_model(matrix_model, matrix_input, "Multiplicación Matricial")
        
        # Test 2: Perceptrón Multicapa
        print("\n🧪 TEST 2: Perceptrón Multicapa (MLP)")
        print("-" * 50)
        
        mlp_model = self.create_mlp_model()
        mlp_input = np.random.random([1, 64]).astype(np.float32)
        mlp_results = self.benchmark_model(mlp_model, mlp_input, "Perceptrón Multicapa")
        
        # Test 3: Operaciones Elemento a Elemento
        print("\n🧪 TEST 3: Operaciones Elemento a Elemento")
        print("-" * 50)
        
        element_model = self.create_element_wise_model()
        element_input = np.random.random([1, 256]).astype(np.float32)
        element_results = self.benchmark_model(element_model, element_input, "Operaciones Elemento a Elemento")
        
        # Resumen
        print("\n" + "=" * 60)
        print("📊 RESUMEN FINAL DE RENDIMIENTO INTEL (CPU vs iGPU vs NPU)")
        print("=" * 60)
        
        all_results = {
            "Multiplicación Matricial": matrix_results,
            "Perceptrón Multicapa": mlp_results,
            "Operaciones Elemento a Elemento": element_results
        }
        
        npu_working = False
        gpu_working = False
        successful_npu_tests = 0
        successful_gpu_tests = 0
        total_tests = len(all_results)
        
        for test_name, results in all_results.items():
            print(f"\n🔬 {test_name}:")
            
            cpu_time = None
            gpu_time = None
            npu_time = None
            
            if "CPU" in results and results["CPU"]["success"]:
                cpu_time = results["CPU"]["avg_time"]
                cpu_fps = results["CPU"]["fps"]
                print(f"   💻 CPU: {cpu_time:.2f}ms ({cpu_fps:.1f} FPS)")
            
            if "GPU" in results:
                if results["GPU"]["success"]:
                    gpu_time = results["GPU"]["avg_time"]
                    gpu_fps = results["GPU"]["fps"]
                    print(f"   🎮 iGPU: {gpu_time:.2f}ms ({gpu_fps:.1f} FPS)")
                    successful_gpu_tests += 1
                    gpu_working = True
                else:
                    print(f"   ❌ iGPU: Error - {results['GPU']['error'][:40]}...")
            
            if "NPU" in results:
                if results["NPU"]["success"]:
                    npu_time = results["NPU"]["avg_time"]
                    npu_fps = results["NPU"]["fps"]
                    print(f"   📱 NPU: {npu_time:.2f}ms ({npu_fps:.1f} FPS)")
                    successful_npu_tests += 1
                    npu_working = True
                else:
                    print(f"   ❌ NPU: Error - {results['NPU']['error'][:40]}...")
            
            # Comparaciones de rendimiento
            if cpu_time and gpu_time:
                gpu_speedup = cpu_time / gpu_time
                if gpu_speedup > 1.2:
                    print(f"   🚀 iGPU es {gpu_speedup:.2f}x más rápida que CPU")
                elif gpu_speedup > 0.8:
                    print(f"   ⚖️  iGPU y CPU tienen rendimiento similar ({gpu_speedup:.2f}x)")
                else:
                    print(f"   📊 CPU es {1/gpu_speedup:.2f}x más rápida que iGPU")
            
            if cpu_time and npu_time:
                npu_speedup = cpu_time / npu_time
                if npu_speedup > 1.2:
                    print(f"   🚀 NPU es {npu_speedup:.2f}x más rápida que CPU")
                elif npu_speedup > 0.8:
                    print(f"   ⚖️  NPU y CPU tienen rendimiento similar ({npu_speedup:.2f}x)")
                else:
                    print(f"   📊 CPU es {1/npu_speedup:.2f}x más rápida que NPU")
            
            if gpu_time and npu_time:
                gpu_vs_npu = gpu_time / npu_time
                if gpu_vs_npu > 1.2:
                    print(f"   🎯 NPU es {gpu_vs_npu:.2f}x más rápida que iGPU")
                elif gpu_vs_npu > 0.8:
                    print(f"   ⚖️  iGPU y NPU tienen rendimiento similar ({gpu_vs_npu:.2f}x)")
                else:
                    print(f"   🎯 iGPU es {1/gpu_vs_npu:.2f}x más rápida que NPU")
        
        # Conclusiones finales
        print(f"\n🎯 CONCLUSIONES FINALES:")
        
        # Resumen de iGPU
        if self.gpu_available:
            if gpu_working:
                gpu_success_rate = (successful_gpu_tests / total_tests) * 100
                print(f"✅ iGPU Intel Arc funcionando: {successful_gpu_tests}/{total_tests} tests exitosos ({gpu_success_rate:.0f}%)")
                
                if gpu_success_rate >= 100:
                    print(f"🎉 ¡EXCELENTE! Tu iGPU Intel Arc está completamente funcional")
                elif gpu_success_rate >= 66:
                    print(f"👍 BUENO: Tu iGPU Intel Arc funciona bien para la mayoría de operaciones")
                else:
                    print(f"⚠️  PARCIAL: Tu iGPU Intel Arc tiene funcionalidad limitada")
            else:
                print(f"⚠️  iGPU detectada pero con problemas de compatibilidad")
                print(f"💡 Recomendación: Actualizar drivers de Intel Arc Graphics")
        else:
            print(f"❌ iGPU no detectada en el sistema")
        
        # Resumen de NPU
        if self.npu_available:
            if npu_working:
                npu_success_rate = (successful_npu_tests / total_tests) * 100
                print(f"✅ NPU Intel funcionando: {successful_npu_tests}/{total_tests} tests exitosos ({npu_success_rate:.0f}%)")
                
                if npu_success_rate >= 100:
                    print(f"🎉 ¡EXCELENTE! Tu NPU Intel está completamente funcional")
                elif npu_success_rate >= 66:
                    print(f"👍 BUENO: Tu NPU Intel funciona bien para la mayoría de operaciones")
                else:
                    print(f"⚠️  PARCIAL: Tu NPU Intel tiene funcionalidad limitada")
            else:
                print(f"⚠️  NPU detectada pero con problemas de compatibilidad")
                print(f"💡 Recomendación: Actualizar drivers de Intel NPU")
        else:
            print(f"❌ NPU no detectada en el sistema")
            print(f"💡 Verifica que los drivers de Intel NPU estén instalados")
        
        # Recomendaciones generales
        print(f"\n💡 RECOMENDACIONES DE USO:")
        if gpu_working and npu_working:
            print(f"🎯 Tienes tanto iGPU como NPU funcionando:")
            print(f"   • iGPU Intel Arc: Ideal para modelos grandes de visión y gráficos")
            print(f"   • NPU Intel: Optimizada para inferencia eficiente y modelos pequeños")
            print(f"   • CPU: Mejor para modelos muy pequeños y debugging")
        elif gpu_working:
            print(f"🎮 Usa tu iGPU Intel Arc para:")
            print(f"   • Modelos de visión por computadora")
            print(f"   • Redes neuronales grandes")
            print(f"   • Entrenamiento de modelos pequeños")
        elif npu_working:
            print(f"📱 Usa tu NPU Intel para:")
            print(f"   • Inferencia eficiente en energía")
            print(f"   • Modelos optimizados para edge computing")
            print(f"   • Aplicaciones en tiempo real")
        
        return npu_working or gpu_working

def main():
    """Función principal"""
    tester = FinalNPUTester()
    
    try:
        success = tester.run_tests()
        if success:
            print(f"\n🎉 ¡Test completado exitosamente!")
            print(f"🚀 Tus aceleradores Intel están listos para acelerar modelos de IA")
        else:
            print(f"\n⚠️  Test completado con advertencias")
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)[:100]}...")
    
    input("\nPresiona Enter para salir...")

if __name__ == "__main__":
    main()