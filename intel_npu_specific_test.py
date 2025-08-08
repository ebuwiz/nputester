#!/usr/bin/env python3
"""
Test específico para NPU Intel
Optimizado para las capacidades específicas de la NPU Intel Comet Lake
"""

import os
import sys
import time
import numpy as np
from pathlib import Path

try:
    from openvino import Core, Model, Tensor, Type, opset8
    import cv2
except ImportError as e:
    print(f"❌ Error: Falta una dependencia: {e}")
    print("💡 Instala: pip install opencv-python")
    sys.exit(1)

class IntelNPUSpecificTester:
    def __init__(self):
        self.core = Core()
        self.npu_available = "NPU" in self.core.available_devices
        
    def create_mobilenet_like_model(self):
        """Crea un modelo similar a MobileNet optimizado para NPU"""
        print("🏗️  Creando modelo tipo MobileNet para NPU...")
        
        # Entrada típica de imagen
        input_shape = [1, 3, 224, 224]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Convolución depthwise (optimizada para NPU)
        conv_weights = opset8.constant(
            np.random.randn(32, 3, 3, 3).astype(np.float32), 
            Type.f32
        )
        conv1 = opset8.convolution(
            input_tensor, 
            conv_weights,
            strides=[1, 1],
            pads_begin=[1, 1],
            pads_end=[1, 1],
            dilations=[1, 1]
        )
        
        # Batch Normalization (simulado)
        bn_scale = opset8.constant(np.ones(32).astype(np.float32), Type.f32)
        bn_bias = opset8.constant(np.zeros(32).astype(np.float32), Type.f32)
        bn = opset8.add(opset8.multiply(conv1, bn_scale), bn_bias)
        
        # ReLU
        relu1 = opset8.relu(bn)
        
        # Pooling
        pool1 = opset8.max_pool(
            relu1,
            strides=[2, 2],
            pads_begin=[0, 0],
            pads_end=[0, 0],
            kernel_shape=[2, 2],
            dilations=[1, 1]
        )
        
        # Segunda convolución
        conv2_weights = opset8.constant(
            np.random.randn(64, 32, 3, 3).astype(np.float32),
            Type.f32
        )
        conv2 = opset8.convolution(
            pool1,
            conv2_weights,
            strides=[1, 1],
            pads_begin=[1, 1],
            pads_end=[1, 1],
            dilations=[1, 1]
        )
        
        relu2 = opset8.relu(conv2)
        
        # Global Average Pooling
        gap = opset8.reduce_mean(relu2, axes=opset8.constant([2, 3], Type.i32), keep_dims=False)
        
        # Clasificación final
        fc_weights = opset8.constant(np.random.randn(64, 10).astype(np.float32), Type.f32)
        fc_bias = opset8.constant(np.zeros(10).astype(np.float32), Type.f32)
        
        fc = opset8.add(opset8.matmul(gap, fc_weights, False, False), fc_bias)
        
        # Softmax
        softmax = opset8.softmax(fc, axis=1)
        
        model = Model([softmax], [input_tensor], "mobilenet_like")
        return model
    
    def create_simple_cnn_model(self):
        """Crea una CNN simple optimizada para NPU"""
        print("🏗️  Creando CNN simple para NPU...")
        
        input_shape = [1, 1, 28, 28]  # Como MNIST
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Primera capa convolucional
        conv1_weights = opset8.constant(
            np.random.randn(16, 1, 5, 5).astype(np.float32),
            Type.f32
        )
        conv1 = opset8.convolution(
            input_tensor,
            conv1_weights,
            strides=[1, 1],
            pads_begin=[2, 2],
            pads_end=[2, 2],
            dilations=[1, 1]
        )
        relu1 = opset8.relu(conv1)
        
        # Max pooling
        pool1 = opset8.max_pool(
            relu1,
            strides=[2, 2],
            pads_begin=[0, 0],
            pads_end=[0, 0],
            kernel_shape=[2, 2],
            dilations=[1, 1]
        )
        
        # Segunda capa convolucional
        conv2_weights = opset8.constant(
            np.random.randn(32, 16, 5, 5).astype(np.float32),
            Type.f32
        )
        conv2 = opset8.convolution(
            pool1,
            conv2_weights,
            strides=[1, 1],
            pads_begin=[2, 2],
            pads_end=[2, 2],
            dilations=[1, 1]
        )
        relu2 = opset8.relu(conv2)
        
        pool2 = opset8.max_pool(
            relu2,
            strides=[2, 2],
            pads_begin=[0, 0],
            pads_end=[0, 0],
            kernel_shape=[2, 2],
            dilations=[1, 1]
        )
        
        # Flatten
        flatten = opset8.reshape(
            pool2,
            opset8.constant([1, -1], Type.i32),
            special_zero=False
        )
        
        # Fully connected
        fc_weights = opset8.constant(np.random.randn(1568, 10).astype(np.float32), Type.f32)
        fc_bias = opset8.constant(np.zeros(10).astype(np.float32), Type.f32)
        
        fc = opset8.add(opset8.matmul(flatten, fc_weights, False, False), fc_bias)
        softmax = opset8.softmax(fc, axis=1)
        
        model = Model([softmax], [input_tensor], "simple_cnn")
        return model
    
    def create_matrix_operations_model(self):
        """Crea un modelo con operaciones matriciales optimizadas para NPU"""
        print("🏗️  Creando modelo de operaciones matriciales...")
        
        input_shape = [1, 512]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Serie de multiplicaciones matriciales (típicas en redes neuronales)
        weights1 = opset8.constant(np.random.randn(512, 256).astype(np.float32), Type.f32)
        mm1 = opset8.matmul(input_tensor, weights1, False, False)
        relu1 = opset8.relu(mm1)
        
        weights2 = opset8.constant(np.random.randn(256, 128).astype(np.float32), Type.f32)
        mm2 = opset8.matmul(relu1, weights2, False, False)
        relu2 = opset8.relu(mm2)
        
        weights3 = opset8.constant(np.random.randn(128, 64).astype(np.float32), Type.f32)
        mm3 = opset8.matmul(relu2, weights3, False, False)
        relu3 = opset8.relu(mm3)
        
        weights4 = opset8.constant(np.random.randn(64, 10).astype(np.float32), Type.f32)
        output = opset8.matmul(relu3, weights4, False, False)
        
        model = Model([output], [input_tensor], "matrix_ops")
        return model
    
    def benchmark_model_on_devices(self, model, input_data, model_name):
        """Hace benchmark del modelo en diferentes dispositivos"""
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
                iterations = 50
                
                for i in range(iterations):
                    start_time = time.perf_counter()
                    infer_request.infer([input_data])
                    end_time = time.perf_counter()
                    times.append((end_time - start_time) * 1000)
                
                avg_time = np.mean(times)
                min_time = np.min(times)
                max_time = np.max(times)
                std_time = np.std(times)
                fps = 1000 / avg_time
                
                results[device] = {
                    "avg_time": avg_time,
                    "min_time": min_time,
                    "max_time": max_time,
                    "std_time": std_time,
                    "fps": fps,
                    "success": True
                }
                
                print(f"      ✅ Promedio: {avg_time:.2f}ms ({fps:.1f} FPS)")
                print(f"      📊 Min: {min_time:.2f}ms, Max: {max_time:.2f}ms")
                
            except Exception as e:
                print(f"      ❌ Error: {str(e)[:100]}...")
                results[device] = {"success": False, "error": str(e)}
        
        return results
    
    def run_npu_specific_tests(self):
        """Ejecuta todos los tests específicos para NPU Intel"""
        print("🎯 TEST ESPECÍFICO PARA NPU INTEL")
        print("=" * 60)
        
        # Información del sistema
        print(f"🔍 Dispositivos disponibles: {self.core.available_devices}")
        if self.npu_available:
            print("✅ NPU Intel detectada")
            
            # Información específica de NPU
            try:
                npu_name = self.core.get_property("NPU", "FULL_DEVICE_NAME")
                print(f"📱 NPU: {npu_name}")
            except:
                print("📱 NPU: Intel NPU (información limitada)")
        else:
            print("⚠️  NPU no detectada - usando CPU para comparación")
        
        print()
        
        # Test 1: CNN Simple (optimizada para NPU)
        print("🧪 TEST 1: CNN Simple (MNIST-like)")
        print("-" * 40)
        
        cnn_model = self.create_simple_cnn_model()
        cnn_input = np.random.random([1, 1, 28, 28]).astype(np.float32)
        cnn_results = self.benchmark_model_on_devices(cnn_model, cnn_input, "CNN Simple")
        
        # Test 2: Operaciones Matriciales
        print("\n🧪 TEST 2: Operaciones Matriciales")
        print("-" * 40)
        
        matrix_model = self.create_matrix_operations_model()
        matrix_input = np.random.random([1, 512]).astype(np.float32)
        matrix_results = self.benchmark_model_on_devices(matrix_model, matrix_input, "Operaciones Matriciales")
        
        # Test 3: MobileNet-like (más complejo)
        print("\n🧪 TEST 3: Red tipo MobileNet")
        print("-" * 40)
        
        mobilenet_model = self.create_mobilenet_like_model()
        mobilenet_input = np.random.random([1, 3, 224, 224]).astype(np.float32)
        mobilenet_results = self.benchmark_model_on_devices(mobilenet_model, mobilenet_input, "MobileNet-like")
        
        # Resumen final
        print("\n" + "=" * 60)
        print("📊 RESUMEN DE RENDIMIENTO NPU INTEL")
        print("=" * 60)
        
        all_results = {
            "CNN Simple": cnn_results,
            "Operaciones Matriciales": matrix_results,
            "MobileNet-like": mobilenet_results
        }
        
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
        
        npu_working = False
        if self.npu_available:
            successful_tests = sum(1 for results in all_results.values() 
                                 if "NPU" in results and results["NPU"]["success"])
            total_tests = len(all_results)
            
            if successful_tests > 0:
                npu_working = True
                print(f"✅ NPU Intel funcionando: {successful_tests}/{total_tests} tests exitosos")
                print(f"🎯 Tu NPU es especialmente buena para: redes convolucionales y operaciones matriciales")
            else:
                print(f"⚠️  NPU detectada pero con problemas de compatibilidad")
                print(f"💡 Recomendación: Actualizar drivers de Intel NPU")
        else:
            print(f"❌ NPU no detectada en el sistema")
            print(f"💡 Verifica que los drivers de Intel NPU estén instalados")
        
        return npu_working

def main():
    """Función principal"""
    tester = IntelNPUSpecificTester()
    
    try:
        success = tester.run_npu_specific_tests()
        
        if success:
            print(f"\n🎉 ¡Test específico de NPU Intel completado exitosamente!")
            return 0
        else:
            print(f"\n⚠️  Test completado con limitaciones")
            return 1
            
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Test interrumpido")
        return 1
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    input(f"\nPresiona Enter para salir...")
    sys.exit(exit_code)