#!/usr/bin/env python3
"""
Benchmark Extenso Intel: CPU vs iGPU vs NPU
Comparación profunda con modelos de diferentes tamaños y complejidades
"""

import os
import sys
import time
import numpy as np
from typing import Dict, List, Tuple

try:
    from openvino import Core, Model, Tensor, Type, opset8
except ImportError as e:
    print(f"❌ Error: Falta OpenVINO: {e}")
    sys.exit(1)

class IntelComprehensiveBenchmark:
    def __init__(self):
        self.core = Core()
        self.npu_available = "NPU" in self.core.available_devices
        self.gpu_available = "GPU" in self.core.available_devices
    
    def _estimate_model_operations(self, model_name, input_shape):
        """Estima el número de operaciones por inferencia para calcular TOPS"""
        
        # Estimaciones basadas en arquitecturas típicas
        if "CNN Muy Grande" in model_name:
            # CNN tipo ImageNet: ~16 GFLOPS para ResNet-50 equivalente
            # Estimación conservadora para nuestra CNN personalizada
            return 12e9  # 12 GFLOPS
            
        elif "Computación Pesada" in model_name:
            # MLP con capas grandes: 2048->4096->4096->2048->1024->512->256->128->64->10
            # Operaciones por capa: input_size * output_size * 2 (multiplicación + suma)
            layers = [(2048, 4096), (4096, 4096), (4096, 2048), (2048, 1024), 
                     (1024, 512), (512, 256), (256, 128), (128, 64), (64, 10)]
            total_ops = sum(inp * out * 2 for inp, out in layers)
            return total_ops  # ~67 MFLOPS
            
        elif "CNN Mediana" in model_name:
            # CNN 64x64: estimación basada en capas conv y fc
            return 2e9  # 2 GFLOPS
            
        elif "Batch" in model_name:
            # Procesamiento por lotes: operaciones base * batch_size
            batch_size = input_shape[0] if len(input_shape) > 0 else 1
            base_ops = 500e6  # 500 MFLOPS base
            return base_ops * batch_size
            
        elif "Transformer" in model_name:
            # Transformer: seq_len * hidden_dim * layers * 4 (aproximación)
            seq_len = input_shape[1] if len(input_shape) > 1 else 128
            hidden_dim = input_shape[2] if len(input_shape) > 2 else 512
            # Estimación para transformer pequeño
            return seq_len * hidden_dim * 6 * 4  # 6 capas, factor 4 por atención
            
        else:
            # Estimación por defecto
            return 1e9  # 1 GFLOPS
        
    def create_small_cnn_model(self):
        """CNN pequeña para clasificación de imágenes 32x32"""
        print("🏗️  Creando CNN pequeña (32x32)...")
        
        # Input: 1x3x32x32 (batch, channels, height, width)
        input_shape = [1, 3, 32, 32]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Conv1: 3->16 channels, 3x3 kernel
        conv1_weights = opset8.constant(np.random.randn(16, 3, 3, 3).astype(np.float32), Type.f32)
        conv1 = opset8.convolution(input_tensor, conv1_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu1 = opset8.relu(conv1)
        
        # Pool1: 2x2 max pooling -> 16x16
        pool1 = opset8.avg_pool(relu1, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Conv2: 16->32 channels, 3x3 kernel
        conv2_weights = opset8.constant(np.random.randn(32, 16, 3, 3).astype(np.float32), Type.f32)
        conv2 = opset8.convolution(pool1, conv2_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu2 = opset8.relu(conv2)
        
        # Pool2: 2x2 max pooling -> 8x8
        pool2 = opset8.avg_pool(relu2, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Flatten: 32*8*8 = 2048
        flatten = opset8.reshape(pool2, opset8.constant(np.array([1, -1]), Type.i64), False)
        
        # FC1: 2048 -> 128
        fc1_weights = opset8.constant(np.random.randn(2048, 128).astype(np.float32), Type.f32)
        fc1 = opset8.matmul(flatten, fc1_weights, False, False)
        fc1_relu = opset8.relu(fc1)
        
        # FC2: 128 -> 10 (clasificación)
        fc2_weights = opset8.constant(np.random.randn(128, 10).astype(np.float32), Type.f32)
        output = opset8.matmul(fc1_relu, fc2_weights, False, False)
        
        model = Model([output], [input_tensor], "small_cnn")
        return model
    
    def create_medium_cnn_model(self):
        """CNN mediana para clasificación de imágenes 64x64"""
        print("🏗️  Creando CNN mediana (64x64)...")
        
        # Input: 1x3x64x64
        input_shape = [1, 3, 64, 64]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Conv1: 3->32 channels, 5x5 kernel
        conv1_weights = opset8.constant(np.random.randn(32, 3, 5, 5).astype(np.float32), Type.f32)
        conv1 = opset8.convolution(input_tensor, conv1_weights, 
                                  strides=[1, 1], pads_begin=[2, 2], pads_end=[2, 2], dilations=[1, 1])
        relu1 = opset8.relu(conv1)
        
        # Pool1: 2x2 -> 32x32
        pool1 = opset8.avg_pool(relu1, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Conv2: 32->64 channels, 3x3 kernel
        conv2_weights = opset8.constant(np.random.randn(64, 32, 3, 3).astype(np.float32), Type.f32)
        conv2 = opset8.convolution(pool1, conv2_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu2 = opset8.relu(conv2)
        
        # Pool2: 2x2 -> 16x16
        pool2 = opset8.avg_pool(relu2, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Conv3: 64->128 channels, 3x3 kernel
        conv3_weights = opset8.constant(np.random.randn(128, 64, 3, 3).astype(np.float32), Type.f32)
        conv3 = opset8.convolution(pool2, conv3_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu3 = opset8.relu(conv3)
        
        # Pool3: 2x2 -> 8x8
        pool3 = opset8.avg_pool(relu3, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Flatten: 128*8*8 = 8192
        flatten = opset8.reshape(pool3, opset8.constant(np.array([1, -1]), Type.i64), False)
        
        # FC1: 8192 -> 512
        fc1_weights = opset8.constant(np.random.randn(8192, 512).astype(np.float32), Type.f32)
        fc1 = opset8.matmul(flatten, fc1_weights, False, False)
        fc1_relu = opset8.relu(fc1)
        
        # FC2: 512 -> 100 (clasificación)
        fc2_weights = opset8.constant(np.random.randn(512, 100).astype(np.float32), Type.f32)
        output = opset8.matmul(fc1_relu, fc2_weights, False, False)
        
        model = Model([output], [input_tensor], "medium_cnn")
        return model
    
    def create_large_mlp_model(self):
        """MLP grande para procesamiento de datos tabulares"""
        print("🏗️  Creando MLP grande...")
        
        input_shape = [1, 1024]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Layer 1: 1024 -> 2048
        weights1 = opset8.constant(np.random.randn(1024, 2048).astype(np.float32), Type.f32)
        bias1 = opset8.constant(np.random.randn(2048).astype(np.float32), Type.f32)
        mm1 = opset8.matmul(input_tensor, weights1, False, False)
        add1 = opset8.add(mm1, bias1)
        relu1 = opset8.relu(add1)
        
        # Layer 2: 2048 -> 1024
        weights2 = opset8.constant(np.random.randn(2048, 1024).astype(np.float32), Type.f32)
        bias2 = opset8.constant(np.random.randn(1024).astype(np.float32), Type.f32)
        mm2 = opset8.matmul(relu1, weights2, False, False)
        add2 = opset8.add(mm2, bias2)
        relu2 = opset8.relu(add2)
        
        # Layer 3: 1024 -> 512
        weights3 = opset8.constant(np.random.randn(1024, 512).astype(np.float32), Type.f32)
        bias3 = opset8.constant(np.random.randn(512).astype(np.float32), Type.f32)
        mm3 = opset8.matmul(relu2, weights3, False, False)
        add3 = opset8.add(mm3, bias3)
        relu3 = opset8.relu(add3)
        
        # Layer 4: 512 -> 256
        weights4 = opset8.constant(np.random.randn(512, 256).astype(np.float32), Type.f32)
        bias4 = opset8.constant(np.random.randn(256).astype(np.float32), Type.f32)
        mm4 = opset8.matmul(relu3, weights4, False, False)
        add4 = opset8.add(mm4, bias4)
        relu4 = opset8.relu(add4)
        
        # Output layer: 256 -> 50
        weights_out = opset8.constant(np.random.randn(256, 50).astype(np.float32), Type.f32)
        output = opset8.matmul(relu4, weights_out, False, False)
        
        model = Model([output], [input_tensor], "large_mlp")
        return model
    
    def create_batch_processing_model(self):
        """Modelo para procesamiento por lotes (batch processing)"""
        print("🏗️  Creando modelo de procesamiento por lotes...")
        
        # Batch size más grande: 32x512 (coincide con configuración)
        input_shape = [32, 512]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Layer 1: 512 -> 1024
        weights1 = opset8.constant(np.random.randn(512, 1024).astype(np.float32), Type.f32)
        mm1 = opset8.matmul(input_tensor, weights1, False, False)
        relu1 = opset8.relu(mm1)
        
        # Layer 2: 1024 -> 512
        weights2 = opset8.constant(np.random.randn(1024, 512).astype(np.float32), Type.f32)
        mm2 = opset8.matmul(relu1, weights2, False, False)
        relu2 = opset8.relu(mm2)
        
        # Layer 3: 512 -> 256
        weights3 = opset8.constant(np.random.randn(512, 256).astype(np.float32), Type.f32)
        mm3 = opset8.matmul(relu2, weights3, False, False)
        relu3 = opset8.relu(mm3)
        
        # Output: 256 -> 128
        weights_out = opset8.constant(np.random.randn(256, 128).astype(np.float32), Type.f32)
        output = opset8.matmul(relu3, weights_out, False, False)
        
        model = Model([output], [input_tensor], "batch_processing")
        return model
    
    def create_transformer_like_model(self):
        """Modelo similar a transformer (atención simplificada)"""
        print("🏗️  Creando modelo tipo transformer...")
        
        # Sequence length: 128, embedding dim: 512 (coincide con configuración)
        input_shape = [1, 128, 512]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Reshape para multiplicación matricial: [1, 128, 512] -> [128, 512]
        reshaped_input = opset8.reshape(input_tensor, opset8.constant(np.array([128, 512]), Type.i64), False)
        
        # Query, Key, Value projections
        q_weights = opset8.constant(np.random.randn(512, 512).astype(np.float32), Type.f32)
        k_weights = opset8.constant(np.random.randn(512, 512).astype(np.float32), Type.f32)
        v_weights = opset8.constant(np.random.randn(512, 512).astype(np.float32), Type.f32)
        
        q = opset8.matmul(reshaped_input, q_weights, False, False)
        k = opset8.matmul(reshaped_input, k_weights, False, False)
        v = opset8.matmul(reshaped_input, v_weights, False, False)
        
        # Simplified attention (Q * K^T)
        k_transposed = opset8.transpose(k, opset8.constant(np.array([1, 0]), Type.i64))
        attention_scores = opset8.matmul(q, k_transposed, False, False)
        
        # Apply attention to values
        attention_output = opset8.matmul(attention_scores, v, False, False)
        
        # Feed forward network
        ff1_weights = opset8.constant(np.random.randn(512, 1024).astype(np.float32), Type.f32)
        ff1 = opset8.matmul(attention_output, ff1_weights, False, False)
        ff1_relu = opset8.relu(ff1)
        
        ff2_weights = opset8.constant(np.random.randn(1024, 512).astype(np.float32), Type.f32)
        ff2 = opset8.matmul(ff1_relu, ff2_weights, False, False)
        
        # Output projection
        output_weights = opset8.constant(np.random.randn(512, 128).astype(np.float32), Type.f32)
        output = opset8.matmul(ff2, output_weights, False, False)
        
        model = Model([output], [input_tensor], "transformer_like")
        return model
    
    def benchmark_model_extensive(self, model, input_data, model_name, target_duration_seconds=60):
        """Benchmark extenso que dura aproximadamente 1 minuto por dispositivo"""
        print(f"\n🚀 Benchmark extenso: {model_name}")
        print(f"   ⏱️  Duración objetivo: {target_duration_seconds} segundos por dispositivo")
        
        devices_to_test = ["CPU"]
        if self.gpu_available:
            devices_to_test.append("GPU")
        if self.npu_available:
            devices_to_test.append("NPU")
        
        # Reinicializar variables de progreso
        for device in devices_to_test:
            setattr(self, f'_last_progress_{device}', -1)
        
        results = {}
        
        for device in devices_to_test:
            print(f"   🔧 Probando en {device}...")
            
            try:
                # Compilar modelo
                start_compile = time.perf_counter()
                compiled_model = self.core.compile_model(model, device)
                compile_time = (time.perf_counter() - start_compile) * 1000
                
                infer_request = compiled_model.create_infer_request()
                
                # Calentamiento extenso
                warmup_iterations = 100
                print(f"      🔥 Calentamiento extenso ({warmup_iterations} iteraciones)...")
                warmup_start = time.perf_counter()
                for _ in range(warmup_iterations):
                    infer_request.infer([input_data])
                warmup_time = time.perf_counter() - warmup_start
                
                # Estimar iteraciones necesarias para alcanzar duración objetivo
                avg_inference_time = warmup_time / warmup_iterations
                estimated_iterations = max(1000, int(target_duration_seconds / avg_inference_time))
                
                print(f"      📊 Iteraciones estimadas: {estimated_iterations:,}")
                print(f"      ⏱️  Tiempo estimado por inferencia: {avg_inference_time*1000:.3f}ms")
                
                # Benchmark principal con duración controlada
                print(f"      🚀 Iniciando benchmark de {target_duration_seconds}s...")
                times = []
                start_benchmark = time.perf_counter()
                iteration = 0
                
                # Ejecutar por tiempo en lugar de iteraciones fijas
                while (time.perf_counter() - start_benchmark) < target_duration_seconds:
                    start_time = time.perf_counter()
                    infer_request.infer([input_data])
                    end_time = time.perf_counter()
                    times.append((end_time - start_time) * 1000)
                    iteration += 1
                    
                    # Progreso cada 10% sin sobreescribir
                    elapsed = time.perf_counter() - start_benchmark
                    progress = (elapsed / target_duration_seconds) * 100
                    
                    # Solo mostrar progreso en intervalos del 10%
                    progress_milestone = int(progress // 10) * 10
                    if progress_milestone > getattr(self, f'_last_progress_{device}', -1) and progress_milestone <= 100:
                        setattr(self, f'_last_progress_{device}', progress_milestone)
                        current_fps = iteration / elapsed if elapsed > 0 else 0
                        print(f"         📈 {device} - {progress_milestone}% completado ({iteration:,} iteraciones, {current_fps:.0f} FPS)")
                
                total_benchmark_time = time.perf_counter() - start_benchmark
                actual_iterations = len(times)
                
                print(f"      ✅ Completado: {actual_iterations:,} iteraciones en {total_benchmark_time:.1f}s")
                
                # Estadísticas detalladas
                times = np.array(times)
                avg_time = np.mean(times)
                min_time = np.min(times)
                max_time = np.max(times)
                std_time = np.std(times)
                median_time = np.median(times)
                p95_time = np.percentile(times, 95)
                p99_time = np.percentile(times, 99)
                p999_time = np.percentile(times, 99.9)
                fps = 1000 / avg_time
                
                # Calcular TOPS (Tera Operations Per Second) estimado
                # Basado en el tipo de modelo y operaciones típicas
                model_ops = self._estimate_model_operations(model_name, input_data.shape)
                tops = (model_ops * fps) / 1e12  # Convertir a TOPS
                
                # Análisis de estabilidad
                # Dividir en ventanas de 1000 iteraciones para ver estabilidad
                window_size = min(1000, actual_iterations // 10)
                if window_size > 0:
                    windows = [times[i:i+window_size] for i in range(0, len(times), window_size)]
                    window_avgs = [np.mean(window) for window in windows if len(window) == window_size]
                    stability_std = np.std(window_avgs) if len(window_avgs) > 1 else 0
                else:
                    stability_std = 0
                
                results[device] = {
                    "compile_time": compile_time,
                    "warmup_time": warmup_time * 1000,
                    "total_benchmark_time": total_benchmark_time,
                    "actual_iterations": actual_iterations,
                    "avg_time": avg_time,
                    "min_time": min_time,
                    "max_time": max_time,
                    "median_time": median_time,
                    "std_time": std_time,
                    "p95_time": p95_time,
                    "p99_time": p99_time,
                    "p999_time": p999_time,
                    "fps": fps,
                    "tops": tops,
                    "model_gflops": model_ops / 1e9,
                    "stability_std": stability_std,
                    "success": True,
                    "throughput_per_second": actual_iterations / total_benchmark_time
                }
                
                print(f"      ✅ Compilación: {compile_time:.1f}ms")
                print(f"      🔥 Calentamiento: {warmup_time*1000:.1f}ms")
                print(f"      📊 Promedio: {avg_time:.3f}ms ± {std_time:.3f}ms")
                print(f"      📈 Mediana: {median_time:.3f}ms")
                print(f"      🏆 Mejor: {min_time:.3f}ms | Peor: {max_time:.3f}ms")
                print(f"      📊 P95/P99/P99.9: {p95_time:.3f}ms / {p99_time:.3f}ms / {p999_time:.3f}ms")
                print(f"      🚀 FPS: {fps:.1f} | Throughput: {actual_iterations/total_benchmark_time:.1f} inf/s")
                print(f"      ⚡ TOPS: {tops:.3f} | Modelo: {model_ops/1e9:.1f} GFLOPS")
                print(f"      📈 Estabilidad: ±{stability_std:.3f}ms")
                
            except Exception as e:
                print(f"      ❌ Error: {str(e)[:80]}...")
                results[device] = {"success": False, "error": str(e)}
        
        return results
    
    def create_very_large_cnn_model(self):
        """CNN muy grande para benchmark intensivo (simplificado)"""
        print("🏗️  Creando CNN muy grande (224x224)...")
        
        # Input: 1x3x224x224 (como ImageNet)
        input_shape = [1, 3, 224, 224]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Bloque 1: Conv + ReLU + AvgPool (más estable que MaxPool)
        conv1_weights = opset8.constant(np.random.randn(32, 3, 7, 7).astype(np.float32), Type.f32)
        conv1 = opset8.convolution(input_tensor, conv1_weights, 
                                  strides=[2, 2], pads_begin=[3, 3], pads_end=[3, 3], dilations=[1, 1])
        relu1 = opset8.relu(conv1)
        pool1 = opset8.avg_pool(relu1, kernel_shape=[3, 3], strides=[2, 2], 
                               pads_begin=[1, 1], pads_end=[1, 1], exclude_pad=True)
        
        # Bloque 2: Conv layers
        conv2_weights = opset8.constant(np.random.randn(64, 32, 3, 3).astype(np.float32), Type.f32)
        conv2 = opset8.convolution(pool1, conv2_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu2 = opset8.relu(conv2)
        
        conv3_weights = opset8.constant(np.random.randn(64, 64, 3, 3).astype(np.float32), Type.f32)
        conv3 = opset8.convolution(relu2, conv3_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu3 = opset8.relu(conv3)
        pool2 = opset8.avg_pool(relu3, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Bloque 3: Más conv layers
        conv4_weights = opset8.constant(np.random.randn(128, 64, 3, 3).astype(np.float32), Type.f32)
        conv4 = opset8.convolution(pool2, conv4_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu4 = opset8.relu(conv4)
        
        conv5_weights = opset8.constant(np.random.randn(128, 128, 3, 3).astype(np.float32), Type.f32)
        conv5 = opset8.convolution(relu4, conv5_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu5 = opset8.relu(conv5)
        pool3 = opset8.avg_pool(relu5, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Bloque 4: Capas finales
        conv6_weights = opset8.constant(np.random.randn(256, 128, 3, 3).astype(np.float32), Type.f32)
        conv6 = opset8.convolution(pool3, conv6_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu6 = opset8.relu(conv6)
        
        conv7_weights = opset8.constant(np.random.randn(256, 256, 3, 3).astype(np.float32), Type.f32)
        conv7 = opset8.convolution(relu6, conv7_weights, 
                                  strides=[1, 1], pads_begin=[1, 1], pads_end=[1, 1], dilations=[1, 1])
        relu7 = opset8.relu(conv7)
        pool4 = opset8.avg_pool(relu7, kernel_shape=[2, 2], strides=[2, 2], 
                               pads_begin=[0, 0], pads_end=[0, 0], exclude_pad=True)
        
        # Global Average Pooling
        gap = opset8.reduce_mean(pool4, opset8.constant(np.array([2, 3]), Type.i64), keep_dims=False)
        
        # Dense layers
        fc1_weights = opset8.constant(np.random.randn(256, 512).astype(np.float32), Type.f32)
        fc1 = opset8.matmul(gap, fc1_weights, False, False)
        fc1_relu = opset8.relu(fc1)
        
        fc2_weights = opset8.constant(np.random.randn(512, 256).astype(np.float32), Type.f32)
        fc2 = opset8.matmul(fc1_relu, fc2_weights, False, False)
        fc2_relu = opset8.relu(fc2)
        
        output_weights = opset8.constant(np.random.randn(256, 1000).astype(np.float32), Type.f32)
        output = opset8.matmul(fc2_relu, output_weights, False, False)
        
        model = Model([output], [input_tensor], "very_large_cnn")
        return model
    
    def create_heavy_computation_model(self):
        """Modelo con operaciones computacionalmente intensivas"""
        print("🏗️  Creando modelo de computación pesada...")
        
        # Input grande
        input_shape = [1, 2048]
        input_tensor = opset8.parameter(input_shape, Type.f32, "input")
        
        # Múltiples capas densas muy grandes
        x = input_tensor
        layer_sizes = [2048, 4096, 4096, 2048, 1024, 512, 256, 128, 64, 10]
        
        for i in range(len(layer_sizes) - 1):
            weight = opset8.constant(np.random.randn(layer_sizes[i], layer_sizes[i+1]).astype(np.float32), Type.f32)
            x = opset8.matmul(x, weight, False, False)
            if i < len(layer_sizes) - 2:  # No ReLU en la última capa
                x = opset8.relu(x)
        
        model = Model([x], [input_tensor], "heavy_computation")
        return model

    def run_comprehensive_benchmark(self):
        """Ejecuta el benchmark completo con modelos más grandes y complejos"""
        print("🎯 BENCHMARK EXTENSO INTEL: CPU vs iGPU vs NPU - VERSIÓN EXTENDIDA")
        print("⏱️  Duración estimada: ~5-8 minutos por dispositivo")
        print("=" * 70)
        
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
        
        # Tests con modelos más grandes y complejos
        test_configs = [
            {
                "name": "CNN Muy Grande (224x224)",
                "model_func": self.create_very_large_cnn_model,
                "input_shape": [1, 3, 224, 224],
                "iterations": 60,
                "description": "CNN tipo ImageNet con múltiples capas"
            },
            {
                "name": "Computación Pesada",
                "model_func": self.create_heavy_computation_model,
                "input_shape": [1, 2048],
                "iterations": 60,
                "description": "MLP con capas muy grandes (2048->4096->...)"
            },
            {
                "name": "CNN Mediana (64x64)",
                "model_func": self.create_medium_cnn_model,
                "input_shape": [1, 3, 64, 64],
                "iterations": 60,
                "description": "Clasificación de imágenes medianas"
            },
            {
                "name": "Batch Processing Grande",
                "model_func": self.create_batch_processing_model,
                "input_shape": [32, 512],
                "iterations": 60,
                "description": "Inferencia con batch grande (32 muestras)"
            },
            {
                "name": "Transformer Grande",
                "model_func": self.create_transformer_like_model,
                "input_shape": [1, 128, 512],
                "iterations": 60,
                "description": "Modelo de atención con secuencia y dimensión grandes"
            }
        ]
        
        all_results = {}
        
        for i, config in enumerate(test_configs, 1):
            print(f"\n{'='*70}")
            print(f"🧪 TEST {i}/5: {config['name']}")
            print(f"📝 {config['description']}")
            print(f"📐 Input shape: {config['input_shape']}")
            print(f"⏱️  Duración objetivo: {config['iterations']} segundos por dispositivo")
            print("="*70)
            
            try:
                model = config["model_func"]()
                input_data = np.random.random(config["input_shape"]).astype(np.float32)
                results = self.benchmark_model_extensive(
                    model, input_data, config["name"], config["iterations"]
                )
                all_results[config["name"]] = results
                
            except Exception as e:
                print(f"❌ Error en {config['name']}:")
                print(f"   📝 Descripción: {str(e)}")
                print(f"   🔧 Input shape esperado: {config['input_shape']}")
                import traceback
                print(f"   📋 Traceback completo:")
                traceback.print_exc()
                all_results[config["name"]] = {"error": str(e)}
        
        # Análisis final
        self.generate_comprehensive_report(all_results)
        
        return all_results
    
    def generate_comprehensive_report(self, all_results):
        """Genera un reporte completo de los resultados"""
        print(f"\n" + "=" * 70)
        print("📊 REPORTE COMPLETO DE RENDIMIENTO")
        print("=" * 70)
        
        # Resumen por dispositivo
        device_summary = {"CPU": [], "GPU": [], "NPU": []}
        
        for test_name, results in all_results.items():
            if "error" in results:
                continue
                
            print(f"\n🔬 {test_name}:")
            
            for device in ["CPU", "GPU", "NPU"]:
                if device in results and results[device]["success"]:
                    r = results[device]
                    print(f"   {self.get_device_emoji(device)} {device}:")
                    print(f"      ⚡ Compilación: {r['compile_time']:.1f}ms")
                    print(f"      📊 Promedio: {r['avg_time']:.2f}ms ± {r['std_time']:.2f}ms")
                    print(f"      🏆 Rango: {r['min_time']:.2f}ms - {r['max_time']:.2f}ms")
                    print(f"      📈 P95/P99: {r['p95_time']:.2f}ms / {r['p99_time']:.2f}ms")
                    print(f"      🚀 FPS: {r['fps']:.1f}")
                    
                    device_summary[device].append({
                        "test": test_name,
                        "avg_time": r['avg_time'],
                        "fps": r['fps'],
                        "compile_time": r['compile_time']
                    })
        
        # Comparaciones cruzadas
        print(f"\n" + "=" * 70)
        print("🏆 COMPARACIONES Y RANKINGS")
        print("=" * 70)
        
        for test_name, results in all_results.items():
            if "error" in results:
                continue
                
            print(f"\n🎯 {test_name}:")
            
            # Ranking por velocidad de inferencia
            device_times = []
            for device in ["CPU", "GPU", "NPU"]:
                if device in results and results[device]["success"]:
                    device_times.append((device, results[device]["avg_time"]))
            
            device_times.sort(key=lambda x: x[1])  # Ordenar por tiempo (menor es mejor)
            
            if len(device_times) > 1:
                winner = device_times[0]
                print(f"   🥇 Ganador: {winner[0]} ({winner[1]:.2f}ms)")
                
                for i, (device, time) in enumerate(device_times[1:], 1):
                    speedup = time / winner[1]
                    print(f"   🥈 #{i+1}: {device} ({time:.2f}ms) - {speedup:.2f}x más lento")
        
        # Resumen general por dispositivo
        print(f"\n" + "=" * 70)
        print("📈 RESUMEN GENERAL POR DISPOSITIVO")
        print("=" * 70)
        
        device_stats = {}
        
        for device in ["CPU", "GPU", "NPU"]:
            if device_summary[device]:
                tests = device_summary[device]
                avg_times = [t["avg_time"] for t in tests]
                avg_fps = [t["fps"] for t in tests]
                compile_times = [t["compile_time"] for t in tests]
                
                # Calcular TOPS promedio para este dispositivo
                device_tops = []
                for test_name, results in all_results.items():
                    if device in results and results[device].get("success", False):
                        device_tops.append(results[device]["tops"])
                
                device_stats[device] = {
                    "tests_completed": len(tests),
                    "avg_time": np.mean(avg_times),
                    "avg_fps": np.mean(avg_fps),
                    "avg_tops": np.mean(device_tops) if device_tops else 0,
                    "max_tops": np.max(device_tops) if device_tops else 0,
                    "avg_compile_time": np.mean(compile_times)
                }
                
                print(f"\n{self.get_device_emoji(device)} {device} - Resumen:")
                print(f"   📊 Tests completados: {len(tests)}")
                print(f"   ⚡ Tiempo promedio: {np.mean(avg_times):.2f}ms")
                print(f"   🚀 FPS promedio: {np.mean(avg_fps):.1f}")
                if device_tops:
                    print(f"   ⚡ TOPS promedio: {np.mean(device_tops):.3f}")
                    print(f"   🏆 TOPS máximo: {np.max(device_tops):.3f}")
                print(f"   🔧 Compilación promedio: {np.mean(compile_times):.1f}ms")
                print(f"   📈 Mejor test: {min(tests, key=lambda x: x['avg_time'])['test']}")
                print(f"   📉 Peor test: {max(tests, key=lambda x: x['avg_time'])['test']}")
        
        # Ranking final por TOPS
        print(f"\n" + "=" * 70)
        print("📊 RANKING FINAL POR RENDIMIENTO (TOPS)")
        print("=" * 70)
        
        if device_stats:
            # Ordenar por TOPS promedio
            sorted_devices = sorted(device_stats.items(), key=lambda x: x[1]["avg_tops"], reverse=True)
            
            print(f"\n🏆 RANKING POR RENDIMIENTO PROMEDIO (TOPS):")
            for i, (device, stats) in enumerate(sorted_devices, 1):
                emoji = self.get_device_emoji(device)
                print(f"{i}. {emoji} {device}")
                print(f"   ⚡ TOPS promedio: {stats['avg_tops']:.3f}")
                print(f"   🏆 TOPS máximo: {stats['max_tops']:.3f}")
                print(f"   🚀 FPS promedio: {stats['avg_fps']:.1f}")
                print(f"   ⏱️  Tiempo promedio: {stats['avg_time']:.2f}ms")
                print(f"   🔧 Compilación: {stats['avg_compile_time']:.1f}ms")
                print(f"   ✅ Tests: {stats['tests_completed']}/5")
                print()
        
        # Comparación con especificaciones oficiales
        print(f"\n" + "=" * 70)
        print("📋 COMPARACIÓN CON ESPECIFICACIONES OFICIALES")
        print("=" * 70)
        
        # Especificaciones típicas de Intel (valores de referencia)
        intel_specs = {
            "NPU": {"typical_tops": 10.0, "description": "Intel NPU (típico 10-13 TOPS)"},
            "GPU": {"typical_tops": 50.0, "description": "Intel Arc iGPU (típico 30-100 TOPS)"},
            "CPU": {"typical_tops": 5.0, "description": "Intel CPU (típico 1-10 TOPS)"}
        }
        
        print("\n🔍 Comparación con valores típicos de Intel:")
        for device, stats in device_stats.items():
            if stats["tests_completed"] > 0:
                spec = intel_specs.get(device, {"typical_tops": 1.0, "description": f"{device} (sin especificación)"})
                measured_tops = stats["avg_tops"]
                typical_tops = spec["typical_tops"]
                percentage = (measured_tops / typical_tops) * 100
                
                emoji = self.get_device_emoji(device)
                print(f"\n{emoji} {device}:")
                print(f"   📊 Medido: {measured_tops:.3f} TOPS")
                print(f"   📋 Típico: {typical_tops:.1f} TOPS")
                print(f"   📈 Rendimiento: {percentage:.1f}% del típico")
                print(f"   💬 {spec['description']}")
        
        # Recomendaciones finales
        print(f"\n" + "=" * 70)
        print("💡 RECOMENDACIONES FINALES")
        print("=" * 70)
        
        gpu_working = len(device_summary["GPU"]) > 0
        npu_working = len(device_summary["NPU"]) > 0
        
        if gpu_working and npu_working:
            print("🎯 Tienes un ecosistema Intel completo:")
            print("   🎮 iGPU Intel Arc - Ideal para:")
            print("      • Modelos de visión por computadora (CNNs)")
            print("      • Procesamiento de imágenes grandes")
            print("      • Modelos con muchas operaciones paralelas")
            print("   📱 NPU Intel - Optimizada para:")
            print("      • Inferencia eficiente en energía")
            print("      • Modelos transformer y atención")
            print("      • Aplicaciones edge y móviles")
            print("   💻 CPU Intel - Mejor para:")
            print("      • Modelos pequeños y rápidos")
            print("      • Debugging y desarrollo")
            print("      • Latencia ultra-baja")
        elif gpu_working:
            print("🎮 Tu iGPU Intel Arc está funcionando excelentemente")
            print("   Úsala para modelos de visión y procesamiento paralelo")
        elif npu_working:
            print("📱 Tu NPU Intel está funcionando correctamente")
            print("   Úsala para inferencia eficiente y modelos optimizados")
        
        print(f"\n🎉 Benchmark extenso completado!")
    
    def get_device_emoji(self, device):
        """Retorna emoji para cada dispositivo"""
        emojis = {"CPU": "💻", "GPU": "🎮", "NPU": "📱"}
        return emojis.get(device, "🔧")

def main():
    """Función principal"""
    benchmark = IntelComprehensiveBenchmark()
    
    try:
        results = benchmark.run_comprehensive_benchmark()
        print(f"\n🚀 ¡Benchmark extenso completado exitosamente!")
        print(f"📊 Resultados guardados en memoria para análisis adicional")
        
        # Exportar resultados a XML
        try:
            from xml_exporter import XMLExporter
            exporter = XMLExporter()
            export_result = exporter.export_to_xml(results)
            
            if export_result["export_success"]:
                print(f"\n📤 EXPORTACIÓN XML COMPLETADA:")
                print(f"   📁 Archivo: {export_result['filename']}")
                print(f"   🔑 Hash único: {export_result['hardware_hash']}")
                print(f"   📍 Ubicación: {export_result['filepath']}")
                print(f"\n💡 El hash '{export_result['hardware_hash']}' identifica únicamente tu hardware")
                print(f"   • Úsalo en la web para verificar que los resultados son de tu equipo")
                print(f"   • Evita duplicados y mezcla de resultados de diferentes equipos")
            
        except ImportError as e:
            print(f"\n⚠️  No se pudo importar el exportador XML: {e}")
        except Exception as e:
            print(f"\n❌ Error durante la exportación XML: {str(e)[:100]}...")
            
    except Exception as e:
        print(f"\n❌ Error durante el benchmark: {str(e)[:100]}...")

if __name__ == "__main__":
    main()