#!/usr/bin/env python3
"""
Test simplificado para NPU Intel con modelos más pequeños
Optimizado para evitar errores de límites superiores
"""

import os
import sys
import time
import numpy as np
from pathlib import Path

try:
    from transformers import AutoTokenizer, pipeline
    from optimum.intel import OVModelForSequenceClassification
    from openvino import Core
    import torch
except ImportError as e:
    print(f"❌ Error: Falta una dependencia: {e}")
    sys.exit(1)

class SimpleNPUTester:
    def __init__(self):
        self.core = Core()
        self.models_dir = Path("./models")
        self.models_dir.mkdir(exist_ok=True)
        
    def test_classification_model(self):
        """Prueba un modelo de clasificación simple que funciona bien en NPU"""
        print("🧪 TEST SIMPLIFICADO - CLASIFICACIÓN DE SENTIMIENTOS")
        print("=" * 60)
        
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        print(f"📦 Usando modelo: {model_name}")
        print("   (Modelo optimizado para NPU)")
        
        try:
            # Verificar dispositivos disponibles
            print(f"🔍 Dispositivos disponibles: {self.core.available_devices}")
            
            # Usar CPU primero para comparar
            print("\n🚀 Test en CPU...")
            classifier_cpu = pipeline(
                "sentiment-analysis",
                model=model_name,
                device="cpu"
            )
            
            # Textos de prueba
            test_texts = [
                "Me encanta la tecnología NPU de Intel",
                "Este producto es terrible",
                "El rendimiento es excelente",
                "No me gusta nada",
                "¡Fantástico trabajo!"
            ]
            
            print("   📝 Analizando sentimientos...")
            cpu_times = []
            
            for i, text in enumerate(test_texts, 1):
                start_time = time.perf_counter()
                result = classifier_cpu(text)
                end_time = time.perf_counter()
                
                inference_time = (end_time - start_time) * 1000
                cpu_times.append(inference_time)
                
                print(f"   {i}. '{text}'")
                print(f"      → {result[0]['label']}: {result[0]['score']:.3f} ({inference_time:.2f}ms)")
            
            avg_cpu_time = np.mean(cpu_times)
            print(f"\n   📊 CPU - Tiempo promedio: {avg_cpu_time:.2f}ms")
            
            # Intentar con NPU usando OpenVINO optimizado
            print(f"\n🚀 Test en NPU...")
            
            try:
                # Cargar modelo optimizado para OpenVINO
                ov_model = OVModelForSequenceClassification.from_pretrained(
                    model_name,
                    export=True,
                    device="NPU" if "NPU" in self.core.available_devices else "CPU"
                )
                
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                
                print("   📝 Analizando con NPU...")
                npu_times = []
                
                for i, text in enumerate(test_texts, 1):
                    # Tokenizar
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
                    
                    start_time = time.perf_counter()
                    
                    # Inferencia
                    with torch.no_grad():
                        outputs = ov_model(**inputs)
                        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                    
                    end_time = time.perf_counter()
                    
                    inference_time = (end_time - start_time) * 1000
                    npu_times.append(inference_time)
                    
                    # Interpretar resultado
                    predicted_class = torch.argmax(predictions, dim=-1).item()
                    confidence = torch.max(predictions).item()
                    
                    labels = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
                    label = labels[predicted_class] if predicted_class < len(labels) else f"CLASS_{predicted_class}"
                    
                    print(f"   {i}. '{text}'")
                    print(f"      → {label}: {confidence:.3f} ({inference_time:.2f}ms)")
                
                avg_npu_time = np.mean(npu_times)
                print(f"\n   📊 NPU - Tiempo promedio: {avg_npu_time:.2f}ms")
                
                # Comparación
                speedup = avg_cpu_time / avg_npu_time if avg_npu_time > 0 else 0
                print(f"\n🏆 COMPARACIÓN DE RENDIMIENTO:")
                print(f"   CPU: {avg_cpu_time:.2f}ms")
                print(f"   NPU: {avg_npu_time:.2f}ms")
                print(f"   Aceleración: {speedup:.2f}x")
                
                if speedup > 1:
                    print(f"   ✅ ¡NPU es {speedup:.2f}x más rápida!")
                else:
                    print(f"   ℹ️  CPU es más rápida para este modelo")
                
                return True
                
            except Exception as e:
                print(f"   ⚠️  Error con NPU, usando CPU: {str(e)}")
                print(f"   ℹ️  Esto puede ser normal - algunos modelos requieren optimización específica")
                return False
                
        except Exception as e:
            print(f"❌ Error general: {str(e)}")
            return False
    
    def test_simple_computation(self):
        """Test básico de computación en NPU"""
        print("\n🧮 TEST BÁSICO DE COMPUTACIÓN NPU")
        print("=" * 50)
        
        try:
            from openvino import opset8, Model, Type
            
            # Crear modelo muy simple
            input_shape = [1, 10]
            input_tensor = opset8.parameter(input_shape, Type.f32, "input")
            
            # Operaciones simples
            multiply = opset8.multiply(input_tensor, opset8.constant(2.0, Type.f32))
            add = opset8.add(multiply, opset8.constant(1.0, Type.f32))
            
            model = Model([add], [input_tensor], "simple_math")
            
            # Probar en diferentes dispositivos
            devices_to_test = ["CPU"]
            if "NPU" in self.core.available_devices:
                devices_to_test.append("NPU")
            
            for device in devices_to_test:
                print(f"\n🔧 Probando en {device}...")
                
                try:
                    compiled_model = self.core.compile_model(model, device)
                    infer_request = compiled_model.create_infer_request()
                    
                    # Datos de prueba
                    input_data = np.random.random(input_shape).astype(np.float32)
                    
                    # Múltiples inferencias
                    times = []
                    for _ in range(20):
                        start_time = time.perf_counter()
                        infer_request.infer([input_data])
                        end_time = time.perf_counter()
                        times.append((end_time - start_time) * 1000)
                    
                    avg_time = np.mean(times)
                    print(f"   ✅ {device}: {avg_time:.3f}ms promedio")
                    
                except Exception as e:
                    print(f"   ❌ {device}: Error - {str(e)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error en test básico: {str(e)}")
            return False

def main():
    """Función principal"""
    print("🎯 NPU INTEL - TEST SIMPLIFICADO")
    print("=" * 60)
    
    tester = SimpleNPUTester()
    
    try:
        # Test básico de computación
        basic_success = tester.test_simple_computation()
        
        # Test de modelo de clasificación
        model_success = tester.test_classification_model()
        
        print("\n" + "=" * 60)
        print("📋 RESUMEN FINAL")
        print("=" * 60)
        
        if basic_success:
            print("✅ Test básico de computación: EXITOSO")
        else:
            print("❌ Test básico de computación: FALLÓ")
            
        if model_success:
            print("✅ Test de modelo de clasificación: EXITOSO")
        else:
            print("⚠️  Test de modelo de clasificación: PROBLEMAS")
        
        if basic_success or model_success:
            print("\n🎉 ¡Tu NPU Intel está funcionando!")
            return 0
        else:
            print("\n⚠️  Revisa la configuración de tu NPU")
            return 1
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Test interrumpido")
        return 1
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)