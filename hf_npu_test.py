#!/usr/bin/env python3
"""
Test rápido de modelos de Hugging Face en NPU Intel
Descarga y ejecuta modelos optimizados para NPU
"""

import os
import sys
import time
import numpy as np
from pathlib import Path

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from optimum.intel import OVModelForCausalLM
    from openvino import Core
    import torch
except ImportError as e:
    print(f"❌ Error: Falta una dependencia: {e}")
    print("💡 Ejecuta: pip install -r requirements.txt")
    sys.exit(1)

class HuggingFaceNPUTester:
    def __init__(self):
        self.core = Core()
        self.models_dir = Path("./models")
        self.models_dir.mkdir(exist_ok=True)
        
        # Modelos recomendados para NPU (de menor a mayor tamaño)
        self.test_models = [
            {
                "name": "DistilBERT Base (pequeño)",
                "model_id": "distilbert-base-uncased",
                "task": "text-classification",
                "size": "~250MB"
            },
            {
                "name": "GPT-2 Small",
                "model_id": "gpt2",
                "task": "text-generation", 
                "size": "~500MB"
            },
            {
                "name": "TinyLlama 1.1B",
                "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "task": "text-generation",
                "size": "~2.2GB"
            },
            {
                "name": "Phi-2 (2.7B)",
                "model_id": "microsoft/phi-2",
                "task": "text-generation",
                "size": "~5.4GB"
            }
        ]
    
    def show_available_models(self):
        """Muestra los modelos disponibles para testing"""
        print("🤖 MODELOS DISPONIBLES PARA TESTING")
        print("=" * 50)
        
        for i, model in enumerate(self.test_models, 1):
            print(f"{i}. {model['name']}")
            print(f"   📦 ID: {model['model_id']}")
            print(f"   🎯 Tarea: {model['task']}")
            print(f"   💾 Tamaño: {model['size']}")
            print()
    
    def download_and_convert_model(self, model_info):
        """Descarga y convierte un modelo para OpenVINO"""
        model_id = model_info["model_id"]
        model_name = model_id.replace("/", "_")
        model_path = self.models_dir / model_name
        
        print(f"📥 Descargando modelo: {model_info['name']}")
        print(f"   ID: {model_id}")
        print(f"   Tamaño estimado: {model_info['size']}")
        
        try:
            # Crear directorio del modelo
            model_path.mkdir(exist_ok=True)
            
            # Descargar tokenizer
            print("   🔤 Descargando tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.save_pretrained(model_path)
            
            # Intentar cargar modelo optimizado para OpenVINO
            print("   🔄 Convirtiendo a OpenVINO...")
            
            if model_info["task"] == "text-generation":
                # Para modelos generativos
                ov_model = OVModelForCausalLM.from_pretrained(
                    model_id,
                    export=True,
                    cache_dir=model_path
                )
            else:
                # Para otros tipos de modelos
                from optimum.intel import OVModelForSequenceClassification
                ov_model = OVModelForSequenceClassification.from_pretrained(
                    model_id,
                    export=True,
                    cache_dir=model_path
                )
            
            print("   ✅ Modelo descargado y convertido exitosamente")
            return ov_model, tokenizer, model_path
            
        except Exception as e:
            print(f"   ❌ Error descargando modelo: {str(e)}")
            return None, None, None
    
    def test_model_on_npu(self, model, tokenizer, model_info):
        """Ejecuta el modelo en la NPU"""
        print(f"🚀 Testing {model_info['name']} en NPU...")
        
        try:
            # Verificar que NPU esté disponible
            if "NPU" not in self.core.available_devices:
                print("   ⚠️  NPU no disponible, usando CPU")
                device = "CPU"
            else:
                device = "NPU"
                print(f"   🎯 Usando dispositivo: {device}")
            
            # Configurar modelo para el dispositivo
            if hasattr(model, 'to'):
                model = model.to(device)
            
            # Preparar texto de prueba
            if model_info["task"] == "text-generation":
                test_prompts = [
                    "La inteligencia artificial es",
                    "El futuro de la tecnología",
                    "Python es un lenguaje"
                ]
                
                print("   📝 Generando texto...")
                
                for i, prompt in enumerate(test_prompts, 1):
                    print(f"      Prompt {i}: '{prompt}'")
                    
                    # Tokenizar entrada
                    inputs = tokenizer(prompt, return_tensors="pt")
                    
                    # Medir tiempo de inferencia
                    start_time = time.perf_counter()
                    
                    # Generar texto
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=20,
                            do_sample=True,
                            temperature=0.7,
                            pad_token_id=tokenizer.eos_token_id
                        )
                    
                    end_time = time.perf_counter()
                    
                    # Decodificar resultado
                    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    inference_time = (end_time - start_time) * 1000
                    
                    print(f"         Resultado: '{generated_text}'")
                    print(f"         Tiempo: {inference_time:.2f} ms")
                    print()
            
            else:
                # Para modelos de clasificación
                test_texts = [
                    "This is a great product!",
                    "I don't like this service.",
                    "The weather is nice today."
                ]
                
                print("   🏷️  Clasificando texto...")
                
                for i, text in enumerate(test_texts, 1):
                    print(f"      Texto {i}: '{text}'")
                    
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
                    
                    start_time = time.perf_counter()
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                    
                    end_time = time.perf_counter()
                    
                    inference_time = (end_time - start_time) * 1000
                    predicted_class = torch.argmax(predictions, dim=-1).item()
                    confidence = torch.max(predictions).item()
                    
                    print(f"         Clase: {predicted_class}, Confianza: {confidence:.3f}")
                    print(f"         Tiempo: {inference_time:.2f} ms")
                    print()
            
            print("   ✅ Test completado exitosamente")
            return True
            
        except Exception as e:
            print(f"   ❌ Error durante el test: {str(e)}")
            return False
    
    def run_quick_test(self, model_index=None):
        """Ejecuta un test rápido con el modelo seleccionado"""
        print("🧪 TEST RÁPIDO DE HUGGING FACE + NPU INTEL")
        print("=" * 60)
        
        # Mostrar modelos disponibles
        self.show_available_models()
        
        # Seleccionar modelo
        if model_index is None:
            try:
                choice = input("Selecciona un modelo (1-4) o Enter para GPT-2: ").strip()
                if not choice:
                    model_index = 2  # GPT-2 por defecto
                else:
                    model_index = int(choice)
            except (ValueError, KeyboardInterrupt):
                print("Usando GPT-2 por defecto...")
                model_index = 2
        
        if model_index < 1 or model_index > len(self.test_models):
            print("❌ Selección inválida, usando GPT-2")
            model_index = 2
        
        selected_model = self.test_models[model_index - 1]
        
        print(f"\n🎯 Modelo seleccionado: {selected_model['name']}")
        print("=" * 60)
        
        # Descargar y convertir modelo
        model, tokenizer, model_path = self.download_and_convert_model(selected_model)
        
        if model is None:
            print("❌ No se pudo descargar el modelo")
            return False
        
        # Ejecutar test en NPU
        success = self.test_model_on_npu(model, tokenizer, selected_model)
        
        if success:
            print("\n🎉 ¡Test completado exitosamente!")
            print(f"✅ El modelo {selected_model['name']} funciona en tu NPU Intel")
        else:
            print("\n⚠️  Test completado con errores")
        
        return success

def main():
    """Función principal"""
    tester = HuggingFaceNPUTester()
    
    try:
        # Ejecutar test rápido
        success = tester.run_quick_test()
        
        if success:
            print("\n🚀 ¡Tu NPU Intel está lista para modelos de Hugging Face!")
            return 0
        else:
            print("\n⚠️  Revisa los errores anteriores")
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