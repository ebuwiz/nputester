#!/usr/bin/env python3
"""
Test específico para los modelos 4 y 5 que están fallando
"""

import numpy as np
from openvino.runtime import Core
from openvino.runtime import opset8
from openvino.runtime import Type, Model

def create_batch_processing_model():
    """Modelo para procesamiento por lotes (batch processing)"""
    print("🏗️  Creando modelo de procesamiento por lotes...")
    
    # Batch size más grande: 32x512 (como está configurado)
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

def create_transformer_like_model():
    """Modelo similar a transformer (atención simplificada)"""
    print("🏗️  Creando modelo tipo transformer...")
    
    # Sequence length: 128, embedding dim: 512 (como está configurado)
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

def test_model(model, input_data, model_name):
    """Test básico de un modelo"""
    print(f"\n🧪 Probando {model_name}...")
    
    core = Core()
    devices = ["CPU", "GPU", "NPU"]
    
    for device in devices:
        try:
            print(f"   🔧 Compilando en {device}...")
            compiled_model = core.compile_model(model, device)
            
            print(f"   🚀 Ejecutando inferencia en {device}...")
            infer_request = compiled_model.create_infer_request()
            result = infer_request.infer([input_data])
            
            print(f"   ✅ {device}: OK - Output shape: {result[0].shape}")
            
        except Exception as e:
            print(f"   ❌ {device}: ERROR - {str(e)}")

def main():
    print("🔍 DIAGNÓSTICO DE MODELOS 4 Y 5")
    print("=" * 50)
    
    # Test 4: Batch Processing
    try:
        print("\n📦 TEST 4: Batch Processing Grande")
        model4 = create_batch_processing_model()
        input_data4 = np.random.random([32, 512]).astype(np.float32)
        test_model(model4, input_data4, "Batch Processing")
    except Exception as e:
        print(f"❌ Error creando modelo 4: {e}")
    
    # Test 5: Transformer
    try:
        print("\n🤖 TEST 5: Transformer Grande")
        model5 = create_transformer_like_model()
        input_data5 = np.random.random([1, 128, 512]).astype(np.float32)
        test_model(model5, input_data5, "Transformer")
    except Exception as e:
        print(f"❌ Error creando modelo 5: {e}")

if __name__ == "__main__":
    main()