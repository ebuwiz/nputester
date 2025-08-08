"""
XML Export Module for Intel NPU Tester
Exporta resultados del benchmark y información del hardware a XML
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import os
import json
from datetime import datetime
import hashlib
from hardware_detector import HardwareDetector

class XMLExporter:
    def __init__(self):
        self.hardware_detector = HardwareDetector()
        
    def create_xml_structure(self, hardware_info, benchmark_results, test_metadata):
        """Crea la estructura XML completa"""
        
        # Elemento raíz
        root = ET.Element("intel_npu_benchmark_report")
        root.set("version", "1.0")
        root.set("generated_at", datetime.now().isoformat())
        root.set("hardware_hash", hardware_info["hardware_hash"])
        
        # Metadatos del test
        metadata = ET.SubElement(root, "test_metadata")
        ET.SubElement(metadata, "benchmark_version").text = test_metadata.get("version", "1.0")
        ET.SubElement(metadata, "test_duration_seconds").text = str(test_metadata.get("duration", 60))
        ET.SubElement(metadata, "total_tests").text = str(test_metadata.get("total_tests", 5))
        ET.SubElement(metadata, "test_date").text = test_metadata.get("date", datetime.now().isoformat())
        ET.SubElement(metadata, "tester_version").text = test_metadata.get("tester_version", "1.0")
        
        # Información del hardware
        hardware_section = ET.SubElement(root, "hardware_information")
        
        # Sistema
        system_info = ET.SubElement(hardware_section, "system")
        system_data = hardware_info["system"]
        ET.SubElement(system_info, "manufacturer").text = system_data["manufacturer"]
        ET.SubElement(system_info, "model").text = system_data["model_name"]
        ET.SubElement(system_info, "is_laptop").text = str(system_data["is_laptop"]).lower()
        ET.SubElement(system_info, "os_name").text = system_data["os_name"]
        ET.SubElement(system_info, "os_version").text = system_data["os_version"]
        ET.SubElement(system_info, "hostname").text = system_data["hostname"]
        
        # BIOS
        bios_info = ET.SubElement(system_info, "bios")
        bios_data = system_data["bios_version"]
        ET.SubElement(bios_info, "version").text = bios_data["version"]
        ET.SubElement(bios_info, "manufacturer").text = bios_data["manufacturer"]
        ET.SubElement(bios_info, "release_date").text = bios_data["release_date"]
        
        # Placa base
        motherboard_info = ET.SubElement(system_info, "motherboard")
        mb_data = system_data["motherboard"]
        ET.SubElement(motherboard_info, "manufacturer").text = mb_data["manufacturer"]
        ET.SubElement(motherboard_info, "product").text = mb_data["product"]
        ET.SubElement(motherboard_info, "version").text = mb_data["version"]
        
        # CPU
        cpu_info = ET.SubElement(hardware_section, "cpu")
        cpu_data = hardware_info["cpu"]
        ET.SubElement(cpu_info, "name").text = cpu_data["name"]
        ET.SubElement(cpu_info, "manufacturer").text = cpu_data.get("manufacturer", cpu_data["vendor"])
        ET.SubElement(cpu_info, "architecture").text = cpu_data["architecture"]
        ET.SubElement(cpu_info, "cores").text = str(cpu_data["cores"])
        ET.SubElement(cpu_info, "threads").text = str(cpu_data["threads"])
        ET.SubElement(cpu_info, "base_frequency").text = cpu_data["frequency_base"]
        ET.SubElement(cpu_info, "max_frequency").text = cpu_data["frequency_max"]
        ET.SubElement(cpu_info, "socket").text = cpu_data.get("socket", "Unknown")
        ET.SubElement(cpu_info, "family").text = str(cpu_data["family"])
        ET.SubElement(cpu_info, "model").text = str(cpu_data["model"])
        ET.SubElement(cpu_info, "stepping").text = str(cpu_data["stepping"])
        
        # Cache del CPU
        cache_info = ET.SubElement(cpu_info, "cache")
        ET.SubElement(cache_info, "l1").text = str(cpu_data["cache_l1"])
        ET.SubElement(cache_info, "l2").text = str(cpu_data["cache_l2"])
        ET.SubElement(cache_info, "l3").text = str(cpu_data["cache_l3"])
        
        # GPU
        gpu_section = ET.SubElement(hardware_section, "gpu_devices")
        for i, gpu_data in enumerate(hardware_info["gpu"]):
            gpu_info = ET.SubElement(gpu_section, "gpu")
            gpu_info.set("index", str(i))
            ET.SubElement(gpu_info, "name").text = gpu_data["name"]
            ET.SubElement(gpu_info, "memory").text = gpu_data["memory"]
            ET.SubElement(gpu_info, "driver_version").text = gpu_data["driver_version"]
            ET.SubElement(gpu_info, "driver_date").text = gpu_data["driver_date"]
            ET.SubElement(gpu_info, "resolution").text = gpu_data.get("resolution", "Unknown")
            ET.SubElement(gpu_info, "refresh_rate").text = gpu_data.get("refresh_rate", "Unknown")
            ET.SubElement(gpu_info, "status").text = gpu_data.get("status", "Unknown")
        
        # NPU
        npu_info = ET.SubElement(hardware_section, "npu")
        npu_data = hardware_info["npu"]
        ET.SubElement(npu_info, "detected").text = str(npu_data["detected"]).lower()
        ET.SubElement(npu_info, "name").text = npu_data["name"]
        ET.SubElement(npu_info, "driver_version").text = npu_data["driver_version"]
        ET.SubElement(npu_info, "device_id").text = npu_data["device_id"]
        ET.SubElement(npu_info, "status").text = npu_data.get("status", "Unknown")
        
        # Memoria RAM
        memory_info = ET.SubElement(hardware_section, "memory")
        memory_data = hardware_info["memory"]
        ET.SubElement(memory_info, "total_gb").text = str(memory_data["total_gb"])
        ET.SubElement(memory_info, "available_gb").text = str(memory_data["available_gb"])
        ET.SubElement(memory_info, "used_gb").text = str(memory_data["used_gb"])
        ET.SubElement(memory_info, "usage_percentage").text = str(memory_data["percentage_used"])
        
        # Módulos de memoria
        modules_section = ET.SubElement(memory_info, "modules")
        for i, module in enumerate(memory_data["modules"]):
            module_info = ET.SubElement(modules_section, "module")
            module_info.set("index", str(i))
            ET.SubElement(module_info, "capacity_gb").text = str(module["capacity_gb"])
            ET.SubElement(module_info, "speed_mhz").text = str(module["speed_mhz"])
            ET.SubElement(module_info, "manufacturer").text = module["manufacturer"]
            ET.SubElement(module_info, "part_number").text = module["part_number"]
            ET.SubElement(module_info, "memory_type").text = str(module["memory_type"])
            ET.SubElement(module_info, "form_factor").text = str(module["form_factor"])
            ET.SubElement(module_info, "bank_label").text = module["bank_label"]
            ET.SubElement(module_info, "device_locator").text = module["device_locator"]
        
        # Resultados del benchmark
        benchmark_section = ET.SubElement(root, "benchmark_results")
        
        # Resumen por dispositivo
        device_summary = ET.SubElement(benchmark_section, "device_summary")
        
        for device_name in ["CPU", "GPU", "NPU"]:
            device_results = self.calculate_device_summary(benchmark_results, device_name)
            if device_results["tests_completed"] > 0:
                device_element = ET.SubElement(device_summary, "device")
                device_element.set("name", device_name)
                
                ET.SubElement(device_element, "tests_completed").text = str(device_results["tests_completed"])
                ET.SubElement(device_element, "avg_time_ms").text = f"{device_results['avg_time']:.3f}"
                ET.SubElement(device_element, "avg_fps").text = f"{device_results['avg_fps']:.1f}"
                ET.SubElement(device_element, "avg_tops").text = f"{device_results['avg_tops']:.3f}"
                ET.SubElement(device_element, "max_tops").text = f"{device_results['max_tops']:.3f}"
                ET.SubElement(device_element, "avg_compile_time_ms").text = f"{device_results['avg_compile_time']:.1f}"
                ET.SubElement(device_element, "best_test").text = device_results["best_test"]
                ET.SubElement(device_element, "worst_test").text = device_results["worst_test"]
        
        # Resultados detallados por test
        detailed_results = ET.SubElement(benchmark_section, "detailed_results")
        
        for test_name, test_results in benchmark_results.items():
            if "error" in test_results:
                # Test con error
                test_element = ET.SubElement(detailed_results, "test")
                test_element.set("name", test_name)
                test_element.set("status", "failed")
                ET.SubElement(test_element, "error").text = test_results["error"]
            else:
                # Test exitoso
                test_element = ET.SubElement(detailed_results, "test")
                test_element.set("name", test_name)
                test_element.set("status", "completed")
                
                for device_name in ["CPU", "GPU", "NPU"]:
                    if device_name in test_results and test_results[device_name].get("success", False):
                        device_result = test_results[device_name]
                        
                        device_element = ET.SubElement(test_element, "device_result")
                        device_element.set("device", device_name)
                        
                        ET.SubElement(device_element, "compile_time_ms").text = f"{device_result['compile_time']:.1f}"
                        # Calcular iteraciones basándose en throughput_per_second si está disponible
                        iterations = device_result.get('iterations', 
                                                     int(device_result.get('throughput_per_second', 1000)))
                        ET.SubElement(device_element, "iterations").text = str(iterations)
                        # Calcular total_time basándose en avg_time y iteraciones
                        total_time = device_result.get('total_time', device_result['avg_time'] * iterations)
                        ET.SubElement(device_element, "total_time_ms").text = f"{total_time:.1f}"
                        ET.SubElement(device_element, "avg_time_ms").text = f"{device_result['avg_time']:.3f}"
                        ET.SubElement(device_element, "std_time_ms").text = f"{device_result['std_time']:.3f}"
                        ET.SubElement(device_element, "min_time_ms").text = f"{device_result['min_time']:.3f}"
                        ET.SubElement(device_element, "max_time_ms").text = f"{device_result['max_time']:.3f}"
                        ET.SubElement(device_element, "p95_time_ms").text = f"{device_result['p95_time']:.3f}"
                        ET.SubElement(device_element, "p99_time_ms").text = f"{device_result['p99_time']:.3f}"
                        ET.SubElement(device_element, "fps").text = f"{device_result['fps']:.1f}"
                        ET.SubElement(device_element, "tops").text = f"{device_result['tops']:.3f}"
                        ET.SubElement(device_element, "stability_score").text = f"{device_result.get('stability_score', 0):.3f}"
        
        # Ranking final
        ranking_section = ET.SubElement(benchmark_section, "final_ranking")
        device_rankings = self.calculate_device_rankings(benchmark_results)
        
        for i, (device_name, stats) in enumerate(device_rankings):
            rank_element = ET.SubElement(ranking_section, "rank")
            rank_element.set("position", str(i + 1))
            rank_element.set("device", device_name)
            
            ET.SubElement(rank_element, "avg_tops").text = f"{stats['avg_tops']:.3f}"
            ET.SubElement(rank_element, "max_tops").text = f"{stats['max_tops']:.3f}"
            ET.SubElement(rank_element, "avg_fps").text = f"{stats['avg_fps']:.1f}"
            ET.SubElement(rank_element, "tests_completed").text = str(stats['tests_completed'])
        
        return root
    
    def calculate_device_summary(self, benchmark_results, device_name):
        """Calcula resumen para un dispositivo específico"""
        device_tests = []
        device_tops = []
        
        for test_name, results in benchmark_results.items():
            if "error" not in results and device_name in results and results[device_name].get("success", False):
                r = results[device_name]
                device_tests.append({
                    "test": test_name,
                    "avg_time": r['avg_time'],
                    "fps": r['fps'],
                    "compile_time": r['compile_time']
                })
                device_tops.append(r['tops'])
        
        if not device_tests:
            return {"tests_completed": 0}
        
        avg_times = [t["avg_time"] for t in device_tests]
        avg_fps = [t["fps"] for t in device_tests]
        compile_times = [t["compile_time"] for t in device_tests]
        
        return {
            "tests_completed": len(device_tests),
            "avg_time": sum(avg_times) / len(avg_times),
            "avg_fps": sum(avg_fps) / len(avg_fps),
            "avg_tops": sum(device_tops) / len(device_tops),
            "max_tops": max(device_tops),
            "avg_compile_time": sum(compile_times) / len(compile_times),
            "best_test": min(device_tests, key=lambda x: x['avg_time'])['test'],
            "worst_test": max(device_tests, key=lambda x: x['avg_time'])['test']
        }
    
    def calculate_device_rankings(self, benchmark_results):
        """Calcula ranking de dispositivos por TOPS"""
        device_stats = {}
        
        for device_name in ["CPU", "GPU", "NPU"]:
            summary = self.calculate_device_summary(benchmark_results, device_name)
            if summary["tests_completed"] > 0:
                device_stats[device_name] = summary
        
        # Ordenar por TOPS promedio
        return sorted(device_stats.items(), key=lambda x: x[1]["avg_tops"], reverse=True)
    
    def prettify_xml(self, elem):
        """Formatea el XML para que sea legible"""
        rough_string = ET.tostring(elem, 'utf-8')
        reparsed = minidom.parseString(rough_string)
        return reparsed.toprettyxml(indent="  ")
    
    def export_to_xml(self, benchmark_results, output_dir="exports"):
        """Exporta los resultados a XML"""
        print("📊 Iniciando exportación a XML...")
        
        # Crear directorio de exportación
        os.makedirs(output_dir, exist_ok=True)
        
        # Obtener información del hardware
        hardware_info = self.hardware_detector.get_complete_hardware_info()
        
        # Metadatos del test
        test_metadata = {
            "version": "1.0",
            "duration": 60,
            "total_tests": len(benchmark_results),
            "date": datetime.now().isoformat(),
            "tester_version": "Intel NPU Tester v1.0"
        }
        
        # Crear estructura XML
        xml_root = self.create_xml_structure(hardware_info, benchmark_results, test_metadata)
        
        # Generar nombre de archivo con hash
        hardware_hash = hardware_info["hardware_hash"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"intel_npu_benchmark_{hardware_hash}_{timestamp}.xml"
        filepath = os.path.join(output_dir, filename)
        
        # Guardar XML
        xml_content = self.prettify_xml(xml_root)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(xml_content)
        
        print(f"✅ Exportación completada:")
        print(f"   📁 Archivo: {filename}")
        print(f"   📍 Ruta: {os.path.abspath(filepath)}")
        print(f"   🔑 Hash del hardware: {hardware_hash}")
        print(f"   📊 Tests exportados: {len(benchmark_results)}")
        
        # Información adicional sobre el hash
        print(f"\n🔍 Información del hash '{hardware_hash}':")
        print(f"   • Generado a partir de: CPU, Modelo, RAM, GPU, BIOS, Placa base")
        print(f"   • Algoritmo: SHA-256 (primeros 16 caracteres)")
        print(f"   • Propósito: Identificar únicamente este hardware")
        print(f"   • Validación web: Verificar que coincida con el hardware reportado")
        
        return {
            "filepath": filepath,
            "filename": filename,
            "hardware_hash": hardware_hash,
            "hardware_info": hardware_info,
            "export_success": True
        }

def main():
    """Función de prueba"""
    # Ejemplo de uso
    exporter = XMLExporter()
    
    # Resultados de ejemplo (normalmente vendrían del benchmark)
    sample_results = {
        "Test Example": {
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
                "tops": 8.0
            }
        }
    }
    
    result = exporter.export_to_xml(sample_results)
    print(f"Exportación de prueba: {result['export_success']}")

if __name__ == "__main__":
    main()