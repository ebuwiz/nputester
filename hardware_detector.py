"""
Hardware Detection Module for Intel NPU Tester
Detecta información del hardware del sistema para exportar a XML
"""

import platform
import psutil
import subprocess
import json
import re
import hashlib
from datetime import datetime
import cpuinfo
import wmi

class HardwareDetector:
    def __init__(self):
        self.wmi_conn = wmi.WMI()
        
    def get_cpu_info(self):
        """Obtiene información detallada del CPU"""
        try:
            cpu_info = cpuinfo.get_cpu_info()
            
            # Información básica del CPU
            cpu_data = {
                "name": cpu_info.get('brand_raw', 'Unknown CPU'),
                "architecture": cpu_info.get('arch', platform.machine()),
                "cores": psutil.cpu_count(logical=False),
                "threads": psutil.cpu_count(logical=True),
                "frequency_base": cpu_info.get('hz_advertised_friendly', 'Unknown'),
                "frequency_max": cpu_info.get('hz_actual_friendly', 'Unknown'),
                "vendor": cpu_info.get('vendor_id_raw', 'Unknown'),
                "family": cpu_info.get('family', 'Unknown'),
                "model": cpu_info.get('model', 'Unknown'),
                "stepping": cpu_info.get('stepping', 'Unknown'),
                "cache_l1": cpu_info.get('l1_data_cache_size', 'Unknown'),
                "cache_l2": cpu_info.get('l2_cache_size', 'Unknown'),
                "cache_l3": cpu_info.get('l3_cache_size', 'Unknown'),
                "flags": cpu_info.get('flags', [])
            }
            
            # Información adicional de WMI
            try:
                for processor in self.wmi_conn.Win32_Processor():
                    cpu_data.update({
                        "socket": processor.SocketDesignation or "Unknown",
                        "manufacturer": processor.Manufacturer or cpu_data["vendor"],
                        "description": processor.Description or cpu_data["name"],
                        "max_clock_speed": f"{processor.MaxClockSpeed} MHz" if processor.MaxClockSpeed else "Unknown",
                        "current_clock_speed": f"{processor.CurrentClockSpeed} MHz" if processor.CurrentClockSpeed else "Unknown",
                        "voltage": f"{processor.CurrentVoltage/10:.1f}V" if processor.CurrentVoltage else "Unknown"
                    })
                    break  # Solo el primer procesador
            except Exception as e:
                print(f"⚠️  No se pudo obtener información adicional del CPU: {e}")
            
            return cpu_data
            
        except Exception as e:
            print(f"❌ Error obteniendo información del CPU: {e}")
            return {"name": "Unknown CPU", "cores": psutil.cpu_count(logical=False), "threads": psutil.cpu_count(logical=True)}
    
    def get_gpu_info(self):
        """Obtiene información de la GPU"""
        gpu_list = []
        
        try:
            # Información de WMI
            for gpu in self.wmi_conn.Win32_VideoController():
                if gpu.Name and "Microsoft" not in gpu.Name:  # Filtrar adaptadores virtuales
                    gpu_data = {
                        "name": gpu.Name or "Unknown GPU",
                        "driver_version": gpu.DriverVersion or "Unknown",
                        "driver_date": str(gpu.DriverDate)[:8] if gpu.DriverDate else "Unknown",
                        "memory": f"{gpu.AdapterRAM // (1024**3)} GB" if gpu.AdapterRAM else "Unknown",
                        "resolution": f"{gpu.CurrentHorizontalResolution}x{gpu.CurrentVerticalResolution}" if gpu.CurrentHorizontalResolution else "Unknown",
                        "refresh_rate": f"{gpu.CurrentRefreshRate} Hz" if gpu.CurrentRefreshRate else "Unknown",
                        "pnp_device_id": gpu.PNPDeviceID or "Unknown",
                        "status": gpu.Status or "Unknown"
                    }
                    gpu_list.append(gpu_data)
        except Exception as e:
            print(f"⚠️  Error obteniendo información de GPU: {e}")
        
        # Si no encontramos GPUs, agregar una entrada genérica
        if not gpu_list:
            gpu_list.append({"name": "Unknown GPU", "memory": "Unknown", "driver_version": "Unknown"})
        
        return gpu_list
    
    def get_npu_info(self):
        """Obtiene información del NPU Intel"""
        npu_data = {
            "detected": False,
            "name": "Unknown NPU",
            "driver_version": "Unknown",
            "device_id": "Unknown"
        }
        
        try:
            # Buscar NPU en dispositivos PnP
            for device in self.wmi_conn.Win32_PnPEntity():
                if device.Name and any(keyword in device.Name.lower() for keyword in ['npu', 'neural', 'ai']):
                    npu_data.update({
                        "detected": True,
                        "name": device.Name,
                        "device_id": device.DeviceID or "Unknown",
                        "status": device.Status or "Unknown",
                        "manufacturer": device.Manufacturer or "Unknown"
                    })
                    break
            
            # Buscar en dispositivos de sistema
            if not npu_data["detected"]:
                for device in self.wmi_conn.Win32_SystemDriver():
                    if device.Name and any(keyword in device.Name.lower() for keyword in ['npu', 'neural', 'ai', 'intel']):
                        if 'npu' in device.Name.lower():
                            npu_data.update({
                                "detected": True,
                                "name": device.DisplayName or device.Name,
                                "driver_version": device.Version or "Unknown",
                                "status": device.State or "Unknown"
                            })
                            break
                            
        except Exception as e:
            print(f"⚠️  Error detectando NPU: {e}")
        
        return npu_data
    
    def get_memory_info(self):
        """Obtiene información de la memoria RAM"""
        try:
            # Información básica de psutil
            memory = psutil.virtual_memory()
            
            memory_data = {
                "total_gb": round(memory.total / (1024**3), 2),
                "available_gb": round(memory.available / (1024**3), 2),
                "used_gb": round(memory.used / (1024**3), 2),
                "percentage_used": memory.percent,
                "modules": []
            }
            
            # Información detallada de módulos de memoria
            try:
                for memory_module in self.wmi_conn.Win32_PhysicalMemory():
                    module_data = {
                        "capacity_gb": round(int(memory_module.Capacity) / (1024**3), 2) if memory_module.Capacity else 0,
                        "speed_mhz": memory_module.Speed or "Unknown",
                        "manufacturer": memory_module.Manufacturer or "Unknown",
                        "part_number": memory_module.PartNumber or "Unknown",
                        "serial_number": memory_module.SerialNumber or "Unknown",
                        "memory_type": memory_module.MemoryType or "Unknown",
                        "form_factor": memory_module.FormFactor or "Unknown",
                        "bank_label": memory_module.BankLabel or "Unknown",
                        "device_locator": memory_module.DeviceLocator or "Unknown"
                    }
                    memory_data["modules"].append(module_data)
            except Exception as e:
                print(f"⚠️  No se pudo obtener información detallada de memoria: {e}")
            
            return memory_data
            
        except Exception as e:
            print(f"❌ Error obteniendo información de memoria: {e}")
            return {"total_gb": 0, "available_gb": 0, "used_gb": 0, "percentage_used": 0, "modules": []}
    
    def get_system_info(self):
        """Obtiene información general del sistema"""
        try:
            system_data = {
                "os_name": platform.system(),
                "os_version": platform.version(),
                "os_release": platform.release(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "hostname": platform.node(),
                "python_version": platform.python_version(),
                "is_laptop": self.detect_laptop(),
                "model_name": self.get_computer_model(),
                "manufacturer": self.get_computer_manufacturer(),
                "bios_version": self.get_bios_info(),
                "motherboard": self.get_motherboard_info()
            }
            
            return system_data
            
        except Exception as e:
            print(f"❌ Error obteniendo información del sistema: {e}")
            return {"os_name": platform.system(), "is_laptop": False, "model_name": "Unknown"}
    
    def detect_laptop(self):
        """Detecta si es un portátil"""
        try:
            # Método 1: Buscar batería
            for battery in self.wmi_conn.Win32_Battery():
                if battery.Name:
                    return True
            
            # Método 2: Buscar en chassis
            for chassis in self.wmi_conn.Win32_SystemEnclosure():
                if chassis.ChassisTypes:
                    # Tipos de chassis para portátiles: 8, 9, 10, 14
                    laptop_types = [8, 9, 10, 14]
                    if any(chassis_type in laptop_types for chassis_type in chassis.ChassisTypes):
                        return True
            
            return False
            
        except Exception as e:
            print(f"⚠️  Error detectando tipo de equipo: {e}")
            return False
    
    def get_computer_model(self):
        """Obtiene el modelo del ordenador"""
        try:
            for computer in self.wmi_conn.Win32_ComputerSystem():
                model = computer.Model
                if model and model.strip() and model.strip() != "System Product Name":
                    return model.strip()
            
            # Método alternativo
            for computer in self.wmi_conn.Win32_ComputerSystemProduct():
                name = computer.Name
                if name and name.strip() and name.strip() != "System Product Name":
                    return name.strip()
            
            return "Unknown Model"
            
        except Exception as e:
            print(f"⚠️  Error obteniendo modelo: {e}")
            return "Unknown Model"
    
    def get_computer_manufacturer(self):
        """Obtiene el fabricante del ordenador"""
        try:
            for computer in self.wmi_conn.Win32_ComputerSystem():
                manufacturer = computer.Manufacturer
                if manufacturer and manufacturer.strip():
                    return manufacturer.strip()
            
            return "Unknown Manufacturer"
            
        except Exception as e:
            print(f"⚠️  Error obteniendo fabricante: {e}")
            return "Unknown Manufacturer"
    
    def get_bios_info(self):
        """Obtiene información del BIOS"""
        try:
            for bios in self.wmi_conn.Win32_BIOS():
                return {
                    "version": bios.SMBIOSBIOSVersion or "Unknown",
                    "manufacturer": bios.Manufacturer or "Unknown",
                    "release_date": str(bios.ReleaseDate)[:8] if bios.ReleaseDate else "Unknown",
                    "serial_number": bios.SerialNumber or "Unknown"
                }
            
            return {"version": "Unknown", "manufacturer": "Unknown"}
            
        except Exception as e:
            print(f"⚠️  Error obteniendo información del BIOS: {e}")
            return {"version": "Unknown", "manufacturer": "Unknown"}
    
    def get_motherboard_info(self):
        """Obtiene información de la placa base"""
        try:
            for board in self.wmi_conn.Win32_BaseBoard():
                return {
                    "manufacturer": board.Manufacturer or "Unknown",
                    "product": board.Product or "Unknown",
                    "version": board.Version or "Unknown",
                    "serial_number": board.SerialNumber or "Unknown"
                }
            
            return {"manufacturer": "Unknown", "product": "Unknown"}
            
        except Exception as e:
            print(f"⚠️  Error obteniendo información de la placa base: {e}")
            return {"manufacturer": "Unknown", "product": "Unknown"}
    
    def generate_hardware_hash(self, hardware_info):
        """Genera un hash único basado en el hardware"""
        # Crear una cadena única basada en características del hardware
        hash_components = [
            hardware_info["cpu"]["name"],
            str(hardware_info["cpu"]["cores"]),
            str(hardware_info["cpu"]["threads"]),
            hardware_info["system"]["model_name"],
            hardware_info["system"]["manufacturer"],
            str(hardware_info["memory"]["total_gb"]),
            hardware_info["gpu"][0]["name"] if hardware_info["gpu"] else "no_gpu",
            hardware_info["system"]["bios_version"]["serial_number"],
            hardware_info["system"]["motherboard"]["serial_number"]
        ]
        
        # Crear hash SHA-256
        hash_string = "|".join(str(component) for component in hash_components)
        hardware_hash = hashlib.sha256(hash_string.encode('utf-8')).hexdigest()[:16]
        
        return hardware_hash
    
    def get_complete_hardware_info(self):
        """Obtiene toda la información del hardware"""
        print("🔍 Detectando información del hardware...")
        
        hardware_info = {
            "detection_timestamp": datetime.now().isoformat(),
            "cpu": self.get_cpu_info(),
            "gpu": self.get_gpu_info(),
            "npu": self.get_npu_info(),
            "memory": self.get_memory_info(),
            "system": self.get_system_info()
        }
        
        # Generar hash único
        hardware_info["hardware_hash"] = self.generate_hardware_hash(hardware_info)
        
        print(f"✅ Hardware detectado - Hash: {hardware_info['hardware_hash']}")
        
        return hardware_info

if __name__ == "__main__":
    detector = HardwareDetector()
    info = detector.get_complete_hardware_info()
    print(json.dumps(info, indent=2, ensure_ascii=False))