import torch
import psutil
import platform
from pathlib import Path

def check_hardware():
    """Check available hardware for training"""
    print("=== HARDWARE CHECK ===\n")
    
    # System info
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"CPU: {platform.processor()}")
    print(f"CPU Cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical")
    
    # Memory
    memory = psutil.virtual_memory()
    print(f"RAM: {memory.total // (1024**3)} GB total, {memory.available // (1024**3)} GB available")
    
    # GPU info
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_properties(i)
            memory_gb = gpu.total_memory / (1024**3)
            print(f"GPU {i}: {gpu.name}")
            print(f"  Memory: {memory_gb:.1f} GB")
            print(f"  Compute Capability: {gpu.major}.{gpu.minor}")
    else:
        print("No CUDA GPU detected - will use CPU")
    
    # Storage
    disk = psutil.disk_usage('.')
    print(f"\nDisk space: {disk.free // (1024**3)} GB free of {disk.total // (1024**3)} GB total")
    
    # Training recommendations
    print("\n=== TRAINING RECOMMENDATIONS ===")
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if gpu_memory >= 12:
            print("✅ Excellent GPU - can train with batch size 32-64")
            print("⏱️  Estimated time: 8-15 hours per epoch")
        elif gpu_memory >= 8:
            print("✅ Good GPU - recommend batch size 16-32")
            print("⏱️  Estimated time: 12-20 hours per epoch")
        elif gpu_memory >= 6:
            print("⚠️  Moderate GPU - recommend batch size 8-16")
            print("⏱️  Estimated time: 20-30 hours per epoch")
        else:
            print("⚠️  Limited GPU memory - batch size 4-8")
            print("⏱️  Estimated time: 30+ hours per epoch")
    else:
        print("⚠️  CPU training will be very slow")
        print("⏱️  Estimated time: 3-10 days per epoch")
        print("💡 Consider using Google Colab or cloud training")
    
    # Subset recommendation
    total_ram_gb = memory.total // (1024**3)
    if total_ram_gb < 16:
        print("\n💡 Recommendation: Start with 10,000 image subset")
    else:
        print("\n💡 You can handle the full dataset")

if __name__ == "__main__":
    check_hardware()
