#!/usr/bin/env python3
"""
Phase 1 Pre-Implementation Check Script
checks for environment requirements, as well as downloads model and data
"""

import sys
import torch
from pathlib import Path
import os

# Configure organized data/model storage
DATA_DIR = Path("./phase1_data")
MODEL_CACHE_DIR = DATA_DIR / "models"
DATASET_DIR = DATA_DIR / "datasets"


def setup_directories():
    """Create organized directory structure for reuse"""
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_CACHE_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)
    print(f"📁 Data will be stored in: {DATA_DIR.absolute()}")


def print_section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def detect_best_device():
    """Universal device detection for Mac M4, RTX4090, or CPU"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ CUDA GPU available: {gpu_name}")
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ MPS (Mac GPU) available")
    else:
        device = torch.device("cpu")
        print("⚠️  Using CPU (no GPU available)")

    return device


def check_environment():
    print_section("1. ENVIRONMENT & DEVICE CHECK")

    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")

    device = detect_best_device()
    print(f"Selected device: {device}")

    # Check required libraries
    libraries = {
        'timm': None,
        'peft': None,
        'transformers': None,
        'torchvision': None
    }

    for lib in libraries:
        try:
            module = __import__(lib)
            libraries[lib] = getattr(module, '__version__', 'imported successfully')
            print(f"✅ {lib}: {libraries[lib]}")
        except ImportError:
            libraries[lib] = "NOT INSTALLED"
            print(f"❌ {lib}: NOT INSTALLED")

    return device, libraries


def inspect_dino_model():
    print_section("2. DINO MODEL STRUCTURE INSPECTION")

    try:
        import timm

        # Set timm cache directory for organized storage
        os.environ['TORCH_HOME'] = str(MODEL_CACHE_DIR)

        # Load DINO model
        print("📥 Downloading/Loading DINO ViT-B/16...")
        print(f"   Model will be cached in: {MODEL_CACHE_DIR}")
        print("   Expected download size: ~350MB (first time only)")

        model = timm.create_model('vit_base_patch16_224.dino', pretrained=True)

        print(f"✅ Model loaded successfully")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Inspect attention layer structure
        print("\n--- ATTENTION LAYER STRUCTURE ---")

        # Look at first transformer block to understand structure
        first_block = model.blocks[0]
        print(f"First block structure: {type(first_block)}")

        # Check attention structure
        attn = first_block.attn
        print(f"Attention module: {type(attn)}")

        # Print all attention layer names to see what's available for LoRA
        print("\nAttention layer parameters:")
        for name, param in attn.named_parameters():
            print(f"  - {name}: {param.shape}")

        # Check if it's combined qkv or separate projections
        has_qkv = hasattr(attn, 'qkv')
        has_separate = hasattr(attn, 'q_proj') and hasattr(attn, 'v_proj')

        print(f"\nProjection structure:")
        print(f"  - Combined QKV: {'✅' if has_qkv else '❌'}")
        print(f"  - Separate Q,V,K: {'✅' if has_separate else '❌'}")

        # Show all transformer blocks count
        print(f"\nTotal transformer blocks: {len(model.blocks)}")

        return model, has_qkv, has_separate

    except Exception as e:
        print(f"❌ Error loading DINO model: {e}")
        return None, False, False


def test_lora_integration(model, has_qkv, has_separate):
    print_section("3. LORA INTEGRATION TEST")

    if model is None:
        print("❌ Skipping LoRA test - model not loaded")
        return None

    try:
        from peft import LoraConfig, get_peft_model

        # Determine target modules based on model structure
        if has_qkv:
            target_modules = ["qkv"]
            print("Using combined QKV targeting")
        elif has_separate:
            target_modules = ["q_proj", "v_proj"]
            print("Using separate Q,V targeting")
        else:
            # Try to detect automatically
            sample_attn = model.blocks[0].attn
            target_modules = []
            for name, _ in sample_attn.named_parameters():
                if any(x in name.lower() for x in ['qkv', 'q_proj', 'v_proj']):
                    base_name = name.split('.')[0]  # Get the base parameter name
                    if base_name not in target_modules:
                        target_modules.append(base_name)
            print(f"Auto-detected target modules: {target_modules}")

        # Create LoRA config
        lora_config = LoraConfig(
            r=16,  # rank
            lora_alpha=16,  # scaling
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
            task_type="FEATURE_EXTRACTION"
        )

        print(f"LoRA config: rank={lora_config.r}, alpha={lora_config.lora_alpha}")
        print(f"Target modules: {lora_config.target_modules}")

        # Apply LoRA to model
        lora_model = get_peft_model(model, lora_config)

        # Count trainable parameters
        total_params = sum(p.numel() for p in lora_model.parameters())
        trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)

        print(f"✅ LoRA applied successfully!")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")

        # Show some trainable parameter names
        print(f"\nSample trainable parameters:")
        count = 0
        for name, param in lora_model.named_parameters():
            if param.requires_grad and count < 5:
                print(f"  - {name}: {param.shape}")
                count += 1

        return lora_model

    except Exception as e:
        print(f"❌ Error with LoRA integration: {e}")
        return None


def test_data_loading():
    print_section("4. DATA LOADING TEST")

    try:
        import torchvision
        from torchvision import transforms

        # ImageNet-style transforms (DINO's native format)
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),  # DINO's native resolution
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])  # ImageNet normalization
        ])

        print("📥 Downloading/Loading STL10 dataset...")
        print(f"   Dataset will be stored in: {DATASET_DIR}")
        print("   Expected download size: ~2.5GB (first time only)")

        # Download STL10 dataset
        dataset = torchvision.datasets.STL10(
            root=str(DATASET_DIR),
            split='train',  # 5000 images - perfect for Phase 1
            download=True,
            transform=transform
        )

        print(f"✅ STL10 dataset loaded: {len(dataset)} images")
        print(f"📋 Dataset has {len(dataset.classes)} classes: {dataset.classes}")

        # Test data loader
        from torch.utils.data import DataLoader
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

        # Get one batch
        images, labels = next(iter(dataloader))
        print(f"✅ DataLoader working: batch shape {images.shape}")
        print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")

        return True, dataset

    except Exception as e:
        print(f"❌ Error with STL10 data loading: {e}")
        return False, None


def memory_test(device, lora_model=None):
    print_section("5. MEMORY TEST")

    try:
        # Test basic tensor operations
        print(f"Testing memory on device: {device}")

        # Adjust batch size based on device type
        if device.type == 'cuda':
            batch_size = 8  # Larger batch for GPU
            print("🔥 Using GPU-optimized batch size")
        else:
            batch_size = 2  # Conservative for Mac/CPU
            print("💻 Using conservative batch size for Mac/CPU")

        # Create test tensors
        x = torch.randn(batch_size, 3, 224, 224).to(device)
        print(f"✅ Created test tensor: {x.shape}")

        if lora_model is not None:
            lora_model = lora_model.to(device)
            print(f"✅ Moved LoRA model to {device}")

            # Test forward pass
            with torch.no_grad():
                output = lora_model(x)
                print(f"✅ Forward pass successful: {output.shape}")

        # Memory info based on device
        if device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(device) / 1e9
            cached = torch.cuda.memory_reserved(device) / 1e9
            total = torch.cuda.get_device_properties(device).total_memory / 1e9
            print(f"📊 GPU Memory - Allocated: {allocated:.2f}GB, Cached: {cached:.2f}GB, Total: {total:.1f}GB")
        elif device.type == 'mps':
            print("📊 MPS memory info not directly available")
            print("   (Use Activity Monitor to check memory usage)")
        else:
            print("📊 Using CPU - memory usage depends on system RAM")

        return True

    except Exception as e:
        print(f"❌ Memory test failed: {e}")
        return False


def main():
    print("🚀 Phase 1 Pre-Implementation Checks")
    print("Universal script - works on Mac M4 Pro AND RTX4090")

    # Setup organized directory structure
    setup_directories()

    # Run all checks
    device, libraries = check_environment()

    # Only proceed if basic libraries are available
    missing_critical = [lib for lib, status in libraries.items()
                        if status == "NOT INSTALLED" and lib in ['timm', 'peft']]

    if missing_critical:
        print(f"\n❌ Critical libraries missing: {missing_critical}")
        print("Please install with: pip install timm peft transformers torchvision")
        return

    model, has_qkv, has_separate = inspect_dino_model()
    lora_model = test_lora_integration(model, has_qkv, has_separate)
    data_ok, dataset = test_data_loading()
    memory_ok = memory_test(device, lora_model)

    # Summary
    print_section("SUMMARY")

    checks = {
        "Environment": all(status != "NOT INSTALLED" for status in libraries.values()),
        "DINO Model": model is not None,
        "LoRA Integration": lora_model is not None,
        "Data Loading": data_ok,
        "Memory Test": memory_ok
    }

    print("Check Results:")
    for check, passed in checks.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {check}: {status}")

    # File organization info
    print(f"\n📁 File Organization:")
    print(f"  • Data directory: {DATA_DIR.absolute()}")
    print(f"  • Models cached in: {MODEL_CACHE_DIR}")
    print(f"  • Datasets stored in: {DATASET_DIR}")
    print(f"  • Download sizes:")
    print(f"    - DINO model: ~350MB")
    print(f"    - STL10 dataset: ~2.5GB")
    print(f"    - Total: ~2.85GB (first run only)")
    print(f"  • Files can be reused for training phase!")

    if all(checks.values()):
        print(f"\n🎉 ALL CHECKS PASSED!")
        print("✅ Ready to implement Phase 1")
        if device.type == 'cuda':
            print("✅ Running on GPU - ready for training!")
        else:
            print("✅ Checks passed on Mac - ready to move to RTX4090 for training")

        # Dataset optimization tip
        print(f"\n💡 Dataset Optimization Tips:")
        if not (DATASET_DIR / "imagenet").exists():
            print("   • For optimal results, consider setting up ImageNet:")
            print("     1. Download ImageNet from https://image-net.org/")
            print("     2. Extract to: phase1_data/datasets/imagenet/")
            print("     3. Re-run this script to use ImageNet instead of STL10")
        print("   • Current dataset is sufficient for Phase 1 validation")
    else:
        print(f"\n⚠️  Some checks failed - resolve issues before proceeding")


if __name__ == "__main__":
    main()