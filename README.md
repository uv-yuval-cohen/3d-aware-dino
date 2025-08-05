# Self-Supervised 3D-Aware Feature Learning with DINO and Plücker Rays

## Project Overview

This project enhances 3D understanding capabilities of large pre-trained 2D vision models, specifically DINO (Vision Transformer trained via self-supervised learning). We integrate explicit 3D camera ray information using Plücker coordinates and adapt the model efficiently using Parameter-Efficient Fine-Tuning (LoRA).

**Goal**: Create a model capable of learning powerful 3D-aware features in a self-supervised manner for downstream 3D tasks like novel view synthesis and 3D reconstruction.

## Current Status: Phase 1 Completed ✅

**Completed:**
- ✅ Pre-implementation validation script
- ✅ Phase 1 implementation
- ✅ Phase 1 training

**Next Step**: Phase 2

## Project Phases

### Phase 1: LoRA Proficiency (Self-Supervised 2D) 
**Objective**: Validate LoRA's effectiveness for self-supervised learning before introducing 3D complexities.

**Technical Approach:**
- **Model**: DINO ViT-B/16 with LoRA adapters
- **Student-Teacher**: Student has LoRA, teacher gets EMA updates from student's effective weights
- **Self-Supervised**: DINO's original framework (student-teacher, multi-crop, momentum updates)
- **Data**: STL10 dataset (5,000 natural images)
- **Success Criteria**: Stable training, decreasing loss, LoRA parameter updates working

### Phase 2: Self-Supervised 3D-Aware Feature Learning 
**Objective**: Learn robust 3D-aware features using multi-view data and Plücker coordinates.

**Technical Approach:**
- Multi-view (starting with 2) input processing with Plücker ray embeddings
- Cross-view attention mechanism for scene-level features
- Self-supervised training on multi-view consistency

## Technical Decisions Made

### LoRA Configuration
- **Target Layers**: Query (Q) and Value (V) projections in attention layers
- **Rank**: 16, **Alpha**: 16, **Dropout**: 0.1
- **Library**: `peft` for implementation
- **Parameters**: ~1-2M trainable vs 350M frozen

### Student-Teacher Architecture
- **Student**: DINO + LoRA adapters (trainable)
- **Teacher**: DINO base model (frozen)
- **EMA Updates**: Teacher receives momentum updates from student's effective weights (base + LoRA)
- **Reasoning**: Maintains unconstrained teacher guidance while student learns through LoRA

### Data & Training
- **Dataset**: STL10 (5,000 images, 10 classes, ImageNet-like)
- **Resolution**: 224x224 (DINO's native)
- **Training**: 10-20 epochs, AdamW optimizer, cosine scheduling
- **Batch Size**: Adjusted per device (2-8 images)

## Project Structure

```
project/
├── phase1_checks.py          # Pre-implementation validation
├── requirements.txt          # Dependencies
├── README.md                # This file
└── phase1_data/             # Auto-created during checks
    ├── models/              # DINO weights cache (~350MB)
    └── datasets/            # STL10 dataset (~2.5GB)
```

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Pre-Implementation Checks
```bash
python phase1_checks.py
```

**What it does:**
- ✅ Validates environment (PyTorch, timm, peft, etc.)
- ✅ Downloads and inspects DINO ViT-B/16 model structure
- ✅ Tests LoRA integration and parameter counting
- ✅ Downloads STL10 dataset and tests data loading
- ✅ Performs memory/GPU tests
- ✅ Creates organized file structure for training

**Expected Downloads:**
- DINO model: ~350MB (first run only)
- STL10 dataset: ~2.5GB (first run only)
- **Total**: ~2.85GB

### 3. Device Compatibility
- **Mac M4 Pro**: Uses MPS (Metal Performance Shaders)
- **RTX4090**: Uses CUDA with memory monitoring
- **CPU**: Fallback support

## Key Implementation Details

### DINO Model Structure
The validation script inspects the actual DINO model to determine:
- Attention layer parameter names (for LoRA targeting)
- Whether it uses combined `qkv` or separate `q_proj`, `v_proj`
- Total parameter count and architecture details

### LoRA Integration Strategy
```python
# Student gets LoRA adapters
student = get_peft_model(base_dino, lora_config)

# Teacher stays as base model  
teacher = copy.deepcopy(base_dino)

# EMA updates: teacher receives student's effective weights
teacher_weights = momentum * teacher_weights + (1-momentum) * student_effective_weights
```

### Data Pipeline
- **Transforms**: Resize(256) → CenterCrop(224) → Normalize (ImageNet stats)
- **Augmentation**: DINO-style multi-crop (2 global + 6-8 local crops)
- **Loading**: PyTorch DataLoader with appropriate batch sizes

## Next Steps

1. **Implement Phase 1 Training Loop**
   - DINO self-supervised framework
   - Student-teacher training with LoRA
   - Loss monitoring and logging

2. **Validate Training Success**
   - Confirm decreasing self-supervised loss
   - Verify only LoRA parameters update
   - Test training stability

3. **Prepare for Phase 2**
   - Transition to multi-view datasets
   - Implement Plücker coordinate processing
   - Design cross-view attention mechanism

## Development Environment

**Tested Platforms:**
- Mac M4 Pro (development/validation)
- RTX4090 (training - cloud)

**Key Libraries:**
- PyTorch 2.0+ (MPS and CUDA support)
- timm (DINO model loading)
- peft (LoRA implementation)
- torchvision (datasets and transforms)

---

**Status**: Ready to begin Phase 1 implementation 🚀