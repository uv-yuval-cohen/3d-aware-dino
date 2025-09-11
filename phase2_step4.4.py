#!/usr/bin/env python3
"""
Phase 2: 3D-Aware Feature Learning with Multi-View DINO and Plücker Rays
Extends DINO with 3D geometric understanding using camera viewpoint information.

Features:
- Multi-view scene processing with view pairs
- Plücker ray coordinate integration
- 3D-aware feature learning via cross-view attention
- Built on proven Phase 1 LoRA + DINO foundation
- NeRF Synthetic Blender dataset support
- Cross-platform support (MPS/CUDA)
- Quick test mode for development
- Complete multi-view data pipeline with NeRF Synthetic dataset
- Loss plotting and comprehensive monitoring
"""

import argparse
import copy
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms as transforms

import numpy as np
from tqdm import tqdm
import json
from PIL import Image
import random

# Try to import optional dependencies
try:
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use('Agg')  # Use non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available - loss plots will be disabled")

try:
    import timm
    from peft import LoraConfig, get_peft_model, TaskType
except ImportError as e:
    print(f"Error: Required dependency missing: {e}")
    print("Please install: pip install timm peft")
    sys.exit(1)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class DINOAugmentation:
    """DINO-style multi-crop augmentation pipeline with dynamic local crops."""

    def __init__(self, global_crops_scale=(0.4, 1.0), local_crops_scale=(0.05, 0.4),
                 global_crops_number=2, local_crops_number=8, size=224, local_size=96):
        self.global_crops_number = global_crops_number
        self.local_crops_number = local_crops_number

        # Global crops (224x224) - different augmentations for diversity
        self.global_transform1 = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=global_crops_scale,
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.global_transform2 = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=global_crops_scale,
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.1),
            transforms.RandomSolarize(threshold=170, p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Local crops (96x96)
        self.local_transform = transforms.Compose([
            transforms.RandomResizedCrop(local_size, scale=local_crops_scale,
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __call__(self, image):
        crops = []

        # Global crops with different augmentations
        crops.append(self.global_transform1(image))
        crops.append(self.global_transform2(image))

        # Local crops - now respects the local_crops_number parameter
        for _ in range(self.local_crops_number):
            crops.append(self.local_transform(image))

        return crops


class NeRFDataset:
    """NeRF Synthetic Blender dataset for multi-view learning."""

    def __init__(self, dataset_path, scene_name="lego", quick_test_mode=False):
        """
        Initialize NeRF dataset.

        Args:
            dataset_path: Path to the nerf_synthetic directory
            scene_name: Name of the scene to load (e.g., "lego", "chair", "drums")
            quick_test_mode: Whether to use reduced local crops for testing
        """
        self.dataset_path = Path(dataset_path)
        self.scene_name = scene_name
        self.scene_path = self.dataset_path / scene_name
        self.quick_test_mode = quick_test_mode

        # Parse transforms.json to get all views
        self.transforms_path = self.scene_path / "transforms_train.json"
        self.image_data = self._parse_transforms()

        print(f"Loaded NeRF scene '{scene_name}': {len(self.image_data)} views")
        # Create random deterministic permutation for diverse view pairing
        self.view_indices = list(range(len(self.image_data)))
        random.seed(1736)  # Fixed seed for reproducibility
        random.shuffle(self.view_indices)
        print(f"Created random permutation for view pairing")

        # Initialize DINO augmentation with dynamic local crops
        local_crops_count = 4 if quick_test_mode else 8
        self.dino_augmentation = DINOAugmentation(
            global_crops_number=2,
            local_crops_number=local_crops_count
        )
        print(f"Using {local_crops_count} local crops ({'quick test' if quick_test_mode else 'full'} mode)")

    def _parse_transforms(self):
        """Parse transforms.json file to extract image paths and camera poses."""
        if not self.transforms_path.exists():
            raise FileNotFoundError(f"transforms.json not found at {self.transforms_path}")

        with open(self.transforms_path, 'r') as f:
            transforms_data = json.load(f)

        image_data = []
        for frame in transforms_data["frames"]:
            # Extract image filename and full path
            image_filename = frame["file_path"] + ".png"  # NeRF format doesn't include .png
            image_path = self.scene_path / image_filename

            if not image_path.exists():
                print(f"Warning: Image not found: {image_path}")
                continue

            # Extract 4x4 camera-to-world transformation matrix
            camera_pose = np.array(frame["transform_matrix"], dtype=np.float32)

            # Store image path and pose
            image_data.append({
                'image_path': image_path,
                'camera_pose': camera_pose
            })

        return image_data

    def __len__(self):
        """Return number of views in the dataset."""
        return len(self.image_data)

    def __getitem__(self, idx):
        """
        Get a pair of different views from the same scene.
        Step 2.4: Load view pairs using random deterministic permutation.
        """
        # Get indices for view pair using random permutation
        view1_idx = self.view_indices[idx]
        view2_idx = self.view_indices[(idx + 1) % len(self.view_indices)]

        # Helper function to load a single view
        def load_view(view_idx):
            item = self.image_data[view_idx]

            try:
                # Load image
                image = Image.open(item['image_path']).convert('RGB')

                # Apply DINO augmentation to generate multi-crop list
                image_crops = self.dino_augmentation(image)  # Returns list of tensors

                # Compute Plücker rays from camera pose
                plucker_rays = compute_plucker_ray(item['camera_pose'])

            except Exception as e:
                raise RuntimeError(f"Failed to process view {view_idx}: {e}")

            return {
                'image_crops': image_crops,  # List of [3, 224, 224] tensors (global + local crops)
                'camera_pose': torch.tensor(item['camera_pose'], dtype=torch.float32),  # Shape: [4, 4]
                'plucker_rays': torch.tensor(plucker_rays, dtype=torch.float32),  # Shape: [6]
                'image_path': str(item['image_path']),  # For debugging
                'view_idx': view_idx  # Original dataset index
            }

        # Load both views
        view1_data = load_view(view1_idx)
        view2_data = load_view(view2_idx)

        return {
            'view1': view1_data,
            'view2': view2_data
        }


def compute_plucker_ray(camera_pose, image_height=224, image_width=224):
    """
    Compute 6D Plücker ray coordinates for the center of the camera's view.

    Args:
        camera_pose: 4x4 camera-to-world transformation matrix (numpy array)
        image_height: Height of the image (default 224)
        image_width: Width of the image (default 224)

    Returns:
        plucker_coords: 6D Plücker coordinates as numpy array [moment, direction]
                       where moment = direction × origin
    """
    # Extract camera center (ray origin) from pose matrix
    # Camera pose is 4x4 matrix: [[R, t], [0, 1]] where t is the camera center
    ray_origin = camera_pose[:3, 3]  # Translation part (camera center in world coords)

    # Extract rotation matrix
    rotation_matrix = camera_pose[:3, :3]

    # In NeRF camera coordinate system:
    # - X points right, Y points up, Z points toward viewer (out of camera)
    # - To look INTO the scene (through image center), direction is [0, 0, -1] in camera coords
    camera_forward = np.array([0.0, 0.0, -1.0])

    # Transform camera forward direction to world coordinates
    ray_direction = rotation_matrix @ camera_forward

    # Normalize direction vector
    ray_direction = ray_direction / np.linalg.norm(ray_direction)

    # Compute Plücker coordinates: [moment, direction]
    # Moment = direction × origin (cross product)
    moment = np.cross(ray_direction, ray_origin)

    # Concatenate to form 6D Plücker coordinates
    plucker_coords = np.concatenate([moment, ray_direction])

    return plucker_coords.astype(np.float32)


class RayEmbeddingMLP(nn.Module):
    """
    3-layer MLP to embed 6D Plücker ray coordinates into ViT feature space.
    Maps from 6D ray coordinates to 768D feature vectors for integration with DINO ViT.
    """

    def __init__(self, input_dim=6, output_dim=768, hidden_dim=256):
        """
        Initialize RayEmbeddingMLP.

        Args:
            input_dim: Input dimension (6 for Plücker rays)
            output_dim: Output dimension (768 for ViT-B/16)
            hidden_dim: Hidden layer dimension
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        # 3-layer MLP as specified
        self.mlp = nn.Sequential(
            # Layer 1: 6D -> hidden_dim
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),

            # Layer 2: hidden_dim -> hidden_dim
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),

            # Layer 3: hidden_dim -> 768D
            nn.Linear(hidden_dim, output_dim)
        )

        # Initialize weights properly
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, plucker_rays):
        """
        Forward pass through MLP.

        Args:
            plucker_rays: Tensor of shape [batch_size, 6] containing Plücker ray coordinates

        Returns:
            ray_embeddings: Tensor of shape [batch_size, 768] containing embedded ray features
        """
        # Ensure input is the right shape
        assert plucker_rays.shape[-1] == self.input_dim, \
            f"Expected input dim {self.input_dim}, got {plucker_rays.shape[-1]}"

        # Forward through MLP
        ray_embeddings = self.mlp(plucker_rays)

        return ray_embeddings


class MultiViewAggregation(nn.Module):
    """
    Multi-view feature aggregation using transformer attention mechanism.

    Combines features from two views using a learnable [AGG] token and positional encodings
    to create a unified scene representation that captures cross-view relationships.

    This addresses the findings from our control experiment: simple additive fusion was
    insufficient for integrating 3D information. The attention mechanism provides the
    sophisticated tool needed to learn when and how much to weigh 3D geometric data.
    """

    def __init__(self, feature_dim=768, num_heads=12, dropout=0.1):
        """
        Initialize MultiViewAggregation module.

        Args:
            feature_dim: Dimension of input features (768 for ViT-B/16)
            num_heads: Number of attention heads for transformer (12 to match ViT-B)
            dropout: Dropout rate for transformer layer
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.num_heads = num_heads

        # Learnable [AGG] token embedding - this will learn to aggregate cross-view information
        self.agg_token = nn.Parameter(torch.randn(1, 1, feature_dim))

        # Positional encodings to distinguish sequence positions
        # Position 0: [AGG] token, Position 1: view1_features, Position 2: view2_features
        self.positional_encoding = nn.Parameter(torch.randn(1, 3, feature_dim))

        # Transformer encoder layer for cross-view attention
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,  # Standard 4x expansion ratio
            dropout=dropout,
            activation='gelu',
            batch_first=True,  # Input shape: [batch_size, seq_len, feature_dim]
            norm_first=True  # Pre-norm architecture for better training stability
        )

        # Output layer normalization
        self.output_norm = nn.LayerNorm(feature_dim)

        # Initialize parameters properly
        self._init_weights()

    def _init_weights(self):
        """Initialize parameters with appropriate scaling for transformer."""
        # Initialize AGG token with small random values
        nn.init.normal_(self.agg_token, std=0.02)

        # Initialize positional encodings with small random values
        nn.init.normal_(self.positional_encoding, std=0.02)

    def forward(self, view1_features, view2_features):
        """
        Aggregate features from two views using attention mechanism.

        The [AGG] token learns to attend to relevant information from both views,
        creating a unified scene representation that captures 3D relationships.

        Args:
            view1_features: Tensor of shape [batch_size, feature_dim]
            view2_features: Tensor of shape [batch_size, feature_dim]

        Returns:
            aggregated_features: Tensor of shape [batch_size, feature_dim]
            attention_weights: Optional tensor for interpretability (future use)
        """
        # input validation with assertions
        assert view1_features.dim() == 2, f"view1_features must be 2D, got {view1_features.dim()}D"
        assert view2_features.dim() == 2, f"view2_features must be 2D, got {view2_features.dim()}D"
        assert view1_features.shape[0] == view2_features.shape[0], \
            f"Batch sizes must match: view1={view1_features.shape[0]}, view2={view2_features.shape[0]}"
        assert view1_features.shape[1] == self.feature_dim, \
            f"view1_features dim must be {self.feature_dim}, got {view1_features.shape[1]}"
        assert view2_features.shape[1] == self.feature_dim, \
            f"view2_features dim must be {self.feature_dim}, got {view2_features.shape[1]}"

        batch_size = view1_features.shape[0]

        # Expand AGG token for entire batch
        agg_tokens = self.agg_token.expand(batch_size, -1, -1)  # [batch_size, 1, feature_dim]

        # Reshape view features to sequence format
        view1_seq = view1_features.unsqueeze(1)  # [batch_size, 1, feature_dim]
        view2_seq = view2_features.unsqueeze(1)  # [batch_size, 1, feature_dim]

        # Create input sequence: [AGG_token, view1_features, view2_features]
        input_sequence = torch.cat([agg_tokens, view1_seq, view2_seq], dim=1)  # [batch_size, 3, feature_dim]

        # Add positional encodings to distinguish positions
        input_sequence = input_sequence + self.positional_encoding

        # Apply transformer layer for cross-view attention
        output_sequence = self.transformer_layer(input_sequence)  # [batch_size, 3, feature_dim]

        # Extract aggregated representation from [AGG] token (position 0)
        aggregated_features = output_sequence[:, 0, :]  # [batch_size, feature_dim]

        # Apply final normalization
        aggregated_features = self.output_norm(aggregated_features)

        # Ensure output shape is correct
        assert aggregated_features.shape == (batch_size, self.feature_dim), \
            f"Aggregated features shape mismatch: expected ({batch_size}, {self.feature_dim}), got {aggregated_features.shape}"

        return aggregated_features

class DINO3DAware(nn.Module):
    """
    3D-Aware DINO wrapper that combines LoRA-adapted DINO ViT with ray embeddings.

    This wrapper integrates:
    - LoRA-adapted DINO ViT backbone (from Phase 1)
    - RayEmbeddingMLP for 6D Plücker ray processing
    - Infrastructure for multi-view 3D understanding
    """

    def __init__(self, base_model, lora_config, output_dim=768):
        """
        Initialize DINO3DAware wrapper.

        Args:
            base_model: Base DINO ViT model (before LoRA adaptation)
            lora_config: LoRA configuration for adaptation
            output_dim: Output dimension (768 for ViT-B/16)
        """
        super().__init__()

        self.output_dim = output_dim

        # Create LoRA-adapted DINO backbone
        self.dino_backbone = get_peft_model(base_model, lora_config)

        # Create ray embedding MLP
        self.ray_embedding_mlp = RayEmbeddingMLP(
            input_dim=6,
            output_dim=output_dim,
            hidden_dim=256
        )

        # Create multi-view aggregation module
        self.multi_view_aggregation = MultiViewAggregation(
            feature_dim=output_dim,
            num_heads=12,  # Match ViT-B/16 architecture
            dropout=0.1
        )

        print(f"DINO3DAware initialized: LoRA-DINO + RayMLP + MultiViewAggregation -> {output_dim}D features")

    def parameters(self):
        """Return all trainable parameters for optimizer."""
        # Combine parameters from all components
        for param in self.dino_backbone.parameters():
            yield param
        for param in self.ray_embedding_mlp.parameters():
            yield param
        for param in self.multi_view_aggregation.parameters():
            yield param

    def named_parameters(self, prefix='', recurse=True):
        """Return named parameters for state dict operations."""
        for name, param in self.dino_backbone.named_parameters(prefix=f'{prefix}dino_backbone.', recurse=recurse):
            yield name, param
        for name, param in self.ray_embedding_mlp.named_parameters(prefix=f'{prefix}ray_embedding_mlp.',
                                                                   recurse=recurse):
            yield name, param
        for name, param in self.multi_view_aggregation.named_parameters(prefix=f'{prefix}multi_view_aggregation.',
                                                                        recurse=recurse):
            yield name, param

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        """Return state dict for checkpointing."""
        if destination is None:
            destination = {}

        # Get state dicts from all components
        dino_state = self.dino_backbone.state_dict(prefix=f'{prefix}dino_backbone.', keep_vars=keep_vars)
        ray_state = self.ray_embedding_mlp.state_dict(prefix=f'{prefix}ray_embedding_mlp.', keep_vars=keep_vars)
        agg_state = self.multi_view_aggregation.state_dict(prefix=f'{prefix}multi_view_aggregation.', keep_vars=keep_vars)

        destination.update(dino_state)
        destination.update(ray_state)
        destination.update(agg_state)
        return destination

    def save_pretrained(self, save_directory):
        """Save LoRA adapters (compatibility with PEFT)."""
        return self.dino_backbone.save_pretrained(save_directory)

    @property
    def base_model(self):
        """Provide access to base DINO model for compatibility with existing training code."""
        return self.dino_backbone.base_model

    def forward(self, image_crops, plucker_rays):
        """
        Forward pass for single view processing with EARLY FUSION.

        Args:
            image_crops: List of tensors, each of shape [batch_size, 3, 224, 224]
            plucker_rays: Tensor of shape [batch_size, 6] containing Plücker ray coordinates

        Returns:
            per_view_features: Tensor of shape [batch_size, output_dim] containing 3D-aware features
        """
        # Step 1: Embed the 6D Plücker rays into feature space
        ray_embeddings = self.ray_embedding_mlp(plucker_rays)  # [batch_size, 768]

        # Step 2: Process each image crop with EARLY FUSION
        crop_features = []

        for crop in image_crops:
            # Get patch embeddings (before transformer blocks)
            # Access the patch embedding layer directly
            patch_tokens = self.dino_backbone.base_model.patch_embed(crop)  # [batch_size, num_patches, 768]

            # Add CLS token
            cls_token = self.dino_backbone.base_model.cls_token.expand(patch_tokens.shape[0], -1, -1)
            patch_tokens = torch.cat((cls_token, patch_tokens), dim=1)  # [batch_size, num_patches+1, 768]

            # Add positional embeddings
            patch_tokens = patch_tokens + self.dino_backbone.base_model.pos_embed

            # EARLY FUSION: Add ray embeddings only to PATCH tokens, not CLS
            # Keep CLS token clean, enhance only patch tokens
            enhanced_tokens = patch_tokens.clone()
            enhanced_tokens[:, 1:] = enhanced_tokens[:, 1:] + ray_embeddings.unsqueeze(
                1)  # Add rays only to patch tokens

            # Apply dropout
            enhanced_tokens = self.dino_backbone.base_model.pos_drop(enhanced_tokens)

            # Pass enhanced tokens through transformer blocks (with LoRA)
            for block in self.dino_backbone.base_model.blocks:
                enhanced_tokens = block(enhanced_tokens)

            # Apply final norm
            enhanced_tokens = self.dino_backbone.base_model.norm(enhanced_tokens)

            # Extract global representation (CLS token)
            visual_features = enhanced_tokens[:, 0]  # [batch_size, 768] - CLS token

            crop_features.append(visual_features)

        # Step 3: Aggregate features across all crops for this view
        if len(crop_features) > 1:
            # Stack and average across crops: [num_crops, batch_size, 768] -> [batch_size, 768]
            stacked_features = torch.stack(crop_features, dim=0)
            per_view_features = stacked_features.mean(dim=0)
        else:
            per_view_features = crop_features[0]

        return per_view_features

    def forward_batch(self, batch_data):
        """
        Forward pass for full DataLoader batch with view1 + view2 structure and aggregation.

        STEP 4.3 IMPLEMENTATION: This method now includes the complete aggregation pipeline:
        1. Processes both views independently to extract per-view features
        2. Applies multi-view aggregation to create unified scene representation
        3. Returns both per-view features (for DINO loss) and aggregated features

        Args:
            batch_data: Dictionary with structure:
                {
                    'view1': {
                        'image_crops': List of [batch_size, 3, 224, 224] tensors,
                        'plucker_rays': [batch_size, 6] tensor
                    },
                    'view2': { ... same structure ... }
                }

        Returns:
            Dictionary with:
                {
                    'view1_features': [batch_size, output_dim] tensor,
                    'view2_features': [batch_size, output_dim] tensor,
                    'aggregated_features': [batch_size, output_dim] tensor (unified scene representation)
                }
        """
        # Extract view1 data
        view1_crops = batch_data['view1']['image_crops']
        view1_rays = batch_data['view1']['plucker_rays']

        # Extract view2 data
        view2_crops = batch_data['view2']['image_crops']
        view2_rays = batch_data['view2']['plucker_rays']

        # Process both views in parallel using existing single-view forward method
        view1_features = self.forward(view1_crops, view1_rays)  # [batch_size, output_dim]
        view2_features = self.forward(view2_crops, view2_rays)  # [batch_size, output_dim]

        # Apply multi-view aggregation
        aggregated_features = self.multi_view_aggregation(view1_features, view2_features)

        return {
            'view1_features': view1_features,
            'view2_features': view2_features,
            'aggregated_features': aggregated_features
        }

    def forward_crops_separately(self, batch_data):
        """
        Forward pass that processes each crop separately to match DINO loss expectations.

        Args:
            batch_data: Dictionary with view1 and view2 data

        Returns:
            List of feature tensors, one per crop, for proper DINO loss computation
        """
        crop_features = []

        # Process view1 crops individually
        view1_rays = batch_data['view1']['plucker_rays']
        for crop in batch_data['view1']['image_crops']:
            crop_feature = self.forward([crop], view1_rays)  # Process single crop
            crop_features.append(crop_feature)

        # Process view2 crops individually
        view2_rays = batch_data['view2']['plucker_rays']
        for crop in batch_data['view2']['image_crops']:
            crop_feature = self.forward([crop], view2_rays)  # Process single crop
            crop_features.append(crop_feature)

        return crop_features



class DINOLoss(nn.Module):
    """DINO loss function with temperature scaling and centering."""

    def __init__(self, out_dim, ncrops, warmup_teacher_temp, teacher_temp,
                 warmup_teacher_temp_epochs, nepochs, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))

        # Temperature schedule for teacher
        if warmup_teacher_temp_epochs > 0:
            self.teacher_temp_schedule = np.concatenate((
                np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
                np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
            ))
        else:
            self.teacher_temp_schedule = np.ones(nepochs) * teacher_temp

    def forward(self, student_output, teacher_output, epoch):
        """Cross-entropy between softmax outputs of student and teacher networks."""
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        # Teacher centering and sharpening
        temp = self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(4)  # 4 global crops total

        total_loss = 0
        n_loss_terms = 0

        # Compare each student crop against each teacher crop
        # Skip only when they're from the same view and same crop type
        for iq, q in enumerate(teacher_out):
            for iv, v in enumerate(student_out):
                # Define matching logic based on view and crop position
                teacher_view = iq // 2  # 0 or 1 (view1 or view2)
                student_view = iv // (self.ncrops // 2)  # 0 or 1 (view1 or view2)
                student_crop_type = iv % (self.ncrops // 2)  # crop within view

                # Skip if same view and student crop is global (0 or 1)
                if teacher_view == student_view and student_crop_type < 2:
                    if (iq % 2) == student_crop_type:  # Same global crop
                        continue

                loss = torch.sum(-q * F.log_softmax(v, dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1

        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """Update center used for teacher output."""
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / len(teacher_output)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


def custom_collate_fn(batch):
    """
    Custom collate function for NeRF dataset batches.
    Handles nested dictionaries with lists of tensors (image_crops).
    """
    batch_size = len(batch)

    def collate_view_data(view_key):
        """Helper to collate data for one view (view1 or view2)."""
        view_batch = [item[view_key] for item in batch]

        # Collate image_crops: List of lists of tensors -> List of stacked tensors
        crops_batch = [view['image_crops'] for view in view_batch]
        num_crops = len(crops_batch[0])  # Should be 6 or 10 depending on mode

        # Stack each crop type across the batch
        collated_crops = []
        for crop_idx in range(num_crops):
            crop_tensors = [crops_batch[batch_idx][crop_idx] for batch_idx in range(batch_size)]
            stacked_crop = torch.stack(crop_tensors, dim=0)  # [batch_size, 3, 224, 224]
            collated_crops.append(stacked_crop)

        # Collate other tensors normally
        camera_poses = torch.stack([view['camera_pose'] for view in view_batch], dim=0)
        plucker_rays = torch.stack([view['plucker_rays'] for view in view_batch], dim=0)

        # Keep lists for strings and indices
        image_paths = [view['image_path'] for view in view_batch]
        view_indices = [view['view_idx'] for view in view_batch]

        return {
            'image_crops': collated_crops,  # List of [batch_size, 3, 224, 224] tensors
            'camera_pose': camera_poses,  # [batch_size, 4, 4]
            'plucker_rays': plucker_rays,  # [batch_size, 6]
            'image_path': image_paths,  # List of strings
            'view_idx': view_indices  # List of ints
        }

    # Collate both views
    collated_batch = {
        'view1': collate_view_data('view1'),
        'view2': collate_view_data('view2')
    }

    return collated_batch


def run_validation_tests(student_model, dataset, device, quick_test=True):
    """
    Run comprehensive validation tests.

    Args:
        student_model: DINO3DAware model to test
        dataset: NeRFDataset instance
        device: Device to run tests on
        quick_test: Whether to run in quick test mode

    Returns:
        bool: True if all tests pass
    """
    print("Running validation tests...")

    # Test 1: Ray MLP
    print("Testing RayEmbeddingMLP...")
    try:
        dummy_rays = torch.randn(4, 6, device=device)
        ray_embeddings = student_model.ray_embedding_mlp(dummy_rays)
        assert ray_embeddings.shape == (4, 768), f"Expected (4, 768), got {ray_embeddings.shape}"
        print("RayEmbeddingMLP test passed")
    except Exception as e:
        print(f"RayEmbeddingMLP test failed: {e}")
        return False

    # Test 2: Dataset access
    if dataset is not None:
        print("Testing dataset access...")
        try:
            sample = dataset[0]
            assert 'view1' in sample and 'view2' in sample
            assert len(sample['view1']['image_crops']) > 0
            # Verify crop count matches mode
            expected_crops = 6 if quick_test else 10  # 2 global + (4 or 8) local
            actual_crops = len(sample['view1']['image_crops'])
            assert actual_crops == expected_crops, f"Expected {expected_crops} crops, got {actual_crops}"
            print(f"Dataset access test passed ({actual_crops} crops per view)")
        except Exception as e:
            print(f"Dataset access test failed: {e}")
            return False
    else:
        print("Dataset not available - skipping dataset tests")

    # Test 3: Model forward pass
    print("Testing model forward pass...")
    try:
        crop_count = 6 if quick_test else 10
        dummy_crops = [torch.randn(2, 3, 224, 224, device=device) for _ in range(crop_count)]
        dummy_rays = torch.randn(2, 6, device=device)
        output = student_model.forward(dummy_crops, dummy_rays)
        assert output.shape == (2, 768), f"Expected (2, 768), got {output.shape}"
        print(f"Model forward pass test passed ({crop_count} crops)")
    except Exception as e:
        print(f"Model forward pass test failed: {e}")
        return False

    # Test 3.5: MultiViewAggregation module - Enhanced
    print("Testing MultiViewAggregation module (enhanced)...")
    try:
        # Test basic functionality
        dummy_view1 = torch.randn(2, 768, device=device)
        dummy_view2 = torch.randn(2, 768, device=device)
        aggregated = student_model.multi_view_aggregation(dummy_view1, dummy_view2)
        assert aggregated.shape == (2, 768), f"Expected (2, 768), got {aggregated.shape}"

        # Test that aggregation produces different output than inputs
        assert not torch.allclose(aggregated, dummy_view1, atol=1e-6), "Aggregated features too similar to view1"
        assert not torch.allclose(aggregated, dummy_view2, atol=1e-6), "Aggregated features too similar to view2"

        # Test single batch
        single_view1 = torch.randn(1, 768, device=device)
        single_view2 = torch.randn(1, 768, device=device)
        single_aggregated = student_model.multi_view_aggregation(single_view1, single_view2)
        assert single_aggregated.shape == (1, 768), f"Single batch test failed: {single_aggregated.shape}"

        print("MultiViewAggregation enhanced test passed")
    except Exception as e:
        print(f"MultiViewAggregation enhanced test failed: {e}")
        return False

    # Test 4: Batch processing if dataset available
    if dataset is not None:
        print("Testing batch processing...")
        try:
            from torch.utils.data import DataLoader
            test_loader = DataLoader(dataset, batch_size=2, collate_fn=custom_collate_fn)
            batch = next(iter(test_loader))

            # Move to device
            for view_key in ['view1', 'view2']:
                batch[view_key]['plucker_rays'] = batch[view_key]['plucker_rays'].to(device)
                batch[view_key]['image_crops'] = [crop.to(device) for crop in batch[view_key]['image_crops']]

            output = student_model.forward_batch(batch)
            assert 'view1_features' in output and 'view2_features' in output
            print("Batch processing test passed")
        except Exception as e:
            print(f"Batch processing test failed: {e}")
            return False

    # Test 5: Full aggregation pipeline with real data
    if dataset is not None:
        print("Testing full aggregation pipeline...")
        try:
            from torch.utils.data import DataLoader
            test_loader = DataLoader(dataset, batch_size=2, collate_fn=custom_collate_fn)
            batch = next(iter(test_loader))

            # Move to device
            for view_key in ['view1', 'view2']:
                batch[view_key]['plucker_rays'] = batch[view_key]['plucker_rays'].to(device)
                batch[view_key]['image_crops'] = [crop.to(device) for crop in batch[view_key]['image_crops']]

            # Test full aggregation pipeline using updated forward_batch
            aggregation_output = student_model.forward_batch(batch)

            # Validate output structure
            assert 'view1_features' in aggregation_output, "Missing view1_features in aggregation output"
            assert 'view2_features' in aggregation_output, "Missing view2_features in aggregation output"
            assert 'aggregated_features' in aggregation_output, "Missing aggregated_features in aggregation output"

            # Validate shapes
            expected_shape = (2, 768)  # batch_size=2, feature_dim=768
            assert aggregation_output['view1_features'].shape == expected_shape, \
                f"view1_features shape mismatch: {aggregation_output['view1_features'].shape}"
            assert aggregation_output['view2_features'].shape == expected_shape, \
                f"view2_features shape mismatch: {aggregation_output['view2_features'].shape}"
            assert aggregation_output['aggregated_features'].shape == expected_shape, \
                f"aggregated_features shape mismatch: {aggregation_output['aggregated_features'].shape}"

            # Test that aggregated features are different from individual views
            assert not torch.allclose(aggregation_output['aggregated_features'],
                                    aggregation_output['view1_features'], atol=1e-6), \
                "Aggregated features too similar to view1_features"
            assert not torch.allclose(aggregation_output['aggregated_features'],
                                    aggregation_output['view2_features'], atol=1e-6), \
                "Aggregated features too similar to view2_features"

            print("Full aggregation pipeline test passed")
        except Exception as e:
            print(f"Full aggregation pipeline test failed: {e}")
            return False

    # STEP 4.4: Test dual forward pass and loss computation
    if dataset is not None:
        print("Testing dual forward pass and auxiliary loss...")
        try:
            from torch.utils.data import DataLoader
            test_loader = DataLoader(dataset, batch_size=2, collate_fn=custom_collate_fn)
            batch = next(iter(test_loader))

            # Move to device
            for view_key in ['view1', 'view2']:
                batch[view_key]['plucker_rays'] = batch[view_key]['plucker_rays'].to(device)
                batch[view_key]['image_crops'] = [crop.to(device) for crop in batch[view_key]['image_crops']]

            # Test both forward passes
            crop_features = student_model.forward_crops_separately(batch)
            aggregation_output = student_model.forward_batch(batch)

            # Verify shapes and relationships
            assert len(crop_features) == (6 if quick_test else 10) * 2, "Incorrect number of crop features"
            assert 'aggregated_features' in aggregation_output, "Missing aggregated features"
            assert aggregation_output['aggregated_features'].shape == (2, 768), "Incorrect aggregated features shape"

            print("Dual forward pass test passed")
        except Exception as e:
            print(f"Dual forward pass test failed: {e}")
            return False

    print("All validation tests passed!")
    return True


class DINOTrainer:
    """Main trainer class for DINO with LoRA."""

    def __init__(self, args):
        self.args = args
        self.setup_logging()
        self.setup_device()
        self.setup_data()
        self.setup_models()
        self.setup_training()
        self.setup_momentum_schedule()
        self.setup_plotting()

    def setup_logging(self):
        """Configure comprehensive logging."""
        log_dir = Path("phase2_logs")
        log_dir.mkdir(exist_ok=True)

        log_filename = f"phase2_{'quick_test' if self.args.quick_test else 'full_training'}_{int(time.time())}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / log_filename),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Starting Phase 2 - {'Quick Test' if self.args.quick_test else 'Full Training'} Mode")
        self.logger.info(f"Arguments: {vars(self.args)}")

    def setup_device(self):
        """Setup device and optimize memory configuration."""
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            gpu_name = torch.cuda.get_device_name()
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.logger.info(f"Using CUDA: {gpu_name} ({gpu_memory:.1f}GB)")
        elif torch.backends.mps.is_available():
            self.device = torch.device('mps')
            self.logger.info("Using MPS (Mac GPU)")
        else:
            self.device = torch.device('cpu')
            self.logger.info("Using CPU")

        # Smart batch size optimization
        if self.args.quick_test:
            # Conservative for quick testing
            if self.device.type == 'cuda':
                self.batch_size = 4
            elif self.device.type == 'mps':
                self.batch_size = 2
            else:
                self.batch_size = 1
        else:
            # Optimized for full training
            if self.device.type == 'cuda':
                self.batch_size = 16  # Aggressive for RTX4090
            elif self.device.type == 'mps':
                self.batch_size = 8  # Good for Mac M4 Pro
            else:
                self.batch_size = 4  # Conservative for CPU

        self.logger.info(f"Batch size: {self.batch_size}")

    def setup_data(self):
        """Setup NeRF dataset with improved error handling."""
        # Create data directory structure
        data_dir = Path("phase2_data/datasets")
        data_dir.mkdir(parents=True, exist_ok=True)

        # For Step 2.1: Create dataset instance for testing
        nerf_data_path = data_dir / "nerf_synthetic"

        if not nerf_data_path.exists():
            self.logger.error(f"NeRF dataset not found at {nerf_data_path}")
            self.logger.info("Please download NeRF Synthetic Blender dataset to phase2_data/datasets/nerf_synthetic/")
            self.logger.info("Expected structure: phase2_data/datasets/nerf_synthetic/lego/transforms_train.json")
            self.dataloader = None
            self.dataset = None
            return

        try:
            # Test dataset creation with dynamic crops based on mode
            self.dataset = NeRFDataset(
                dataset_path=nerf_data_path,
                scene_name="lego",  # Start with lego scene
                quick_test_mode=self.args.quick_test
            )

            self.logger.info(f"Dataset created successfully: {len(self.dataset)} views")

            # Quick validation
            if len(self.dataset) > 0:
                sample = self.dataset[0]
                crops_per_view = len(sample['view1']['image_crops'])
                self.logger.info(f"Crops per view: {crops_per_view}")

            # Create DataLoader with error handling
            num_workers = 0 if self.args.quick_test else min(4, os.cpu_count())

            self.dataloader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True if self.device.type == 'cuda' else False,
                drop_last=True,
                persistent_workers=num_workers > 0,
                collate_fn=custom_collate_fn
            )

            self.logger.info(f"DataLoader created: {len(self.dataloader)} batches, {num_workers} workers")

        except Exception as e:
            self.logger.error(f"Failed to create NeRF dataset: {e}")
            self.dataloader = None
            self.dataset = None

    def setup_models(self):
        """Setup student and teacher models with LoRA."""
        model_dir = Path("phase2_data/models")
        model_dir.mkdir(parents=True, exist_ok=True)

        # Load base DINO model
        self.logger.info("Loading DINO ViT-B/16 model...")
        base_model = timm.create_model(
            'vit_base_patch16_224.dino',
            pretrained=True,
            num_classes=0  # Remove classification head
        )

        # LoRA configuration - optimized for DINO
        lora_config = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["qkv"],  # Confirmed: DINO uses combined QKV
            lora_dropout=0.1,
            bias="none",
        )

        # Create 3D-aware student model with LoRA + Ray embedding
        self.student = DINO3DAware(base_model, lora_config, output_dim=768)
        self.student.to(self.device)

        # Create teacher model (frozen copy of base model)
        self.teacher = copy.deepcopy(base_model)
        self.teacher.to(self.device)
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Log model parameters with detailed breakdown
        total_params = sum(p.numel() for p in self.student.parameters())
        trainable_params = sum(p.numel() for p in self.student.parameters() if p.requires_grad)

        # Count parameters by component
        ray_mlp_params = sum(p.numel() for p in self.student.ray_embedding_mlp.parameters())
        agg_params = sum(p.numel() for p in self.student.multi_view_aggregation.parameters())

        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"  - RayEmbeddingMLP: {ray_mlp_params:,}")
        self.logger.info(f"  - MultiViewAggregation: {agg_params:,}")
        self.logger.info(
            f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

        # Robust output dimension detection
        self.out_dim = self.detect_output_dimension()
        self.logger.info(f"Model output dimension: {self.out_dim}")

        # Run validation tests
        if self.args.run_tests:
            test_success = run_validation_tests(self.student, self.dataset, self.device, self.args.quick_test)
            if not test_success:
                raise RuntimeError("Validation tests failed")

    def setup_plotting(self):
        """Setup plotting configuration."""
        self.plot_dir = Path("phase2_plots")
        self.plot_dir.mkdir(exist_ok=True)
        self.training_losses = []
        self.learning_rates = []

        if not HAS_MATPLOTLIB:
            self.logger.warning("Matplotlib not available - loss plots will be disabled")

    def plot_training_progress(self, epoch):
        """Generate and save training progress plots with loss component breakdown."""
        if not HAS_MATPLOTLIB or len(self.training_losses) < 2:
            return

        try:
            # Determine number of subplots based on available data
            has_loss_components = (hasattr(self, 'dino_losses') and len(self.dino_losses) > 0 and
                                   hasattr(self, 'cosine_losses') and len(self.cosine_losses) > 0)

            if has_loss_components:
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
            else:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

            epochs = range(1, len(self.training_losses) + 1)

            # Plot 1: Total Training Loss
            ax1.plot(epochs, self.training_losses, 'b-', linewidth=2, label='Total Training Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Total Training Loss Over Time')
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            # Add trend line if enough data
            if len(self.training_losses) >= 5:
                z = np.polyfit(epochs, self.training_losses, 1)
                p = np.poly1d(z)
                ax1.plot(epochs, p(epochs), 'r--', alpha=0.7, label=f'Trend (slope: {z[0]:.4f})')
                ax1.legend()

            # Plot 2: Learning Rate Schedule
            if len(self.learning_rates) > 0:
                ax2.plot(epochs, self.learning_rates, 'g-', linewidth=2, label='Learning Rate')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Learning Rate')
                ax2.set_title('Learning Rate Schedule')
                ax2.grid(True, alpha=0.3)
                ax2.legend()
                ax2.set_yscale('log')
            else:
                ax2.text(0.5, 0.5, 'Learning Rate Data\nNot Available',
                         horizontalalignment='center', verticalalignment='center',
                         transform=ax2.transAxes, fontsize=14)
                ax2.set_title('Learning Rate Schedule')

            # Plot 3: Loss Component Breakdown (STEP 4.4 enhancement)
            if has_loss_components:
                # Ensure we have matching lengths for plotting
                component_epochs = range(1, min(len(self.dino_losses), len(self.cosine_losses)) + 1)
                # Fix MPS tensor issue by ensuring data is on CPU
                dino_data = [x.cpu().item() if torch.is_tensor(x) else x for x in
                             self.dino_losses[:len(component_epochs)]]
                cosine_data = [x.cpu().item() if torch.is_tensor(x) else x for x in
                               self.cosine_losses[:len(component_epochs)]]

                ax3.plot(component_epochs, dino_data, 'b-', linewidth=2, label='DINO Loss', alpha=0.8)
                ax3.plot(component_epochs, cosine_data, 'r-', linewidth=2, label='Cosine Loss', alpha=0.8)

                # Add scaled cosine loss for better visualization
                if len(cosine_data) > 0:
                    scaled_cosine = [x * 20 for x in cosine_data]  # Scale by 20 (inverse of 0.05 weight)
                    ax3.plot(component_epochs, scaled_cosine, 'orange', linewidth=1.5,
                             linestyle='--', label='Cosine Loss × 20', alpha=0.6)

                ax3.set_xlabel('Epoch')
                ax3.set_ylabel('Loss Value')
                ax3.set_title('Loss Component Breakdown')
                ax3.grid(True, alpha=0.3)
                ax3.legend()

                # Add text box with current loss ratio
                if len(dino_data) > 0 and len(cosine_data) > 0:
                    current_ratio = cosine_data[-1] / dino_data[-1] if dino_data[-1] != 0 else 0
                    textstr = f'Latest Ratio:\nCosine/DINO = {current_ratio:.3f}'
                    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
                    ax3.text(0.02, 0.98, textstr, transform=ax3.transAxes, fontsize=10,
                             verticalalignment='top', bbox=props)

            plt.tight_layout()

            # Save plot with timestamp
            plot_filename = f"training_progress_epoch_{epoch + 1:03d}.png"
            plot_path = self.plot_dir / plot_filename
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()

            # Also save latest version for easy access
            latest_path = self.plot_dir / "latest_progress.png"

            # Recreate figure for latest version
            if has_loss_components:
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
            else:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

            # Repeat the plotting for latest version
            ax1.plot(epochs, self.training_losses, 'b-', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Total Training Loss')
            ax1.grid(True, alpha=0.3)

            if len(self.learning_rates) > 0:
                ax2.plot(epochs, self.learning_rates, 'g-', linewidth=2)
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Learning Rate')
                ax2.set_title('Learning Rate')
                ax2.grid(True, alpha=0.3)
                ax2.set_yscale('log')

            if has_loss_components:
                component_epochs = range(1, min(len(self.dino_losses), len(self.cosine_losses)) + 1)
                dino_data = self.dino_losses[:len(component_epochs)]
                cosine_data = self.cosine_losses[:len(component_epochs)]

                ax3.plot(component_epochs, dino_data, 'b-', linewidth=2, label='DINO')
                ax3.plot(component_epochs, cosine_data, 'r-', linewidth=2, label='Cosine')
                ax3.set_xlabel('Epoch')
                ax3.set_ylabel('Loss Components')
                ax3.set_title('Loss Breakdown')
                ax3.grid(True, alpha=0.3)
                ax3.legend()

            plt.tight_layout()
            plt.savefig(latest_path, dpi=150, bbox_inches='tight')
            plt.close()

            self.logger.info(f"Training plots saved: {plot_path}")

            # Log current loss component status
            if has_loss_components and len(self.dino_losses) > 0:
                latest_dino = self.dino_losses[-1]
                latest_cosine = self.cosine_losses[-1]
                latest_ratio = latest_cosine / latest_dino if latest_dino != 0 else 0
                self.logger.info(f"Current loss components - DINO: {latest_dino:.4f}, "
                                 f"Cosine: {latest_cosine:.4f}, Ratio: {latest_ratio:.3f}")

        except Exception as e:
            self.logger.warning(f"Plot generation failed: {e}")

    def detect_output_dimension(self):
        """Robustly detect model output dimension."""
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)

            # Try teacher first (more reliable)
            try:
                output = self.teacher(dummy_input)
                if len(output.shape) >= 2:
                    return output.shape[-1]
            except Exception as e:
                self.logger.warning(f"Teacher forward test failed: {e}")

            # Try student base model
            try:
                output = self.student.base_model(dummy_input)
                if len(output.shape) >= 2:
                    return output.shape[-1]
            except Exception as e:
                self.logger.warning(f"Student base forward test failed: {e}")

            # Fallback to known ViT-B/16 dimension
            self.logger.warning("Using fallback output dimension")
            return 768

    def setup_training(self):
        """Setup optimizer, scheduler, and loss function."""
        # Optimizer - only trainable LoRA parameters
        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = AdamW(
            trainable_params,
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
            betas=(0.9, 0.95)  # DINO-style betas
        )

        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.args.epochs,
            eta_min=self.args.lr * 0.01
        )

        # DINO loss with proper temperature scheduling
        # Calculate crops based on mode: 2 views * (2 global + local crops)
        local_crops_count = 4 if self.args.quick_test else 8
        ncrops = 2 * (2 + local_crops_count)  # 2 views * (global + local crops)
        warmup_epochs = max(1, self.args.epochs // 10)  # 10% warmup

        self.criterion = DINOLoss(
            out_dim=self.out_dim,
            ncrops=ncrops,
            warmup_teacher_temp=0.04,
            teacher_temp=0.07,
            warmup_teacher_temp_epochs=warmup_epochs,
            nepochs=self.args.epochs,
            student_temp=0.1
        ).to(self.device)

        self.logger.info(f"Training setup complete: {ncrops} crops, {warmup_epochs} warmup epochs")
    def setup_momentum_schedule(self):
        """Setup EMA momentum schedule (0.996 -> 1.0)."""
        self.momentum_schedule = np.linspace(0.996, 1.0, self.args.epochs)
        self.logger.info(f"Momentum schedule: {self.momentum_schedule[0]:.3f} -> {self.momentum_schedule[-1]:.3f}")

    @torch.no_grad()
    def update_teacher(self, epoch):
        """Update teacher model with EMA of student's effective weights."""
        # Get momentum for the current epoch
        momentum = self.momentum_schedule[min(epoch, len(self.momentum_schedule) - 1)]

        # Create a temporary student model with merged LoRA weights.
        temp_student = copy.deepcopy(self.student)

        # Merge LoRA adaptations into the weights
        merged_student = temp_student.dino_backbone.merge_and_unload()

        # Get the state dictionaries for the teacher and the newly merged student
        teacher_params = dict(self.teacher.named_parameters())
        student_effective_params = dict(merged_student.named_parameters())

        # Perform the EMA update using the effective weights from the merged student
        for name, teacher_param in teacher_params.items():
            if name in student_effective_params:
                # Get the corresponding effective weight from the merged student
                student_param_data = student_effective_params[name].data.to(teacher_param.device)

                # Apply the EMA formula: W_teacher = m * W_teacher + (1-m) * W_student_effective
                teacher_param.data.mul_(momentum).add_(student_param_data, alpha=1 - momentum)

    def verify_gradients(self):
        """Verify gradient flow to LoRA parameters only."""
        lora_params_with_grad = 0
        base_params_with_grad = 0
        total_grad_norm = 0.0

        for name, param in self.student.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                total_grad_norm += grad_norm ** 2

                if ('lora_A' in name or 'lora_B' in name or
                        'ray_embedding_mlp' in name or 'multi_view_aggregation' in name):
                    lora_params_with_grad += 1
                    # STEP 4.4: Special logging for aggregation parameters
                    if 'multi_view_aggregation' in name:
                        if 'agg_token' in name:
                            self.logger.info(f"✅ AGG token gradient norm: {grad_norm:.4f}")
                        elif 'transformer_layer' in name and grad_norm > 0.001:
                            param_type = name.split('.')[-1] if '.' in name else name
                            self.logger.info(f"✅ Transformer '{param_type}' gradient norm: {grad_norm:.4f}")
                else:
                    base_params_with_grad += 1
                    if param.requires_grad:
                        self.logger.warning(f"Base parameter {name} has gradients!")

        total_grad_norm = total_grad_norm ** 0.5
        success = lora_params_with_grad > 0 and base_params_with_grad == 0

        self.logger.info(f"Gradient check: {lora_params_with_grad} LoRA params, "
                         f"{base_params_with_grad} base params, "
                         f"total norm: {total_grad_norm:.4f}")

        return success, total_grad_norm

    def train_epoch(self, epoch):
        """Train for one epoch with comprehensive monitoring."""
        self.student.train()
        self.teacher.eval()

        epoch_combined_sum = 0  # Running sum of combined losses
        epoch_dino_sum = 0  # Running sum of DINO losses
        total_steps = 0
        max_steps = self.args.max_steps_per_epoch if self.args.quick_test else len(self.dataloader)

        # Enhanced progress bar
        desc = f"Epoch {epoch + 1}/{self.args.epochs}"
        pbar = tqdm(enumerate(self.dataloader), total=min(len(self.dataloader), max_steps), desc=desc)

        for step, batch_data in pbar:
            if self.args.quick_test and step >= max_steps:
                break

            # Move batch data to device
            try:
                for view_key in ['view1', 'view2']:
                    batch_data[view_key]['plucker_rays'] = batch_data[view_key]['plucker_rays'].to(self.device,
                                                                                                   non_blocking=True)
                    batch_data[view_key]['image_crops'] = [
                        crop.to(self.device, non_blocking=True) for crop in batch_data[view_key]['image_crops']
                    ]
            except Exception as e:
                self.logger.error(f"Batch processing failed at step {step}: {e}")
                continue

            # Forward pass
            self.optimizer.zero_grad()

            try:
                # Student forward pass - process each crop separately
                student_crop_features = self.student.forward_crops_separately(batch_data)

                # STEP 4.4: Dual forward pass - add aggregation processing
                try:
                    # Get aggregated features for the auxiliary loss
                    aggregation_output = self.student.forward_batch(batch_data)
                    student_aggregated_features = aggregation_output['aggregated_features']  # [batch_size, 768]
                except Exception as e:
                    self.logger.error(f"Aggregation forward pass failed at step {step}: {e}")
                    continue

                # Concatenate all student crop features: [num_crops * batch_size, 768]
                all_student_features = torch.cat(student_crop_features, dim=0)

                # Teacher forward pass with scene-level target creation
                with torch.no_grad():
                    # Collect all global crops (first 2 from each view)
                    global_crops_list = [
                        batch_data['view1']['image_crops'][0],  # View1 global crop 1
                        batch_data['view1']['image_crops'][1],  # View1 global crop 2
                        batch_data['view2']['image_crops'][0],  # View2 global crop 1
                        batch_data['view2']['image_crops'][1],  # View2 global crop 2
                    ]
                    global_crops = torch.cat(global_crops_list, dim=0)
                    teacher_output = self.teacher(global_crops)

                    # STEP 4.4: Create teacher scene target by averaging view representations
                    # teacher_output shape: [4 * batch_size, 768] (4 global crops per batch)
                    # Reshape to [batch_size, 4, 768] then average across crops to get scene representation
                    batch_size = batch_data['view1']['plucker_rays'].shape[0]
                    teacher_reshaped = teacher_output.view(batch_size, 4, -1)  # [batch_size, 4, 768]
                    teacher_scene_target = teacher_reshaped.mean(dim=1)  # [batch_size, 768]

                # Compute DINO loss with proper crop alignment
                dino_loss = self.criterion(all_student_features, teacher_output, epoch)

                # STEP 4.4: Compute auxiliary cosine similarity loss
                try:
                    # Normalize features for cosine similarity
                    student_agg_normalized = F.normalize(student_aggregated_features, p=2, dim=1)
                    teacher_scene_normalized = F.normalize(teacher_scene_target, p=2, dim=1)

                    # Compute cosine similarity and convert to loss (1 - similarity)
                    cosine_similarity = torch.sum(student_agg_normalized * teacher_scene_normalized, dim=1)
                    cosine_loss = (1.0 - cosine_similarity).mean()

                    # Combine losses with weighting (small weight preserves DINO dynamics)
                    combined_loss = dino_loss + 0.05 * cosine_loss

                    # Use combined loss for backward pass
                    loss = combined_loss

                except Exception as e:
                    self.logger.error(f"Auxiliary loss computation failed at step {step}: {e}")
                    # Fallback to DINO-only training
                    cosine_loss = torch.tensor(0.0, device=self.device)
                    combined_loss = dino_loss
                    loss = dino_loss

                # Check for NaN
                if torch.isnan(loss) or torch.isinf(loss):
                    self.logger.warning(f"Invalid loss at step {step}: {loss.item()}")
                    continue

            except Exception as e:
                self.logger.error(f"Forward pass failed at step {step}: {e}")
                continue

            # Backward pass
            try:
                loss.backward()

                # Gradient verification on first step
                if epoch == 0 and step == 0:
                    grad_success, grad_norm = self.verify_gradients()
                    if not grad_success:
                        self.logger.error("Gradient verification failed!")
                        raise RuntimeError("LoRA gradients not working correctly")
                    else:
                        self.logger.info("✅ Gradient verification passed")

                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.student.parameters() if p.requires_grad],
                    max_norm=3.0
                )

                # Optimizer step
                self.optimizer.step()

                # Update teacher with momentum scheduling
                self.update_teacher(epoch)

            except Exception as e:
                self.logger.error(f"Backward pass failed at step {step}: {e}")
                continue

            # STEP 4.4: Update metrics with loss component tracking
            epoch_combined_sum += loss.item()  # Track combined loss sum
            epoch_dino_sum += dino_loss.item()  # Track DINO loss sum
            total_steps += 1

            # Track loss components for monitoring (add to class if not exists)
            if not hasattr(self, 'dino_losses'):
                self.dino_losses = []
                self.cosine_losses = []
            self.dino_losses.append(dino_loss.item())
            self.cosine_losses.append(cosine_loss.item())

            # Update progress bar
            current_lr = self.optimizer.param_groups[0]['lr']
            momentum = self.momentum_schedule[min(epoch, len(self.momentum_schedule) - 1)]

            # STEP 4.4: Enhanced progress metrics with loss component monitoring
            progress_metrics = {
                'Combined': f"{loss.item():.4f}",
                'DINO': f"{dino_loss.item():.4f}",
                'Cos': f"{cosine_loss.item():.4f}",
                'AvgComb': f"{epoch_combined_sum / total_steps:.4f}",
                'AvgDINO': f"{epoch_dino_sum / total_steps:.4f}",
                'LR': f"{current_lr:.5f}",
                'Mom': f"{momentum:.3f}",
            }

            # Add memory info for CUDA
            if self.device.type == 'cuda':
                memory_used = torch.cuda.memory_allocated() / 1e9
                progress_metrics['Mem'] = f"{memory_used:.1f}GB"

            # Add gradient norm
            if 'grad_norm' in locals():
                progress_metrics['GNorm'] = f"{grad_norm:.2f}"

            pbar.set_postfix(progress_metrics)

            # Periodic cleanup
            if step % 50 == 0 and self.device.type == 'cuda':
                torch.cuda.empty_cache()

        # Calculate epoch averages for loss components
        if total_steps > 0:
            epoch_dino_avg = epoch_dino_sum / total_steps
            epoch_combined_avg = epoch_combined_sum / total_steps

            if hasattr(self, 'cosine_losses') and len(self.cosine_losses) > 0:
                # Get cosine losses from this epoch only
                epoch_start_idx = len(self.cosine_losses) - total_steps
                epoch_cosine_avg = sum(self.cosine_losses[epoch_start_idx:]) / total_steps
                self.logger.info(
                    f"Epoch averages - DINO: {epoch_dino_avg:.4f}, Cosine: {epoch_cosine_avg:.4f}, Combined: {epoch_combined_avg:.4f}")
            else:
                self.logger.info(f"Epoch averages - DINO: {epoch_dino_avg:.4f}, Combined: {epoch_combined_avg:.4f}")

        # Return DINO average for comparison with previous phases
        return epoch_dino_sum / max(total_steps, 1)

    def save_checkpoint(self, epoch, loss, is_best=False):
        """Save comprehensive training checkpoint."""
        checkpoint_dir = Path("phase2_checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)

        # Save student LoRA adapters separately
        student_path = checkpoint_dir / f"student_lora_epoch_{epoch}"
        self.student.save_pretrained(str(student_path))

        # Save full training state
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'student_state_dict': self.student.state_dict(),
            'teacher_state_dict': self.teacher.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'criterion_state_dict': self.criterion.state_dict(),
            'args': self.args,
            'momentum_schedule': self.momentum_schedule,
            'training_losses': self.training_losses,
            'learning_rates': self.learning_rates,
        }

        # Save checkpoint
        checkpoint_name = f"{'best_' if is_best else ''}checkpoint_epoch_{epoch}.pt"
        checkpoint_path = checkpoint_dir / checkpoint_name
        torch.save(checkpoint, checkpoint_path)

        self.logger.info(f"Checkpoint saved: {checkpoint_path}")

        if is_best:
            # Also save as 'best.pt' for easy loading
            best_path = checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best model saved: {best_path}")

    def train(self):
        """Main training loop with comprehensive monitoring."""

        # Check if DataLoader is ready
        if self.dataloader is None:
            self.logger.info("Skipping training - DataLoader not available")
            self.logger.info("Data pipeline validation complete!")
            return

        self.logger.info("Starting training loop...")
        start_time = time.time()

        best_loss = float('inf')

        try:
            for epoch in range(self.args.epochs):
                epoch_start = time.time()

                # Train one epoch
                epoch_loss = self.train_epoch(epoch)
                self.training_losses.append(epoch_loss)
                self.learning_rates.append(self.optimizer.param_groups[0]['lr'])

                # Update learning rate
                self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']

                # Epoch summary
                epoch_time = time.time() - epoch_start
                self.logger.info(f"Epoch {epoch + 1}/{self.args.epochs} completed in {epoch_time:.1f}s")
                self.logger.info(f"DINO Loss: {epoch_loss:.4f}, LR: {current_lr:.5f}")

                # Generate plots
                if (epoch + 1) % self.args.plot_frequency == 0:
                    self.plot_training_progress(epoch)

                # Save best model
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    self.save_checkpoint(epoch, epoch_loss, is_best=True)
                    self.logger.info(f"New best loss: {best_loss:.4f}")

                # Regular checkpointing
                if (epoch + 1) % 5 == 0 or epoch == self.args.epochs - 1:
                    self.save_checkpoint(epoch, epoch_loss, is_best=False)

                # Early stopping for quick test
                if self.args.quick_test and epoch >= 2:
                    self.logger.info("Quick test mode - early stopping")
                    break

                # Loss trend analysis
                if len(self.training_losses) >= 3:
                    recent_trend = np.mean(self.training_losses[-3:]) - np.mean(self.training_losses[-6:-3]) if len(
                        self.training_losses) >= 6 else 0
                    if recent_trend < 0:
                        self.logger.info(f"Loss improving (trend: {recent_trend:.4f})")
                    else:
                        self.logger.info(f"Loss plateau/increasing (trend: {recent_trend:.4f})")

        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as e:
            self.logger.error(f"Training error: {e}", exc_info=True)
            raise

        finally:
            # Generate final plots
            if len(self.training_losses) > 0:
                self.plot_training_progress(len(self.training_losses) - 1)

            # Final summary
            total_time = time.time() - start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            seconds = int(total_time % 60)

            self.logger.info(f"Training completed in {hours:02d}:{minutes:02d}:{seconds:02d}")
            self.logger.info(f"Best loss achieved: {best_loss:.4f}")
            if len(self.training_losses) > 0:
                self.logger.info(f"Final loss: {self.training_losses[-1]:.4f}")

                # Training success assessment
                if len(self.training_losses) > 1:
                    improvement = self.training_losses[0] - self.training_losses[-1]
                    if improvement > 0:
                        self.logger.info(f"Training successful! Loss improved by {improvement:.4f}")
                    else:
                        self.logger.warning(f"Training may need tuning. Loss changed by {improvement:.4f}")

            self.logger.info("Phase 2 training complete!")


def parse_args():
    """Parse command line arguments with comprehensive options."""
    parser = argparse.ArgumentParser(
        description="Phase 2: 3D-Aware DINO with Multi-View Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode settings
    parser.add_argument('--quick-test', action='store_true',
                        help='Enable quick test mode for development (reduced crops and epochs)')
    parser.add_argument('--run-tests', action='store_true', default=True,
                        help='Run validation tests during setup')
    parser.add_argument('--no-tests', dest='run_tests', action='store_false',
                        help='Skip validation tests for faster startup')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.04,
                        help='Weight decay (L2 regularization)')

    # Quick test parameters
    parser.add_argument('--max-steps-per-epoch', type=int, default=50,
                        help='Max steps per epoch in quick test mode')

    # Plotting options
    parser.add_argument('--plot-frequency', type=int, default=5,
                        help='Generate plots every N epochs')

    # Advanced options
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=1736,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Main entry point with professional setup."""
    args = parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    # Quick test adjustments
    if args.quick_test:
        args.epochs = min(args.epochs, 5)
        print("⚡ Quick Test Mode Enabled")
        print(f"   • Epochs reduced to: {args.epochs}")
        print(f"   • Steps per epoch: {args.max_steps_per_epoch}")
        print(f"   • Local crops: 4 (instead of 8)")
        print(f"   • Optimized for development testing")
    else:
        print("🚀 Full Training Mode")
        print(f"   • Epochs: {args.epochs}")
        print(f"   • Local crops: 8 (full DINO)")
        print(f"   • Production configuration")

    print("📊 Current Implementation Status:")
    print("   ✅ Step 4.1: MultiViewAggregation module implemented")
    print("   ✅ Step 4.2: Aggregation forward pass logic implemented")
    print("   ✅ Step 4.3: Integration into DINO3DAware completed")
    print("   📋 Ready for Step 4.4: Training Integration")

    # Create and run trainer
    try:
        trainer = DINOTrainer(args)
        trainer.train()

        # Final status
        if trainer.dataloader is not None:
            print("🎉 Phase 2 training completed successfully!")
        else:
            print("⚠️ Training skipped due to missing dataset")
            print("📁 Please ensure NeRF Synthetic Blender dataset is available")

    except Exception as e:
        print(f"💥 Training failed: {e}")
        raise

    print("✅ Phase 2 script execution complete!")


if __name__ == "__main__":
    main()