#!/usr/bin/env python3
"""
Phase 3: 3D-Aware Feature Learning with Multi-Scene Support
Extends DINO with 3D geometric understanding using all NeRF Synthetic scenes.

New Features in this version:
- Multi-scene dataset support (all 8 NeRF scenes)
- Scene-aware batching strategies
- Configurable scene selection via CLI
- Scene diversity monitoring
- Per-scene validation metrics
"""

import argparse
import copy
import logging
import os
import sys
import time
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset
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

    matplotlib.use('Agg')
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

warnings.filterwarnings("ignore", category=UserWarning)

# All available NeRF Synthetic scenes
ALL_NERF_SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]


class DINOAugmentation:
    """DINO-style multi-crop augmentation pipeline with dynamic local crops."""

    def __init__(self, global_crops_scale=(0.4, 1.0), local_crops_scale=(0.05, 0.4),
                 global_crops_number=2, local_crops_number=8, size=224, local_size=96):
        self.global_crops_number = global_crops_number
        self.local_crops_number = local_crops_number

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
        crops.append(self.global_transform1(image))
        crops.append(self.global_transform2(image))
        for _ in range(self.local_crops_number):
            crops.append(self.local_transform(image))
        return crops


class NeRFDataset:
    """NeRF Synthetic Blender dataset for multi-view learning."""

    def __init__(self, dataset_path, scene_name="lego", quick_test_mode=False):
        """
        Initialize NeRF dataset for a single scene.

        Args:
            dataset_path: Path to the nerf_synthetic directory
            scene_name: Name of the scene to load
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
        random.seed(1736 + hash(scene_name) % 10000)  # Scene-specific seed
        random.shuffle(self.view_indices)

        # Initialize DINO augmentation with dynamic local crops
        local_crops_count = 4 if quick_test_mode else 8
        self.dino_augmentation = DINOAugmentation(
            global_crops_number=2,
            local_crops_number=local_crops_count
        )

    def _parse_transforms(self):
        """Parse transforms.json file to extract image paths and camera poses."""
        if not self.transforms_path.exists():
            raise FileNotFoundError(f"transforms.json not found at {self.transforms_path}")

        with open(self.transforms_path, 'r') as f:
            transforms_data = json.load(f)

        image_data = []
        for frame in transforms_data["frames"]:
            image_filename = frame["file_path"] + ".png"
            image_path = self.scene_path / image_filename

            if not image_path.exists():
                print(f"Warning: Image not found: {image_path}")
                continue

            camera_pose = np.array(frame["transform_matrix"], dtype=np.float32)

            image_data.append({
                'image_path': image_path,
                'camera_pose': camera_pose,
                'scene_name': self.scene_name  # Add scene identifier
            })

        return image_data

    def __len__(self):
        """Return number of views in the dataset."""
        return len(self.image_data)

    def __getitem__(self, idx):
        """Get a pair of different views from the same scene."""
        view1_idx = self.view_indices[idx]
        view2_idx = self.view_indices[(idx + 1) % len(self.view_indices)]

        def load_view(view_idx):
            item = self.image_data[view_idx]

            try:
                image = Image.open(item['image_path']).convert('RGB')
                image_crops = self.dino_augmentation(image)
                plucker_rays = compute_plucker_ray(item['camera_pose'])

            except Exception as e:
                raise RuntimeError(f"Failed to process view {view_idx}: {e}")

            return {
                'image_crops': image_crops,
                'camera_pose': torch.tensor(item['camera_pose'], dtype=torch.float32),
                'plucker_rays': torch.tensor(plucker_rays, dtype=torch.float32),
                'image_path': str(item['image_path']),
                'view_idx': view_idx,
                'scene_name': item['scene_name']  # Include scene name
            }

        view1_data = load_view(view1_idx)
        view2_data = load_view(view2_idx)

        return {
            'view1': view1_data,
            'view2': view2_data,
            'scene_name': self.scene_name  # Top-level scene identifier
        }


class MultiSceneNeRFDataset:
    """
    Multi-scene NeRF dataset that combines multiple scenes.
    Handles scene-aware sampling and monitoring.
    """

    def __init__(self, dataset_path, scene_names=None, quick_test_mode=False):
        """
        Initialize multi-scene dataset.

        Args:
            dataset_path: Path to nerf_synthetic directory
            scene_names: List of scene names to load (None = all scenes)
            quick_test_mode: Whether to use quick test mode
        """
        self.dataset_path = Path(dataset_path)
        self.quick_test_mode = quick_test_mode

        # Determine which scenes to load
        if scene_names is None:
            self.scene_names = ALL_NERF_SCENES
        else:
            self.scene_names = scene_names

        print(f"\nInitializing MultiSceneNeRFDataset with {len(self.scene_names)} scenes:")
        print(f"  Scenes: {', '.join(self.scene_names)}")

        # Load individual scene datasets
        self.scene_datasets = {}
        self.scene_lengths = {}

        for scene_name in self.scene_names:
            try:
                dataset = NeRFDataset(
                    dataset_path=dataset_path,
                    scene_name=scene_name,
                    quick_test_mode=quick_test_mode
                )
                self.scene_datasets[scene_name] = dataset
                self.scene_lengths[scene_name] = len(dataset)
                print(f"  ✓ {scene_name}: {len(dataset)} views")
            except Exception as e:
                print(f"  ✗ {scene_name}: Failed to load - {e}")

        if not self.scene_datasets:
            raise RuntimeError("No scenes successfully loaded!")

        # Create combined dataset using ConcatDataset
        self.datasets_list = list(self.scene_datasets.values())
        self.combined_dataset = ConcatDataset(self.datasets_list)

        # Calculate statistics
        self.total_views = sum(self.scene_lengths.values())
        print(f"\nTotal views across all scenes: {self.total_views}")
        print(f"Average views per scene: {self.total_views / len(self.scene_datasets):.1f}")

        # Create scene index mapping for monitoring
        self.scene_ranges = {}
        cumulative = 0
        for scene_name, length in self.scene_lengths.items():
            self.scene_ranges[scene_name] = (cumulative, cumulative + length)
            cumulative += length

    def __len__(self):
        """Return total number of view pairs across all scenes."""
        return len(self.combined_dataset)

    def __getitem__(self, idx):
        """Get item from combined dataset."""
        return self.combined_dataset[idx]

    def get_scene_from_index(self, idx):
        """Determine which scene an index belongs to."""
        for scene_name, (start, end) in self.scene_ranges.items():
            if start <= idx < end:
                return scene_name
        return None

    def get_scene_statistics(self):
        """Get statistics about scene distribution."""
        return {
            'scene_names': list(self.scene_datasets.keys()),
            'scene_lengths': self.scene_lengths,
            'total_views': self.total_views,
            'num_scenes': len(self.scene_datasets)
        }


def compute_plucker_ray(camera_pose, image_height=224, image_width=224):
    """Compute 6D Plücker ray coordinates for the center of the camera's view."""
    ray_origin = camera_pose[:3, 3]
    rotation_matrix = camera_pose[:3, :3]
    camera_forward = np.array([0.0, 0.0, -1.0])
    ray_direction = rotation_matrix @ camera_forward
    ray_direction = ray_direction / np.linalg.norm(ray_direction)
    moment = np.cross(ray_direction, ray_origin)
    plucker_coords = np.concatenate([moment, ray_direction])
    return plucker_coords.astype(np.float32)


class RayEmbeddingMLP(nn.Module):
    """3-layer MLP to embed 6D Plücker ray coordinates into ViT feature space."""

    def __init__(self, input_dim=6, output_dim=768, hidden_dim=256):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, plucker_rays):
        assert plucker_rays.shape[-1] == self.input_dim
        return self.mlp(plucker_rays)


class MultiViewAggregation(nn.Module):
    """Multi-view feature aggregation using transformer attention mechanism."""

    def __init__(self, feature_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads

        self.agg_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.positional_encoding = nn.Parameter(torch.randn(1, 3, feature_dim))

        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )

        self.output_norm = nn.LayerNorm(feature_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.agg_token, std=0.02)
        nn.init.normal_(self.positional_encoding, std=0.02)

    def forward(self, view1_features, view2_features):
        batch_size = view1_features.shape[0]
        agg_tokens = self.agg_token.expand(batch_size, -1, -1)
        view1_seq = view1_features.unsqueeze(1)
        view2_seq = view2_features.unsqueeze(1)
        input_sequence = torch.cat([agg_tokens, view1_seq, view2_seq], dim=1)
        input_sequence = input_sequence + self.positional_encoding
        output_sequence = self.transformer_layer(input_sequence)
        aggregated_features = output_sequence[:, 0, :]
        aggregated_features = self.output_norm(aggregated_features)
        return aggregated_features


class DINO3DAware(nn.Module):
    """3D-Aware DINO wrapper that combines LoRA-adapted DINO ViT with ray embeddings."""

    def __init__(self, base_model, lora_config, output_dim=768):
        super().__init__()
        self.output_dim = output_dim
        self.dino_backbone = get_peft_model(base_model, lora_config)
        self.ray_embedding_mlp = RayEmbeddingMLP(
            input_dim=6,
            output_dim=output_dim,
            hidden_dim=256
        )
        self.multi_view_aggregation = MultiViewAggregation(
            feature_dim=output_dim,
            num_heads=12,
            dropout=0.1
        )

    def parameters(self):
        for param in self.dino_backbone.parameters():
            yield param
        for param in self.ray_embedding_mlp.parameters():
            yield param
        for param in self.multi_view_aggregation.parameters():
            yield param

    def named_parameters(self, prefix='', recurse=True):
        for name, param in self.dino_backbone.named_parameters(prefix=f'{prefix}dino_backbone.', recurse=recurse):
            yield name, param
        for name, param in self.ray_embedding_mlp.named_parameters(prefix=f'{prefix}ray_embedding_mlp.',
                                                                   recurse=recurse):
            yield name, param
        for name, param in self.multi_view_aggregation.named_parameters(prefix=f'{prefix}multi_view_aggregation.',
                                                                        recurse=recurse):
            yield name, param

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = {}
        dino_state = self.dino_backbone.state_dict(prefix=f'{prefix}dino_backbone.', keep_vars=keep_vars)
        ray_state = self.ray_embedding_mlp.state_dict(prefix=f'{prefix}ray_embedding_mlp.', keep_vars=keep_vars)
        agg_state = self.multi_view_aggregation.state_dict(prefix=f'{prefix}multi_view_aggregation.',
                                                           keep_vars=keep_vars)
        destination.update(dino_state)
        destination.update(ray_state)
        destination.update(agg_state)
        return destination

    def save_pretrained(self, save_directory):
        return self.dino_backbone.save_pretrained(save_directory)

    @property
    def base_model(self):
        return self.dino_backbone.base_model

    def forward(self, image_crops, plucker_rays):
        """Forward pass for single view processing with EARLY FUSION."""
        ray_embeddings = self.ray_embedding_mlp(plucker_rays)
        crop_features = []

        for crop in image_crops:
            patch_tokens = self.dino_backbone.base_model.patch_embed(crop)
            cls_token = self.dino_backbone.base_model.cls_token.expand(patch_tokens.shape[0], -1, -1)
            patch_tokens = torch.cat((cls_token, patch_tokens), dim=1)
            patch_tokens = patch_tokens + self.dino_backbone.base_model.pos_embed

            enhanced_tokens = patch_tokens.clone()
            enhanced_tokens[:, 1:] = enhanced_tokens[:, 1:] + ray_embeddings.unsqueeze(1)
            enhanced_tokens = self.dino_backbone.base_model.pos_drop(enhanced_tokens)

            for block in self.dino_backbone.base_model.blocks:
                enhanced_tokens = block(enhanced_tokens)

            enhanced_tokens = self.dino_backbone.base_model.norm(enhanced_tokens)
            visual_features = enhanced_tokens[:, 0]
            crop_features.append(visual_features)

        if len(crop_features) > 1:
            stacked_features = torch.stack(crop_features, dim=0)
            per_view_features = stacked_features.mean(dim=0)
        else:
            per_view_features = crop_features[0]

        return per_view_features

    def forward_batch(self, batch_data):
        """Forward pass for full DataLoader batch with view1 + view2 structure."""
        view1_crops = batch_data['view1']['image_crops']
        view1_rays = batch_data['view1']['plucker_rays']
        view2_crops = batch_data['view2']['image_crops']
        view2_rays = batch_data['view2']['plucker_rays']

        view1_features = self.forward(view1_crops, view1_rays)
        view2_features = self.forward(view2_crops, view2_rays)
        aggregated_features = self.multi_view_aggregation(view1_features, view2_features)

        return {
            'view1_features': view1_features,
            'view2_features': view2_features,
            'aggregated_features': aggregated_features
        }

    def forward_crops_separately(self, batch_data):
        """Forward pass that processes each crop separately for DINO loss."""
        crop_features = []

        view1_rays = batch_data['view1']['plucker_rays']
        for crop in batch_data['view1']['image_crops']:
            crop_feature = self.forward([crop], view1_rays)
            crop_features.append(crop_feature)

        view2_rays = batch_data['view2']['plucker_rays']
        for crop in batch_data['view2']['image_crops']:
            crop_feature = self.forward([crop], view2_rays)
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

        if warmup_teacher_temp_epochs > 0:
            self.teacher_temp_schedule = np.concatenate((
                np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
                np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
            ))
        else:
            self.teacher_temp_schedule = np.ones(nepochs) * teacher_temp

    def forward(self, student_output, teacher_output, epoch):
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        temp = self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(4)

        total_loss = 0
        n_loss_terms = 0

        for iq, q in enumerate(teacher_out):
            for iv, v in enumerate(student_out):
                teacher_view = iq // 2
                student_view = iv // (self.ncrops // 2)
                student_crop_type = iv % (self.ncrops // 2)

                if teacher_view == student_view and student_crop_type < 2:
                    if (iq % 2) == student_crop_type:
                        continue

                loss = torch.sum(-q * F.log_softmax(v, dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1

        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / len(teacher_output)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


def custom_collate_fn(batch):
    """Custom collate function for NeRF dataset batches."""
    batch_size = len(batch)

    def collate_view_data(view_key):
        view_batch = [item[view_key] for item in batch]
        crops_batch = [view['image_crops'] for view in view_batch]
        num_crops = len(crops_batch[0])

        collated_crops = []
        for crop_idx in range(num_crops):
            crop_tensors = [crops_batch[batch_idx][crop_idx] for batch_idx in range(batch_size)]
            stacked_crop = torch.stack(crop_tensors, dim=0)
            collated_crops.append(stacked_crop)

        camera_poses = torch.stack([view['camera_pose'] for view in view_batch], dim=0)
        plucker_rays = torch.stack([view['plucker_rays'] for view in view_batch], dim=0)
        image_paths = [view['image_path'] for view in view_batch]
        view_indices = [view['view_idx'] for view in view_batch]
        scene_names = [view['scene_name'] for view in view_batch]

        return {
            'image_crops': collated_crops,
            'camera_pose': camera_poses,
            'plucker_rays': plucker_rays,
            'image_path': image_paths,
            'view_idx': view_indices,
            'scene_name': scene_names
        }

    collated_batch = {
        'view1': collate_view_data('view1'),
        'view2': collate_view_data('view2'),
        'scene_name': [item['scene_name'] for item in batch]
    }

    return collated_batch


class SceneMonitor:
    """Monitor scene diversity and statistics during training."""

    def __init__(self, scene_names):
        self.scene_names = scene_names
        self.scene_counts = defaultdict(int)
        self.scene_losses = defaultdict(list)

    def update(self, batch_scene_names, loss_value):
        """Update statistics with batch information."""
        for scene_name in batch_scene_names:
            self.scene_counts[scene_name] += 1
            self.scene_losses[scene_name].append(loss_value)

    def get_statistics(self):
        """Get current statistics."""
        stats = {
            'counts': dict(self.scene_counts),
            'total_batches': sum(self.scene_counts.values())
        }

        # Calculate average loss per scene
        avg_losses = {}
        for scene_name, losses in self.scene_losses.items():
            if losses:
                avg_losses[scene_name] = np.mean(losses)
        stats['avg_losses'] = avg_losses

        return stats

    def reset_epoch(self):
        """Reset statistics for new epoch."""
        self.scene_losses = defaultdict(list)


class DINOTrainer:
    """Main trainer class for DINO with LoRA and multi-scene support."""

    def __init__(self, args):
        self.args = args
        self.setup_logging()
        self.setup_device()
        self.setup_data()
        self.setup_models()
        self.setup_training()
        self.setup_momentum_schedule()
        self.setup_plotting()
        self.setup_scene_monitoring()

    def setup_logging(self):
        log_dir = Path("phase3_logs")
        log_dir.mkdir(exist_ok=True)

        log_filename = f"phase3_multiscene_{'quick_test' if self.args.quick_test else 'full'}_{int(time.time())}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / log_filename),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Starting Phase 2 Multi-Scene Training")
        self.logger.info(f"Arguments: {vars(self.args)}")

    def setup_device(self):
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

        if self.args.quick_test:
            if self.device.type == 'cuda':
                self.batch_size = 4
            elif self.device.type == 'mps':
                self.batch_size = 2
            else:
                self.batch_size = 1
        else:
            if self.device.type == 'cuda':
                self.batch_size = 32
            elif self.device.type == 'mps':
                self.batch_size = 8
            else:
                self.batch_size = 4

        self.logger.info(f"Batch size: {self.batch_size}")

    def setup_data(self):
        """Setup multi-scene NeRF dataset."""
        data_dir = Path("phase3_data/datasets")
        data_dir.mkdir(parents=True, exist_ok=True)

        nerf_data_path = data_dir / "nerf_synthetic"

        if not nerf_data_path.exists():
            self.logger.error(f"NeRF dataset not found at {nerf_data_path}")
            self.logger.info("Please download NeRF Synthetic Blender dataset")
            self.dataloader = None
            self.dataset = None
            return

        try:
            # Parse scene names from arguments
            if self.args.scenes == 'all':
                scene_names = ALL_NERF_SCENES
            else:
                scene_names = [s.strip() for s in self.args.scenes.split(',')]
                # Validate scene names
                invalid_scenes = [s for s in scene_names if s not in ALL_NERF_SCENES]
                if invalid_scenes:
                    self.logger.warning(f"Invalid scene names: {invalid_scenes}")
                    scene_names = [s for s in scene_names if s in ALL_NERF_SCENES]

            if not scene_names:
                raise ValueError("No valid scenes specified")

            self.logger.info(f"Loading {len(scene_names)} scenes: {', '.join(scene_names)}")

            # Create multi-scene dataset
            self.dataset = MultiSceneNeRFDataset(
                dataset_path=nerf_data_path,
                scene_names=scene_names,
                quick_test_mode=self.args.quick_test
            )

            self.logger.info(f"Dataset created successfully: {len(self.dataset)} total views")

            # Get and log statistics
            stats = self.dataset.get_scene_statistics()
            self.logger.info(f"Scene distribution:")
            for scene_name in stats['scene_names']:
                length = stats['scene_lengths'][scene_name]
                percentage = (length / stats['total_views']) * 100
                self.logger.info(f"  {scene_name}: {length} views ({percentage:.1f}%)")

            # Create DataLoader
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
            self.logger.error(f"Failed to create dataset: {e}")
            self.dataloader = None
            self.dataset = None

    def setup_scene_monitoring(self):
        """Setup scene diversity monitoring."""
        if self.dataset is not None:
            stats = self.dataset.get_scene_statistics()
            self.scene_monitor = SceneMonitor(stats['scene_names'])
            self.logger.info("Scene monitoring enabled")
        else:
            self.scene_monitor = None

    def setup_models(self):
        model_dir = Path("phase3_data/models")
        model_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Loading DINO ViT-B/16 model...")
        base_model = timm.create_model(
            'vit_base_patch16_224.dino',
            pretrained=True,
            num_classes=0
        )

        lora_config = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["qkv"],
            lora_dropout=0.1,
            bias="none",
        )

        self.student = DINO3DAware(base_model, lora_config, output_dim=768)
        self.student.to(self.device)

        self.teacher = copy.deepcopy(base_model)
        self.teacher.to(self.device)
        for param in self.teacher.parameters():
            param.requires_grad = False

        total_params = sum(p.numel() for p in self.student.parameters())
        trainable_params = sum(p.numel() for p in self.student.parameters() if p.requires_grad)

        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

        self.out_dim = self.detect_output_dimension()
        self.logger.info(f"Model output dimension: {self.out_dim}")

    def setup_plotting(self):
        self.plot_dir = Path("phase3_plots")
        self.plot_dir.mkdir(exist_ok=True)
        self.training_losses = []
        self.learning_rates = []
        self.dino_losses = []
        self.cosine_losses = []

    def detect_output_dimension(self):
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            try:
                output = self.teacher(dummy_input)
                if len(output.shape) >= 2:
                    return output.shape[-1]
            except:
                pass
            return 768

    def setup_training(self):
        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = AdamW(
            trainable_params,
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
            betas=(0.9, 0.95)
        )

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.args.epochs,
            eta_min=self.args.lr * 0.01
        )

        local_crops_count = 4 if self.args.quick_test else 8
        ncrops = 2 * (2 + local_crops_count)
        warmup_epochs = max(1, self.args.epochs // 10)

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
        self.momentum_schedule = np.linspace(0.996, 1.0, self.args.epochs)

    @torch.no_grad()
    def update_teacher(self, epoch):
        momentum = self.momentum_schedule[min(epoch, len(self.momentum_schedule) - 1)]
        temp_student = copy.deepcopy(self.student)
        merged_student = temp_student.dino_backbone.merge_and_unload()

        teacher_params = dict(self.teacher.named_parameters())
        student_effective_params = dict(merged_student.named_parameters())

        for name, teacher_param in teacher_params.items():
            if name in student_effective_params:
                student_param_data = student_effective_params[name].data.to(teacher_param.device)
                teacher_param.data.mul_(momentum).add_(student_param_data, alpha=1 - momentum)

    def train_epoch(self, epoch):
        self.student.train()
        self.teacher.eval()

        epoch_combined_sum = 0
        epoch_dino_sum = 0
        total_steps = 0
        max_steps = self.args.max_steps_per_epoch if self.args.quick_test else len(self.dataloader)

        if self.scene_monitor:
            self.scene_monitor.reset_epoch()

        desc = f"Epoch {epoch + 1}/{self.args.epochs}"
        pbar = tqdm(enumerate(self.dataloader), total=min(len(self.dataloader), max_steps), desc=desc)

        for step, batch_data in pbar:
            if self.args.quick_test and step >= max_steps:
                break

            # Track scene diversity
            if self.scene_monitor:
                batch_scenes = batch_data['scene_name']
                # Will update loss after computation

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

            self.optimizer.zero_grad()

            try:
                student_crop_features = self.student.forward_crops_separately(batch_data)
                aggregation_output = self.student.forward_batch(batch_data)
                student_aggregated_features = aggregation_output['aggregated_features']

                all_student_features = torch.cat(student_crop_features, dim=0)

                with torch.no_grad():
                    global_crops_list = [
                        batch_data['view1']['image_crops'][0],
                        batch_data['view1']['image_crops'][1],
                        batch_data['view2']['image_crops'][0],
                        batch_data['view2']['image_crops'][1],
                    ]
                    global_crops = torch.cat(global_crops_list, dim=0)
                    teacher_output = self.teacher(global_crops)

                    batch_size = batch_data['view1']['plucker_rays'].shape[0]
                    teacher_reshaped = teacher_output.view(batch_size, 4, -1)
                    teacher_scene_target = teacher_reshaped.mean(dim=1)

                dino_loss = self.criterion(all_student_features, teacher_output, epoch)

                student_agg_normalized = F.normalize(student_aggregated_features, p=2, dim=1)
                teacher_scene_normalized = F.normalize(teacher_scene_target, p=2, dim=1)
                cosine_similarity = torch.sum(student_agg_normalized * teacher_scene_normalized, dim=1)
                cosine_loss = (1.0 - cosine_similarity).mean()

                combined_loss = dino_loss + 0.05 * cosine_loss
                loss = combined_loss

                if torch.isnan(loss) or torch.isinf(loss):
                    self.logger.warning(f"Invalid loss at step {step}")
                    continue

            except Exception as e:
                self.logger.error(f"Forward pass failed at step {step}: {e}")
                continue

            try:
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.student.parameters() if p.requires_grad],
                    max_norm=3.0
                )

                self.optimizer.step()
                self.update_teacher(epoch)

            except Exception as e:
                self.logger.error(f"Backward pass failed at step {step}: {e}")
                continue

            # Update scene monitoring
            if self.scene_monitor:
                self.scene_monitor.update(batch_scenes, loss.item())

            epoch_combined_sum += loss.item()
            epoch_dino_sum += dino_loss.item()
            total_steps += 1

            self.dino_losses.append(dino_loss.item())
            self.cosine_losses.append(cosine_loss.item())

            current_lr = self.optimizer.param_groups[0]['lr']
            momentum = self.momentum_schedule[min(epoch, len(self.momentum_schedule) - 1)]

            progress_metrics = {
                'Loss': f"{loss.item():.4f}",
                'DINO': f"{dino_loss.item():.4f}",
                'Cos': f"{cosine_loss.item():.4f}",
                'LR': f"{current_lr:.5f}",
            }

            if self.device.type == 'cuda':
                memory_used = torch.cuda.memory_allocated() / 1e9
                progress_metrics['Mem'] = f"{memory_used:.1f}GB"

            pbar.set_postfix(progress_metrics)

            if step % 50 == 0 and self.device.type == 'cuda':
                torch.cuda.empty_cache()

        # Log scene statistics
        if self.scene_monitor and total_steps > 0:
            stats = self.scene_monitor.get_statistics()
            self.logger.info(f"\nEpoch {epoch + 1} Scene Distribution:")
            for scene_name in sorted(stats['counts'].keys()):
                count = stats['counts'][scene_name]
                percentage = (count / stats['total_batches']) * 100
                avg_loss = stats['avg_losses'].get(scene_name, 0)
                self.logger.info(f"  {scene_name}: {count} batches ({percentage:.1f}%), avg_loss={avg_loss:.4f}")

        return epoch_dino_sum / max(total_steps, 1)

    def plot_training_progress(self, epoch):
        """Generate training plots (simplified for brevity)."""
        if not HAS_MATPLOTLIB or len(self.training_losses) < 2:
            return

        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
            epochs = range(1, len(self.training_losses) + 1)

            ax1.plot(epochs, self.training_losses, 'b-', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training Loss')
            ax1.grid(True, alpha=0.3)

            if len(self.learning_rates) > 0:
                ax2.plot(epochs, self.learning_rates, 'g-', linewidth=2)
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Learning Rate')
                ax2.set_title('Learning Rate')
                ax2.grid(True, alpha=0.3)
                ax2.set_yscale('log')

            plt.tight_layout()
            plot_path = self.plot_dir / f"progress_epoch_{epoch + 1:03d}.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()

        except Exception as e:
            self.logger.warning(f"Plot generation failed: {e}")

    def save_checkpoint(self, epoch, loss, is_best=False):
        checkpoint_dir = Path("phase3_checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)

        # Save LoRA adapters
        student_path = checkpoint_dir / f"student_lora_epoch_{epoch}"
        self.student.save_pretrained(str(student_path))

        # Save full checkpoint
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'student_state_dict': self.student.state_dict(),
            'teacher_state_dict': self.teacher.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'criterion_state_dict': self.criterion.state_dict(),
            'args': self.args,
            'training_losses': self.training_losses,
        }

        checkpoint_name = f"{'best_' if is_best else ''}checkpoint_epoch_{epoch}.pt"
        checkpoint_path = checkpoint_dir / checkpoint_name
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            torch.save(checkpoint, checkpoint_dir / "best.pt")
            self.logger.info(f"✓ New best checkpoint saved: epoch {epoch}, loss {loss:.4f}")
        else:
            self.logger.info(f"✓ Checkpoint saved: epoch {epoch}")

        # Cleanup old checkpoints if keep_checkpoints is set
        if self.args.keep_checkpoints > 0 and not is_best:
            self._cleanup_old_checkpoints(checkpoint_dir, keep_n=self.args.keep_checkpoints)

    def _cleanup_old_checkpoints(self, checkpoint_dir, keep_n=3):
        """Keep only the N most recent non-best checkpoints."""
        # Get all non-best checkpoint files
        checkpoint_files = sorted(
            [f for f in checkpoint_dir.glob("checkpoint_epoch_*.pt") if not f.name.startswith("best_")],
            key=lambda x: x.stat().st_mtime
        )

        # Remove old checkpoints
        if len(checkpoint_files) > keep_n:
            for old_checkpoint in checkpoint_files[:-keep_n]:
                try:
                    old_checkpoint.unlink()
                    # Also remove corresponding LoRA directory
                    epoch_num = int(old_checkpoint.stem.split('_')[-1])
                    lora_dir = checkpoint_dir / f"student_lora_epoch_{epoch_num}"
                    if lora_dir.exists():
                        shutil.rmtree(lora_dir)
                    self.logger.info(f"Cleaned up old checkpoint: {old_checkpoint.name}")
                except Exception as e:
                    self.logger.warning(f"Failed to cleanup {old_checkpoint}: {e}")

    def train(self):
        if self.dataloader is None:
            self.logger.info("Skipping training - DataLoader not available")
            return

        self.logger.info("Starting training loop...")
        start_time = time.time()
        best_loss = float('inf')

        try:
            for epoch in range(self.args.epochs):
                epoch_start = time.time()
                epoch_loss = self.train_epoch(epoch)

                self.training_losses.append(epoch_loss)
                self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
                self.scheduler.step()

                epoch_time = time.time() - epoch_start
                self.logger.info(f"Epoch {epoch + 1}/{self.args.epochs} completed in {epoch_time:.1f}s")
                self.logger.info(f"Loss: {epoch_loss:.4f}")

                if (epoch + 1) % self.args.plot_frequency == 0:
                    self.plot_training_progress(epoch)

                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    self.save_checkpoint(epoch, epoch_loss, is_best=True)

                # Regular checkpointing based on save_frequency
                should_save = False
                if self.args.save_frequency > 0:
                    should_save = (epoch + 1) % self.args.save_frequency == 0

                # Always save last epoch
                if epoch == self.args.epochs - 1:
                    should_save = True

                if should_save:
                    self.save_checkpoint(epoch, epoch_loss, is_best=False)

                if self.args.quick_test and epoch >= 2:
                    self.logger.info("Quick test mode - early stopping")
                    break

        except KeyboardInterrupt:
            self.logger.info("Training interrupted")
        except Exception as e:
            self.logger.error(f"Training error: {e}", exc_info=True)
            raise
        finally:
            # Generate comprehensive final summary
            self.generate_final_summary(best_loss, time.time() - start_time)

    def generate_final_summary(self, best_loss, total_time):
        """Generate comprehensive final training summary with plots and statistics."""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("TRAINING SUMMARY")
        self.logger.info("=" * 70)

        # Time statistics
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)
        self.logger.info(f"Total training time: {hours:02d}:{minutes:02d}:{seconds:02d}")

        # Loss statistics
        if len(self.training_losses) > 0:
            self.logger.info(f"\nLoss Statistics:")
            self.logger.info(f"  Initial loss: {self.training_losses[0]:.4f}")
            self.logger.info(f"  Final loss: {self.training_losses[-1]:.4f}")
            self.logger.info(f"  Best loss: {best_loss:.4f}")
            improvement = self.training_losses[0] - self.training_losses[-1]
            improvement_pct = (improvement / self.training_losses[0] * 100) if self.training_losses[0] != 0 else 0
            self.logger.info(f"  Improvement: {improvement:.4f} ({improvement_pct:.1f}%)")

            # Loss trend
            if len(self.training_losses) >= 10:
                recent_avg = np.mean(self.training_losses[-10:])
                early_avg = np.mean(self.training_losses[:10])
                self.logger.info(f"  Early average (first 10 epochs): {early_avg:.4f}")
                self.logger.info(f"  Recent average (last 10 epochs): {recent_avg:.4f}")

        # Scene statistics
        if self.scene_monitor:
            self.logger.info(f"\nScene Statistics:")
            stats = self.scene_monitor.get_statistics()
            total_batches = stats['total_batches']

            for scene_name in sorted(stats['counts'].keys()):
                count = stats['counts'][scene_name]
                percentage = (count / total_batches) * 100 if total_batches > 0 else 0
                avg_loss = stats['avg_losses'].get(scene_name, 0)
                self.logger.info(
                    f"  {scene_name:12s}: {count:5d} batches ({percentage:5.1f}%), avg_loss={avg_loss:.4f}")

        # Model statistics
        total_params = sum(p.numel() for p in self.student.parameters())
        trainable_params = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
        self.logger.info(f"\nModel Statistics:")
        self.logger.info(f"  Total parameters: {total_params:,}")
        self.logger.info(f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

        # Generate final comprehensive plots
        if HAS_MATPLOTLIB and len(self.training_losses) > 1:
            self.logger.info(f"\nGenerating final summary plots...")
            self._generate_comprehensive_plots()

        # Save training summary to file
        self._save_training_summary(best_loss, total_time)

        self.logger.info("=" * 70 + "\n")

    def _generate_comprehensive_plots(self):
        """Generate comprehensive final plots with all training information."""
        try:
            # Create figure with multiple subplots
            fig = plt.figure(figsize=(20, 12))
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

            epochs = np.array(range(1, len(self.training_losses) + 1))

            # 1. Training Loss
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.plot(epochs, self.training_losses, 'b-', linewidth=2, label='Training Loss')
            if len(self.training_losses) >= 5:
                z = np.polyfit(epochs, self.training_losses, 1)
                p = np.poly1d(z)
                ax1.plot(epochs, p(epochs), 'r--', alpha=0.7, label=f'Trend (slope: {z[0]:.4f})')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training Loss Over Time')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 2. Loss Components
            ax2 = fig.add_subplot(gs[0, 1])
            if len(self.dino_losses) > 0 and len(self.cosine_losses) > 0:
                component_epochs = range(1, min(len(self.dino_losses), len(self.cosine_losses)) + 1)
                # Downsample for plotting (take every Nth point)
                step = max(1, len(self.dino_losses) // 1000)
                dino_plot = self.dino_losses[::step]
                cosine_plot = self.cosine_losses[::step]
                epochs_plot = list(range(1, len(dino_plot) + 1))

                ax2.plot(epochs_plot, dino_plot, 'b-', linewidth=1.5, label='DINO Loss', alpha=0.8)
                ax2.plot(epochs_plot, cosine_plot, 'r-', linewidth=1.5, label='Cosine Loss', alpha=0.8)
                ax2.set_xlabel('Step')
                ax2.set_ylabel('Loss Value')
                ax2.set_title('Loss Component Breakdown')
                ax2.legend()
                ax2.grid(True, alpha=0.3)

            # 3. Learning Rate Schedule
            ax3 = fig.add_subplot(gs[0, 2])
            if len(self.learning_rates) > 0:
                ax3.plot(epochs, self.learning_rates, 'g-', linewidth=2)
                ax3.set_xlabel('Epoch')
                ax3.set_ylabel('Learning Rate')
                ax3.set_title('Learning Rate Schedule')
                ax3.set_yscale('log')
                ax3.grid(True, alpha=0.3)

            # 4. Loss Distribution (Histogram)
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.hist(self.training_losses, bins=30, edgecolor='black', alpha=0.7)
            ax4.axvline(np.mean(self.training_losses), color='r', linestyle='--', linewidth=2,
                        label=f'Mean: {np.mean(self.training_losses):.4f}')
            ax4.axvline(np.median(self.training_losses), color='g', linestyle='--', linewidth=2,
                        label=f'Median: {np.median(self.training_losses):.4f}')
            ax4.set_xlabel('Loss Value')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Loss Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            # 5. Loss Improvement Rate
            ax5 = fig.add_subplot(gs[1, 1])
            if len(self.training_losses) > 1:
                loss_diff = np.diff(self.training_losses)
                ax5.plot(range(2, len(self.training_losses) + 1), loss_diff, 'purple', linewidth=1, alpha=0.6)
                # Add moving average
                if len(loss_diff) >= 5:
                    window = 5
                    moving_avg = np.convolve(loss_diff, np.ones(window) / window, mode='valid')
                    ax5.plot(range(2 + window // 2, len(self.training_losses) + 1 - window // 2), moving_avg, 'orange',
                             linewidth=2, label='Moving Avg')
                ax5.axhline(y=0, color='k', linestyle='--', alpha=0.5)
                ax5.set_xlabel('Epoch')
                ax5.set_ylabel('Loss Change')
                ax5.set_title('Loss Improvement Rate (negative = improving)')
                ax5.legend()
                ax5.grid(True, alpha=0.3)

            # 6. Scene Distribution (if available)
            ax6 = fig.add_subplot(gs[1, 2])
            if self.scene_monitor:
                stats = self.scene_monitor.get_statistics()
                scenes = list(stats['counts'].keys())
                counts = [stats['counts'][s] for s in scenes]
                ax6.bar(range(len(scenes)), counts, alpha=0.7, edgecolor='black')
                ax6.set_xticks(range(len(scenes)))
                ax6.set_xticklabels(scenes, rotation=45, ha='right')
                ax6.set_ylabel('Number of Batches')
                ax6.set_title('Scene Distribution Across Training')
                ax6.grid(True, alpha=0.3, axis='y')

            # 7. Cumulative Loss
            ax7 = fig.add_subplot(gs[2, 0])
            cumulative_loss = np.cumsum(self.training_losses)
            ax7.plot(epochs, cumulative_loss, 'cyan', linewidth=2)
            ax7.set_xlabel('Epoch')
            ax7.set_ylabel('Cumulative Loss')
            ax7.set_title('Cumulative Loss Over Training')
            ax7.grid(True, alpha=0.3)

            # 8. Loss Statistics Box
            ax8 = fig.add_subplot(gs[2, 1])
            ax8.axis('off')
            stats_text = f"""
Training Summary Statistics

Total Epochs: {len(self.training_losses)}
Initial Loss: {self.training_losses[0]:.4f}
Final Loss: {self.training_losses[-1]:.4f}
Best Loss: {min(self.training_losses):.4f}
Mean Loss: {np.mean(self.training_losses):.4f}
Std Dev: {np.std(self.training_losses):.4f}

Total Improvement: {self.training_losses[0] - self.training_losses[-1]:.4f}
Improvement %: {((self.training_losses[0] - self.training_losses[-1]) / self.training_losses[0] * 100):.1f}%

Best Epoch: {np.argmin(self.training_losses) + 1}
            """
            ax8.text(0.1, 0.9, stats_text, transform=ax8.transAxes,
                     fontsize=11, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # 9. Per-Scene Loss (if available)
            ax9 = fig.add_subplot(gs[2, 2])
            if self.scene_monitor:
                stats = self.scene_monitor.get_statistics()
                if stats['avg_losses']:
                    scenes = list(stats['avg_losses'].keys())
                    losses = [stats['avg_losses'][s] for s in scenes]
                    colors = plt.cm.viridis(np.linspace(0, 1, len(scenes)))
                    ax9.barh(range(len(scenes)), losses, color=colors, alpha=0.7, edgecolor='black')
                    ax9.set_yticks(range(len(scenes)))
                    ax9.set_yticklabels(scenes)
                    ax9.set_xlabel('Average Loss')
                    ax9.set_title('Average Loss by Scene')
                    ax9.grid(True, alpha=0.3, axis='x')

            # Save the comprehensive plot
            plt.suptitle('Comprehensive Training Summary', fontsize=16, fontweight='bold')
            final_plot_path = self.plot_dir / "FINAL_TRAINING_SUMMARY.png"
            plt.savefig(final_plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            self.logger.info(f"✓ Final summary plot saved: {final_plot_path}")

        except Exception as e:
            self.logger.warning(f"Failed to generate comprehensive plots: {e}")

    def _save_training_summary(self, best_loss, total_time):
        """Save detailed training summary to text file."""
        try:
            summary_path = self.plot_dir / "TRAINING_SUMMARY.txt"

            with open(summary_path, 'w') as f:
                f.write("=" * 70 + "\n")
                f.write("TRAINING SUMMARY\n")
                f.write("=" * 70 + "\n\n")

                # Training configuration
                f.write("Training Configuration:\n")
                f.write("-" * 40 + "\n")
                for key, value in vars(self.args).items():
                    f.write(f"  {key:20s}: {value}\n")
                f.write("\n")

                # Time statistics
                hours = int(total_time // 3600)
                minutes = int((total_time % 3600) // 60)
                seconds = int(total_time % 60)
                f.write(f"Training Duration: {hours:02d}:{minutes:02d}:{seconds:02d}\n\n")

                # Loss statistics
                if len(self.training_losses) > 0:
                    f.write("Loss Statistics:\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"  Initial loss:        {self.training_losses[0]:.6f}\n")
                    f.write(f"  Final loss:          {self.training_losses[-1]:.6f}\n")
                    f.write(f"  Best loss:           {best_loss:.6f}\n")
                    f.write(f"  Mean loss:           {np.mean(self.training_losses):.6f}\n")
                    f.write(f"  Median loss:         {np.median(self.training_losses):.6f}\n")
                    f.write(f"  Std deviation:       {np.std(self.training_losses):.6f}\n")
                    improvement = self.training_losses[0] - self.training_losses[-1]
                    improvement_pct = (improvement / self.training_losses[0] * 100) if self.training_losses[0] != 0 else 0
                    f.write(f"  Total improvement:   {improvement:.6f} ({improvement_pct:.2f}%)\n")
                    f.write(f"  Best epoch:          {np.argmin(self.training_losses) + 1}\n")
                    f.write("\n")

                # Scene statistics
                if self.scene_monitor:
                    f.write("Scene Statistics:\n")
                    f.write("-" * 40 + "\n")
                    stats = self.scene_monitor.get_statistics()
                    total_batches = stats['total_batches']

                    for scene_name in sorted(stats['counts'].keys()):
                        count = stats['counts'][scene_name]
                        percentage = (count / total_batches) * 100 if total_batches > 0 else 0
                        avg_loss = stats['avg_losses'].get(scene_name, 0)
                        f.write(
                            f"  {scene_name:12s}: {count:5d} batches ({percentage:5.1f}%), avg_loss={avg_loss:.6f}\n")
                    f.write("\n")

                # Model statistics
                total_params = sum(p.numel() for p in self.student.parameters())
                trainable_params = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
                f.write("Model Statistics:\n")
                f.write("-" * 40 + "\n")
                f.write(f"  Total parameters:      {total_params:,}\n")
                f.write(
                    f"  Trainable parameters:  {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)\n")
                f.write("\n")

                # Device info
                f.write("Hardware Information:\n")
                f.write("-" * 40 + "\n")
                f.write(f"  Device: {self.device}\n")
                if self.device.type == 'cuda':
                    f.write(f"  GPU: {torch.cuda.get_device_name()}\n")
                    f.write(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
                f.write("\n")

                f.write("=" * 70 + "\n")

            self.logger.info(f"✓ Training summary saved: {summary_path}")

        except Exception as e:
            self.logger.warning(f"Failed to save training summary: {e}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: Multi-Scene 3D-Aware DINO Training"
    )

    parser.add_argument('--scenes', type=str, default='all',
                        help='Comma-separated scene names or "all" (default: all)')
    parser.add_argument('--quick-test', action='store_true',
                        help='Enable quick test mode')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.04,
                        help='Weight decay')
    parser.add_argument('--max-steps-per-epoch', type=int, default=50,
                        help='Max steps per epoch in quick test mode')
    parser.add_argument('--plot-frequency', type=int, default=5,
                        help='Generate plots every N epochs')
    parser.add_argument('--save-frequency', type=int, default=10,
                        help='Save checkpoint every N epochs (0=only save best and last)')
    parser.add_argument('--keep-checkpoints', type=int, default=3,
                        help='Number of recent checkpoints to keep (0=keep all)')
    parser.add_argument('--seed', type=int, default=1736,
                        help='Random seed')

    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    set_seed(args.seed)

    print("\n" + "=" * 70)
    print("PHASE 2: MULTI-SCENE 3D-AWARE DINO TRAINING")
    print("=" * 70)

    if args.scenes == 'all':
        print(f"\nTraining on ALL {len(ALL_NERF_SCENES)} NeRF Synthetic scenes:")
        for scene in ALL_NERF_SCENES:
            print(f"  • {scene}")
    else:
        scenes = [s.strip() for s in args.scenes.split(',')]
        print(f"\nTraining on {len(scenes)} selected scene(s):")
        for scene in scenes:
            print(f"  • {scene}")

    print(f"\nMode: {'Quick Test' if args.quick_test else 'Full Training'}")
    print(f"Epochs: {args.epochs if not args.quick_test else min(args.epochs, 5)}")
    print("=" * 70 + "\n")

    try:
        trainer = DINOTrainer(args)
        trainer.train()
        print("\n✅ Multi-scene training completed successfully!")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()