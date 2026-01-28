"""
Segmentation Module
Teacher-Student semi-supervised segmentation with DeepLabV3+ and SegFormer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import cv2
from pathlib import Path


@dataclass
class SegmentationResult:
    """Segmentation prediction result"""
    mask: np.ndarray
    confidence: np.ndarray
    uncertainty: float
    class_predictions: Dict[int, float]


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ architecture for semantic segmentation
    Uses ResNet backbone with ASPP and decoder
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "resnet50",
        pretrained: bool = True,
        output_stride: int = 16
    ):
        super().__init__()
        self.num_classes = num_classes

        # Encoder (backbone)
        if backbone == "resnet50":
            from torchvision.models import resnet50, ResNet50_Weights
            weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = resnet50(weights=weights)

            self.layer0 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool
            )
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4

            low_level_channels = 256
            high_level_channels = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # ASPP module
        self.aspp = ASPP(high_level_channels, 256, output_stride)

        # Decoder
        self.decoder = Decoder(low_level_channels, 256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x = self.layer0(x)
        low_level_feat = self.layer1(x)
        x = self.layer2(low_level_feat)
        x = self.layer3(x)
        x = self.layer4(x)

        # ASPP
        x = self.aspp(x)

        # Decoder
        x = self.decoder(x, low_level_feat)

        return x


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""

    def __init__(self, in_channels: int, out_channels: int, output_stride: int = 16):
        super().__init__()

        if output_stride == 16:
            dilations = [1, 6, 12, 18]
        elif output_stride == 8:
            dilations = [1, 12, 24, 36]
        else:
            raise ValueError(f"Unsupported output stride: {output_stride}")

        self.aspp1 = self._make_aspp_block(in_channels, out_channels, 1, dilations[0])
        self.aspp2 = self._make_aspp_block(in_channels, out_channels, 3, dilations[1])
        self.aspp3 = self._make_aspp_block(in_channels, out_channels, 3, dilations[2])
        self.aspp4 = self._make_aspp_block(in_channels, out_channels, 3, dilations[3])

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv1 = nn.Conv2d(out_channels * 5, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)

    def _make_aspp_block(
        self, in_channels: int, out_channels: int,
        kernel_size: int, dilation: int
    ) -> nn.Sequential:
        padding = 0 if kernel_size == 1 else dilation
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x4.size()[2:], mode='bilinear', align_corners=True)

        x = torch.cat((x1, x2, x3, x4, x5), dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return self.dropout(x)


class Decoder(nn.Module):
    """DeepLabV3+ decoder"""

    def __init__(self, low_level_channels: int, encoder_channels: int, num_classes: int):
        super().__init__()

        self.conv1 = nn.Conv2d(low_level_channels, 48, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU(inplace=True)

        self.last_conv = nn.Sequential(
            nn.Conv2d(encoder_channels + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, x: torch.Tensor, low_level_feat: torch.Tensor) -> torch.Tensor:
        low_level_feat = self.conv1(low_level_feat)
        low_level_feat = self.bn1(low_level_feat)
        low_level_feat = self.relu(low_level_feat)

        x = F.interpolate(x, size=low_level_feat.size()[2:],
                         mode='bilinear', align_corners=True)
        x = torch.cat((x, low_level_feat), dim=1)
        x = self.last_conv(x)

        return x


class TeacherStudentTrainer:
    """
    Teacher-Student semi-supervised learning framework
    Uses consistency regularization and pseudo-labeling
    """

    def __init__(
        self,
        num_classes: int = 2,
        device: str = "auto",
        ema_decay: float = 0.999,
        confidence_threshold: float = 0.95
    ):
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.num_classes = num_classes
        self.ema_decay = ema_decay
        self.confidence_threshold = confidence_threshold

        # Initialize teacher and student models
        self.student = DeepLabV3Plus(num_classes=num_classes).to(self.device)
        self.teacher = DeepLabV3Plus(num_classes=num_classes).to(self.device)

        # Copy student weights to teacher
        self._update_teacher(decay=0)

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Loss functions
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.consistency_criterion = nn.MSELoss()

    def _update_teacher(self, decay: Optional[float] = None):
        """Update teacher model with EMA of student weights"""
        if decay is None:
            decay = self.ema_decay

        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher.parameters(),
                self.student.parameters()
            ):
                teacher_param.data = (
                    decay * teacher_param.data +
                    (1 - decay) * student_param.data
                )

    def train_step(
        self,
        labeled_images: torch.Tensor,
        labeled_masks: torch.Tensor,
        unlabeled_images: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        consistency_weight: float = 1.0
    ) -> Dict[str, float]:
        """
        Single training step with labeled and unlabeled data

        Args:
            labeled_images: Batch of labeled images
            labeled_masks: Ground truth masks
            unlabeled_images: Batch of unlabeled images
            optimizer: Model optimizer
            consistency_weight: Weight for consistency loss

        Returns:
            Dictionary with loss values
        """
        self.student.train()
        self.teacher.eval()

        labeled_images = labeled_images.to(self.device)
        labeled_masks = labeled_masks.to(self.device)
        unlabeled_images = unlabeled_images.to(self.device)

        # Supervised loss on labeled data
        student_labeled_out = self.student(labeled_images)
        student_labeled_out = F.interpolate(
            student_labeled_out,
            size=labeled_masks.shape[1:],
            mode='bilinear',
            align_corners=True
        )
        supervised_loss = self.criterion(student_labeled_out, labeled_masks)

        # Generate pseudo-labels from teacher
        with torch.no_grad():
            teacher_out = self.teacher(unlabeled_images)
            teacher_probs = F.softmax(teacher_out, dim=1)
            max_probs, pseudo_labels = torch.max(teacher_probs, dim=1)

            # Mask low-confidence predictions
            confidence_mask = max_probs > self.confidence_threshold

        # Consistency loss on unlabeled data
        student_unlabeled_out = self.student(unlabeled_images)
        student_unlabeled_out = F.interpolate(
            student_unlabeled_out,
            size=pseudo_labels.shape[1:],
            mode='bilinear',
            align_corners=True
        )

        if confidence_mask.sum() > 0:
            consistency_loss = F.cross_entropy(
                student_unlabeled_out,
                pseudo_labels,
                reduction='none'
            )
            consistency_loss = (consistency_loss * confidence_mask.float()).mean()
        else:
            consistency_loss = torch.tensor(0.0).to(self.device)

        # Total loss
        total_loss = supervised_loss + consistency_weight * consistency_loss

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Update teacher with EMA
        self._update_teacher()

        return {
            'total_loss': total_loss.item(),
            'supervised_loss': supervised_loss.item(),
            'consistency_loss': consistency_loss.item(),
            'pseudo_label_ratio': confidence_mask.float().mean().item()
        }

    def predict(
        self,
        image: np.ndarray,
        use_teacher: bool = True
    ) -> SegmentationResult:
        """
        Predict segmentation mask

        Args:
            image: Input image (H, W, C) or (C, H, W)
            use_teacher: Use teacher model for inference

        Returns:
            SegmentationResult with mask and uncertainty
        """
        model = self.teacher if use_teacher else self.student
        model.eval()

        # Preprocess
        if image.ndim == 3 and image.shape[2] == 3:
            image = image.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        image_tensor = image_tensor / 255.0
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            output = model(image_tensor)
            probs = F.softmax(output, dim=1)

            # Uncertainty estimation (entropy)
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            uncertainty = entropy.mean().item()

            # Get predictions
            confidence, prediction = torch.max(probs, dim=1)

        mask = prediction.squeeze().cpu().numpy()
        confidence_map = confidence.squeeze().cpu().numpy()

        # Class predictions (percentage of each class)
        unique, counts = np.unique(mask, return_counts=True)
        total_pixels = mask.size
        class_predictions = {
            int(cls): float(count / total_pixels)
            for cls, count in zip(unique, counts)
        }

        return SegmentationResult(
            mask=mask.astype(np.uint8),
            confidence=confidence_map,
            uncertainty=uncertainty,
            class_predictions=class_predictions
        )

    def compute_metrics(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray
    ) -> Dict[str, float]:
        """Compute segmentation metrics"""
        metrics = {}

        # IoU per class
        ious = []
        for cls in range(self.num_classes):
            pred_cls = pred_mask == cls
            gt_cls = gt_mask == cls

            intersection = np.logical_and(pred_cls, gt_cls).sum()
            union = np.logical_or(pred_cls, gt_cls).sum()

            if union > 0:
                iou = intersection / union
                ious.append(iou)
                metrics[f'iou_class_{cls}'] = iou

        # Mean IoU
        metrics['mIoU'] = np.mean(ious) if ious else 0.0

        # Dice coefficient
        dices = []
        for cls in range(self.num_classes):
            pred_cls = pred_mask == cls
            gt_cls = gt_mask == cls

            intersection = np.logical_and(pred_cls, gt_cls).sum()
            total = pred_cls.sum() + gt_cls.sum()

            if total > 0:
                dice = 2 * intersection / total
                dices.append(dice)
                metrics[f'dice_class_{cls}'] = dice

        metrics['mean_dice'] = np.mean(dices) if dices else 0.0

        # Pixel accuracy
        correct = (pred_mask == gt_mask).sum()
        total = pred_mask.size
        metrics['pixel_accuracy'] = correct / total

        return metrics

    def save(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'student_state_dict': self.student.state_dict(),
            'teacher_state_dict': self.teacher.state_dict(),
            'num_classes': self.num_classes,
            'ema_decay': self.ema_decay,
            'confidence_threshold': self.confidence_threshold
        }, path)

    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.student.load_state_dict(checkpoint['student_state_dict'])
        self.teacher.load_state_dict(checkpoint['teacher_state_dict'])


class DefectDataset(Dataset):
    """Dataset for defect segmentation"""

    def __init__(
        self,
        image_dir: str,
        mask_dir: Optional[str] = None,
        transform=None,
        image_size: Tuple[int, int] = (512, 512)
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.transform = transform
        self.image_size = image_size

        # Find all images
        self.image_paths = sorted(list(self.image_dir.glob("*.png")) +
                                  list(self.image_dir.glob("*.jpg")))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.image_size)

        # Load mask if available
        mask = None
        if self.mask_dir:
            mask_path = self.mask_dir / image_path.name
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)

        # Apply transforms
        if self.transform:
            if mask is not None:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']
            else:
                transformed = self.transform(image=image)
                image = transformed['image']

        # Convert to tensor
        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0

        result = {'image': image, 'path': str(image_path)}

        if mask is not None:
            result['mask'] = torch.from_numpy(mask).long()

        return result


# Test function
if __name__ == "__main__":
    print("Testing Segmentation Module...")

    # Create trainer
    trainer = TeacherStudentTrainer(num_classes=2)
    print(f"Device: {trainer.device}")

    # Create dummy data
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

    # Test prediction
    result = trainer.predict(dummy_image)
    print(f"Mask shape: {result.mask.shape}")
    print(f"Uncertainty: {result.uncertainty:.4f}")
    print(f"Class predictions: {result.class_predictions}")

    # Test metrics
    dummy_gt = np.random.randint(0, 2, (512, 512), dtype=np.uint8)
    metrics = trainer.compute_metrics(result.mask, dummy_gt)
    print(f"Metrics: {metrics}")

    print("\nSegmentation module test completed!")
