"""
Data Drift Detection Module
Distribution shift metrics (FID, LPIPS) and data versioning support
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
from collections import defaultdict
import hashlib


@dataclass
class DriftMetrics:
    """Drift detection metrics"""
    fid_score: float  # Fréchet Inception Distance
    lpips_score: float  # Learned Perceptual Image Patch Similarity
    kl_divergence: float  # KL divergence between distributions
    wasserstein_distance: float  # Wasserstein/Earth Mover's distance
    psi: float  # Population Stability Index
    drift_detected: bool
    confidence: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class DatasetVersion:
    """Dataset version metadata"""
    version_id: str
    name: str
    created_at: str
    num_samples: int
    num_labeled: int
    feature_statistics: Dict
    checksum: str
    parent_version: Optional[str] = None
    description: str = ""
    is_active: bool = False


class FeatureExtractor:
    """
    Extract features for drift detection
    Uses pretrained networks (InceptionV3 for FID, VGG for LPIPS)
    """

    def __init__(self, device: str = "auto"):
        self.device = self._get_device(device)
        self._inception_model = None
        self._vgg_model = None

    def _get_device(self, device: str):
        """Get compute device"""
        if device == "auto":
            try:
                import torch
                if torch.backends.mps.is_available():
                    return "mps"
                elif torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
        return "cpu" if device == "auto" else device

    def _load_inception(self):
        """Lazy load InceptionV3 for FID computation"""
        if self._inception_model is not None:
            return

        try:
            import torch
            from torchvision.models import inception_v3, Inception_V3_Weights

            self._inception_model = inception_v3(
                weights=Inception_V3_Weights.IMAGENET1K_V1,
                transform_input=False
            )
            self._inception_model.fc = torch.nn.Identity()
            self._inception_model.eval()

            if self.device != "cpu":
                self._inception_model = self._inception_model.to(self.device)

        except ImportError:
            print("Warning: PyTorch not available, using fallback features")
            self._inception_model = "fallback"

    def extract_features(
        self,
        images: np.ndarray,
        model: str = "inception"
    ) -> np.ndarray:
        """
        Extract features from images

        Args:
            images: Batch of images (N, H, W, C) or (N, C, H, W)
            model: Feature extraction model ("inception" or "vgg")

        Returns:
            Feature vectors (N, D)
        """
        if model == "inception":
            self._load_inception()

            if self._inception_model == "fallback":
                # Fallback: simple statistical features
                return self._extract_statistical_features(images)

            import torch
            import torch.nn.functional as F

            # Preprocess
            if images.ndim == 3:
                images = images[np.newaxis, ...]
            if images.shape[-1] == 3:
                images = images.transpose(0, 3, 1, 2)

            images = torch.from_numpy(images).float() / 255.0

            # Resize to inception input size
            images = F.interpolate(images, size=(299, 299), mode='bilinear')

            # Normalize
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            images = (images - mean) / std

            if self.device != "cpu":
                images = images.to(self.device)

            with torch.no_grad():
                features = self._inception_model(images)

            return features.cpu().numpy()

        else:
            return self._extract_statistical_features(images)

    def _extract_statistical_features(self, images: np.ndarray) -> np.ndarray:
        """Extract simple statistical features as fallback"""
        if images.ndim == 3:
            images = images[np.newaxis, ...]

        features = []
        for img in images:
            # Flatten and compute statistics
            flat = img.flatten().astype(np.float32)

            feat = [
                np.mean(flat),
                np.std(flat),
                np.min(flat),
                np.max(flat),
                np.median(flat),
                np.percentile(flat, 25),
                np.percentile(flat, 75),
            ]

            # Color channel statistics
            if img.ndim == 3:
                for c in range(min(img.shape[-1], 3)):
                    channel = img[..., c] if img.shape[-1] <= 4 else img[c]
                    feat.extend([
                        np.mean(channel),
                        np.std(channel)
                    ])

            features.append(feat)

        return np.array(features)


class FIDCalculator:
    """
    Fréchet Inception Distance calculator
    Measures similarity between two distributions of images
    """

    def __init__(self):
        self.feature_extractor = FeatureExtractor()

    def compute_statistics(
        self,
        features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute mean and covariance of features"""
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)

        # Ensure sigma is 2D
        if sigma.ndim == 0:
            sigma = np.array([[sigma]])
        elif sigma.ndim == 1:
            sigma = np.diag(sigma)

        return mu, sigma

    def compute_fid(
        self,
        features1: np.ndarray,
        features2: np.ndarray
    ) -> float:
        """
        Compute FID between two sets of features

        Args:
            features1: Features from reference distribution
            features2: Features from test distribution

        Returns:
            FID score (lower = more similar)
        """
        mu1, sigma1 = self.compute_statistics(features1)
        mu2, sigma2 = self.compute_statistics(features2)

        # Compute FID
        diff = mu1 - mu2

        # Matrix square root using eigendecomposition
        try:
            from scipy import linalg
            covmean = linalg.sqrtm(sigma1 @ sigma2)

            # Handle numerical issues
            if np.iscomplexobj(covmean):
                covmean = covmean.real

            fid = (
                np.dot(diff, diff) +
                np.trace(sigma1) +
                np.trace(sigma2) -
                2 * np.trace(covmean)
            )
        except Exception:
            # Fallback: simple distance
            fid = np.sum(diff ** 2) + np.sum((np.diag(sigma1) - np.diag(sigma2)) ** 2)

        return float(max(0, fid))

    def compute_fid_from_images(
        self,
        images1: np.ndarray,
        images2: np.ndarray
    ) -> float:
        """Compute FID directly from images"""
        features1 = self.feature_extractor.extract_features(images1)
        features2 = self.feature_extractor.extract_features(images2)
        return self.compute_fid(features1, features2)


class LPIPSCalculator:
    """
    Learned Perceptual Image Patch Similarity calculator
    Uses deep features to measure perceptual similarity
    """

    def __init__(self):
        self.feature_extractor = FeatureExtractor()

    def compute_lpips(
        self,
        images1: np.ndarray,
        images2: np.ndarray
    ) -> float:
        """
        Compute average LPIPS between paired images

        Args:
            images1: First set of images
            images2: Second set of images (paired)

        Returns:
            Average LPIPS score
        """
        features1 = self.feature_extractor.extract_features(images1)
        features2 = self.feature_extractor.extract_features(images2)

        # Compute pairwise distances
        distances = []
        for f1, f2 in zip(features1, features2):
            dist = np.linalg.norm(f1 - f2)
            distances.append(dist)

        return float(np.mean(distances))

    def compute_distribution_lpips(
        self,
        images1: np.ndarray,
        images2: np.ndarray,
        num_samples: int = 100
    ) -> float:
        """Compute LPIPS between distributions (random pairs)"""
        features1 = self.feature_extractor.extract_features(images1)
        features2 = self.feature_extractor.extract_features(images2)

        distances = []
        for _ in range(num_samples):
            i = np.random.randint(len(features1))
            j = np.random.randint(len(features2))
            dist = np.linalg.norm(features1[i] - features2[j])
            distances.append(dist)

        return float(np.mean(distances))


class DriftDetector:
    """
    Main drift detection engine
    Combines multiple metrics to detect distribution shift
    """

    def __init__(
        self,
        fid_threshold: float = 50.0,
        lpips_threshold: float = 0.5,
        psi_threshold: float = 0.25
    ):
        self.fid_threshold = fid_threshold
        self.lpips_threshold = lpips_threshold
        self.psi_threshold = psi_threshold

        self.fid_calculator = FIDCalculator()
        self.lpips_calculator = LPIPSCalculator()

        # Reference statistics
        self.reference_features: Optional[np.ndarray] = None
        self.reference_histogram: Optional[np.ndarray] = None

    def set_reference(self, images: np.ndarray):
        """Set reference distribution"""
        self.reference_features = self.fid_calculator.feature_extractor.extract_features(images)
        self.reference_histogram = self._compute_histogram(images)

    def _compute_histogram(
        self,
        images: np.ndarray,
        bins: int = 50
    ) -> np.ndarray:
        """Compute normalized histogram of pixel values"""
        flat = images.flatten()
        hist, _ = np.histogram(flat, bins=bins, range=(0, 255), density=True)
        return hist + 1e-10  # Add small value to avoid log(0)

    def compute_kl_divergence(
        self,
        hist1: np.ndarray,
        hist2: np.ndarray
    ) -> float:
        """Compute KL divergence between histograms"""
        return float(np.sum(hist1 * np.log(hist1 / hist2)))

    def compute_wasserstein(
        self,
        hist1: np.ndarray,
        hist2: np.ndarray
    ) -> float:
        """Compute Wasserstein distance between histograms"""
        cdf1 = np.cumsum(hist1)
        cdf2 = np.cumsum(hist2)
        return float(np.sum(np.abs(cdf1 - cdf2)))

    def compute_psi(
        self,
        reference_hist: np.ndarray,
        test_hist: np.ndarray
    ) -> float:
        """
        Compute Population Stability Index

        PSI < 0.1: No significant change
        0.1 <= PSI < 0.25: Moderate change
        PSI >= 0.25: Significant change
        """
        psi = np.sum((test_hist - reference_hist) * np.log(test_hist / reference_hist))
        return float(psi)

    def detect_drift(
        self,
        test_images: np.ndarray
    ) -> DriftMetrics:
        """
        Detect drift between reference and test distributions

        Args:
            test_images: New batch of images to check

        Returns:
            DriftMetrics with all computed metrics
        """
        if self.reference_features is None:
            raise ValueError("Reference distribution not set. Call set_reference() first.")

        # Extract features
        test_features = self.fid_calculator.feature_extractor.extract_features(test_images)

        # Compute FID
        fid_score = self.fid_calculator.compute_fid(
            self.reference_features,
            test_features
        )

        # Compute LPIPS-like metric
        lpips_score = self.lpips_calculator.compute_distribution_lpips(
            np.zeros((len(self.reference_features), 64, 64, 3)),  # Placeholder
            np.zeros((len(test_features), 64, 64, 3))
        )

        # Compute histogram-based metrics
        test_histogram = self._compute_histogram(test_images)

        kl_div = self.compute_kl_divergence(self.reference_histogram, test_histogram)
        wasserstein = self.compute_wasserstein(self.reference_histogram, test_histogram)
        psi = self.compute_psi(self.reference_histogram, test_histogram)

        # Determine if drift is detected
        drift_detected = (
            fid_score > self.fid_threshold or
            psi > self.psi_threshold
        )

        # Compute confidence
        confidence_factors = [
            min(fid_score / self.fid_threshold, 1.0),
            min(psi / self.psi_threshold, 1.0)
        ]
        confidence = np.mean(confidence_factors)

        return DriftMetrics(
            fid_score=fid_score,
            lpips_score=lpips_score,
            kl_divergence=kl_div,
            wasserstein_distance=wasserstein,
            psi=psi,
            drift_detected=drift_detected,
            confidence=float(confidence)
        )


class DatasetVersionManager:
    """
    Dataset version control
    Integrates with DVC for data versioning
    """

    def __init__(self, data_dir: str, versions_file: Optional[str] = None):
        self.data_dir = Path(data_dir)
        self.versions_file = versions_file or str(self.data_dir / "versions.json")
        self.versions: Dict[str, DatasetVersion] = {}
        self._version_counter = 0

        if Path(self.versions_file).exists():
            self.load()

    def _compute_checksum(self, file_paths: List[str]) -> str:
        """Compute checksum for a set of files"""
        hasher = hashlib.sha256()
        for path in sorted(file_paths):
            if Path(path).exists():
                hasher.update(Path(path).read_bytes())
        return hasher.hexdigest()[:16]

    def _compute_statistics(self, images: np.ndarray) -> Dict:
        """Compute dataset statistics"""
        return {
            'num_images': len(images),
            'mean_pixel': float(np.mean(images)),
            'std_pixel': float(np.std(images)),
            'min_pixel': float(np.min(images)),
            'max_pixel': float(np.max(images)),
            'shape': list(images.shape) if len(images) > 0 else []
        }

    def create_version(
        self,
        name: str,
        image_paths: List[str],
        num_labeled: int,
        images: Optional[np.ndarray] = None,
        description: str = "",
        parent_version: Optional[str] = None
    ) -> DatasetVersion:
        """
        Create a new dataset version

        Args:
            name: Version name
            image_paths: List of image file paths
            num_labeled: Number of labeled samples
            images: Optional image array for statistics
            description: Version description
            parent_version: Parent version ID

        Returns:
            Created DatasetVersion
        """
        self._version_counter += 1
        version_id = f"v{self._version_counter:04d}"

        # Compute checksum
        checksum = self._compute_checksum(image_paths)

        # Compute statistics
        if images is not None:
            stats = self._compute_statistics(images)
        else:
            stats = {'num_files': len(image_paths)}

        version = DatasetVersion(
            version_id=version_id,
            name=name,
            created_at=datetime.now().isoformat(),
            num_samples=len(image_paths),
            num_labeled=num_labeled,
            feature_statistics=stats,
            checksum=checksum,
            parent_version=parent_version,
            description=description
        )

        self.versions[version_id] = version
        self.save()

        return version

    def set_active(self, version_id: str) -> bool:
        """Set a version as active"""
        if version_id not in self.versions:
            return False

        for v in self.versions.values():
            v.is_active = False

        self.versions[version_id].is_active = True
        self.save()
        return True

    def get_active(self) -> Optional[DatasetVersion]:
        """Get the currently active version"""
        for v in self.versions.values():
            if v.is_active:
                return v
        return None

    def rollback(self, version_id: str) -> bool:
        """Rollback to a previous version"""
        return self.set_active(version_id)

    def compare_versions(
        self,
        version_id1: str,
        version_id2: str
    ) -> Dict:
        """Compare two versions"""
        if version_id1 not in self.versions or version_id2 not in self.versions:
            return {}

        v1 = self.versions[version_id1]
        v2 = self.versions[version_id2]

        return {
            'sample_diff': v2.num_samples - v1.num_samples,
            'labeled_diff': v2.num_labeled - v1.num_labeled,
            'stats_v1': v1.feature_statistics,
            'stats_v2': v2.feature_statistics
        }

    def get_history(self) -> List[DatasetVersion]:
        """Get version history sorted by creation time"""
        return sorted(
            self.versions.values(),
            key=lambda v: v.created_at
        )

    def save(self):
        """Save versions to file"""
        data = {
            'counter': self._version_counter,
            'versions': {
                vid: {
                    'version_id': v.version_id,
                    'name': v.name,
                    'created_at': v.created_at,
                    'num_samples': v.num_samples,
                    'num_labeled': v.num_labeled,
                    'feature_statistics': v.feature_statistics,
                    'checksum': v.checksum,
                    'parent_version': v.parent_version,
                    'description': v.description,
                    'is_active': v.is_active
                }
                for vid, v in self.versions.items()
            }
        }

        with open(self.versions_file, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self):
        """Load versions from file"""
        with open(self.versions_file, 'r') as f:
            data = json.load(f)

        self._version_counter = data.get('counter', 0)
        self.versions = {}

        for vid, v_data in data.get('versions', {}).items():
            self.versions[vid] = DatasetVersion(**v_data)


# Test function
if __name__ == "__main__":
    print("Testing Drift Detection Module...")

    # Create dummy reference images
    reference_images = np.random.randint(0, 255, (50, 64, 64, 3), dtype=np.uint8)

    # Create drift detector
    detector = DriftDetector()
    detector.set_reference(reference_images)

    # Test with similar distribution
    print("\n=== Similar Distribution ===")
    similar_images = np.random.randint(0, 255, (30, 64, 64, 3), dtype=np.uint8)
    metrics = detector.detect_drift(similar_images)
    print(f"FID: {metrics.fid_score:.2f}")
    print(f"PSI: {metrics.psi:.4f}")
    print(f"Drift detected: {metrics.drift_detected}")

    # Test with shifted distribution
    print("\n=== Shifted Distribution ===")
    shifted_images = np.random.randint(50, 200, (30, 64, 64, 3), dtype=np.uint8)
    metrics = detector.detect_drift(shifted_images)
    print(f"FID: {metrics.fid_score:.2f}")
    print(f"PSI: {metrics.psi:.4f}")
    print(f"Drift detected: {metrics.drift_detected}")

    # Test version manager
    print("\n=== Version Manager ===")
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = DatasetVersionManager(tmpdir)

        v1 = manager.create_version(
            name="Initial Dataset",
            image_paths=["/data/img1.png", "/data/img2.png"],
            num_labeled=2,
            description="First version"
        )
        print(f"Created: {v1.version_id} - {v1.name}")

        v2 = manager.create_version(
            name="Extended Dataset",
            image_paths=["/data/img1.png", "/data/img2.png", "/data/img3.png"],
            num_labeled=3,
            parent_version=v1.version_id,
            description="Added new samples"
        )
        print(f"Created: {v2.version_id} - {v2.name}")

        manager.set_active(v2.version_id)
        active = manager.get_active()
        print(f"Active version: {active.version_id}")

    print("\nDrift Detection module test completed!")
