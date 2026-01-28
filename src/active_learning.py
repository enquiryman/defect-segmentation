"""
Active Learning Module
Uncertainty sampling, diversity selection (k-Center/CORESET), and human labeling queue
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from datetime import datetime
import heapq
from collections import defaultdict


class SamplingStrategy(Enum):
    """Active learning sampling strategies"""
    UNCERTAINTY = "uncertainty"
    DIVERSITY = "diversity"
    HYBRID = "hybrid"
    RANDOM = "random"


@dataclass
class Sample:
    """Sample in the active learning pool"""
    sample_id: str
    image_path: str
    uncertainty: float = 0.0
    diversity_score: float = 0.0
    hybrid_score: float = 0.0
    embedding: Optional[np.ndarray] = None
    is_labeled: bool = False
    label_path: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    labeled_at: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class LabelingTask:
    """Task in the labeling queue"""
    task_id: str
    sample_id: str
    image_path: str
    uncertainty: float
    priority: int
    status: str = "pending"  # pending, in_progress, completed, skipped
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    assigned_to: Optional[str] = None
    completed_at: Optional[str] = None


class UncertaintySampler:
    """
    Uncertainty-based sampling for active learning
    Supports multiple uncertainty metrics
    """

    def __init__(self, method: str = "entropy"):
        """
        Args:
            method: Uncertainty estimation method
                - "entropy": Shannon entropy
                - "margin": Margin between top-2 predictions
                - "least_confidence": 1 - max probability
        """
        self.method = method

    def compute_uncertainty(
        self,
        probabilities: np.ndarray
    ) -> float:
        """
        Compute uncertainty from class probabilities

        Args:
            probabilities: Array of class probabilities (C,) or (H, W, C)

        Returns:
            Uncertainty score (higher = more uncertain)
        """
        if probabilities.ndim > 1:
            # Aggregate over spatial dimensions
            probabilities = probabilities.mean(axis=tuple(range(probabilities.ndim - 1)))

        if self.method == "entropy":
            # Shannon entropy
            entropy = -np.sum(probabilities * np.log(probabilities + 1e-10))
            return float(entropy)

        elif self.method == "margin":
            # Margin between top-2 predictions
            sorted_probs = np.sort(probabilities)[::-1]
            margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
            return float(1.0 - margin)

        elif self.method == "least_confidence":
            # 1 - maximum probability
            return float(1.0 - np.max(probabilities))

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def rank_samples(
        self,
        samples: List[Sample],
        top_k: int = 10
    ) -> List[Sample]:
        """
        Rank samples by uncertainty

        Args:
            samples: List of samples with uncertainty scores
            top_k: Number of top uncertain samples to return

        Returns:
            Top-k most uncertain samples
        """
        unlabeled = [s for s in samples if not s.is_labeled]
        sorted_samples = sorted(unlabeled, key=lambda x: x.uncertainty, reverse=True)
        return sorted_samples[:top_k]


class DiversitySampler:
    """
    Diversity-based sampling using k-Center (CORESET) algorithm
    Selects samples that maximize coverage of the feature space
    """

    def __init__(self, distance_metric: str = "euclidean"):
        """
        Args:
            distance_metric: Distance metric for diversity computation
        """
        self.distance_metric = distance_metric

    def compute_distance(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Compute distance between two embeddings"""
        if self.distance_metric == "euclidean":
            return float(np.linalg.norm(embedding1 - embedding2))
        elif self.distance_metric == "cosine":
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 == 0 or norm2 == 0:
                return 1.0
            return float(1.0 - np.dot(embedding1, embedding2) / (norm1 * norm2))
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def k_center_greedy(
        self,
        samples: List[Sample],
        labeled_samples: List[Sample],
        budget: int
    ) -> List[Sample]:
        """
        K-Center greedy algorithm for diversity sampling

        Args:
            samples: Unlabeled samples to select from
            labeled_samples: Already labeled samples (initial centers)
            budget: Number of samples to select

        Returns:
            Selected diverse samples
        """
        if not samples:
            return []

        # Filter samples with embeddings
        unlabeled = [s for s in samples if not s.is_labeled and s.embedding is not None]
        if not unlabeled:
            return []

        # Initialize centers with labeled samples
        if labeled_samples:
            centers = [s.embedding for s in labeled_samples if s.embedding is not None]
        else:
            # Start with random sample if no labeled data
            idx = np.random.randint(len(unlabeled))
            centers = [unlabeled[idx].embedding]
            unlabeled[idx].diversity_score = 0
            selected = [unlabeled.pop(idx)]
            budget -= 1

        selected = []

        for _ in range(budget):
            if not unlabeled:
                break

            # Compute minimum distance to any center for each sample
            min_distances = []
            for sample in unlabeled:
                min_dist = min(
                    self.compute_distance(sample.embedding, center)
                    for center in centers
                )
                sample.diversity_score = min_dist
                min_distances.append(min_dist)

            # Select sample with maximum minimum distance (farthest from centers)
            max_idx = np.argmax(min_distances)
            selected_sample = unlabeled.pop(max_idx)
            centers.append(selected_sample.embedding)
            selected.append(selected_sample)

        return selected

    def coreset_sampling(
        self,
        samples: List[Sample],
        labeled_samples: List[Sample],
        budget: int,
        lambda_param: float = 1.0
    ) -> List[Sample]:
        """
        CORESET algorithm with weighted sampling

        Args:
            samples: Unlabeled samples
            labeled_samples: Labeled samples
            budget: Number of samples to select
            lambda_param: Trade-off parameter

        Returns:
            Selected samples
        """
        # For simplicity, use k-center greedy
        # Full CORESET would include importance weighting
        return self.k_center_greedy(samples, labeled_samples, budget)


class HybridSampler:
    """
    Hybrid sampling combining uncertainty and diversity
    """

    def __init__(
        self,
        uncertainty_weight: float = 0.5,
        diversity_weight: float = 0.5,
        uncertainty_method: str = "entropy"
    ):
        self.uncertainty_weight = uncertainty_weight
        self.diversity_weight = diversity_weight
        self.uncertainty_sampler = UncertaintySampler(method=uncertainty_method)
        self.diversity_sampler = DiversitySampler()

    def compute_hybrid_score(self, sample: Sample) -> float:
        """Compute combined hybrid score"""
        # Normalize scores to [0, 1] range
        uncertainty_norm = min(sample.uncertainty, 1.0)
        diversity_norm = min(sample.diversity_score, 1.0)

        return (
            self.uncertainty_weight * uncertainty_norm +
            self.diversity_weight * diversity_norm
        )

    def select_samples(
        self,
        samples: List[Sample],
        labeled_samples: List[Sample],
        budget: int
    ) -> List[Sample]:
        """
        Select samples using hybrid strategy

        Args:
            samples: Pool of unlabeled samples
            labeled_samples: Already labeled samples
            budget: Number of samples to select

        Returns:
            Selected samples
        """
        unlabeled = [s for s in samples if not s.is_labeled]

        if not unlabeled:
            return []

        # First pass: compute uncertainty scores
        for sample in unlabeled:
            # Uncertainty should already be computed during prediction
            pass

        # Second pass: compute diversity scores using k-center
        diverse_samples = self.diversity_sampler.k_center_greedy(
            unlabeled, labeled_samples, len(unlabeled)
        )

        # Compute hybrid scores
        for sample in unlabeled:
            sample.hybrid_score = self.compute_hybrid_score(sample)

        # Select top samples by hybrid score
        sorted_samples = sorted(unlabeled, key=lambda x: x.hybrid_score, reverse=True)
        return sorted_samples[:budget]


class LabelingQueue:
    """
    Human labeling queue management
    Handles task creation, assignment, and completion
    """

    def __init__(self, queue_file: Optional[str] = None):
        self.tasks: Dict[str, LabelingTask] = {}
        self.queue_file = queue_file
        self._task_counter = 0

        if queue_file and Path(queue_file).exists():
            self.load(queue_file)

    def add_task(
        self,
        sample: Sample,
        priority: int = 0
    ) -> LabelingTask:
        """Add a sample to the labeling queue"""
        self._task_counter += 1
        task_id = f"task_{self._task_counter:06d}"

        task = LabelingTask(
            task_id=task_id,
            sample_id=sample.sample_id,
            image_path=sample.image_path,
            uncertainty=sample.uncertainty,
            priority=priority
        )

        self.tasks[task_id] = task
        return task

    def add_batch(
        self,
        samples: List[Sample],
        base_priority: int = 0
    ) -> List[LabelingTask]:
        """Add multiple samples to the queue"""
        tasks = []
        for i, sample in enumerate(samples):
            # Higher uncertainty = higher priority
            priority = base_priority + int(sample.uncertainty * 100)
            task = self.add_task(sample, priority)
            tasks.append(task)
        return tasks

    def get_next_task(self) -> Optional[LabelingTask]:
        """Get highest priority pending task"""
        pending = [t for t in self.tasks.values() if t.status == "pending"]
        if not pending:
            return None

        # Sort by priority (descending) and creation time
        pending.sort(key=lambda x: (-x.priority, x.created_at))
        task = pending[0]
        task.status = "in_progress"
        return task

    def complete_task(
        self,
        task_id: str,
        label_path: str,
        labeler: Optional[str] = None
    ) -> bool:
        """Mark task as completed"""
        if task_id not in self.tasks:
            return False

        task = self.tasks[task_id]
        task.status = "completed"
        task.completed_at = datetime.now().isoformat()
        task.assigned_to = labeler
        return True

    def skip_task(self, task_id: str, reason: str = "") -> bool:
        """Skip a task"""
        if task_id not in self.tasks:
            return False

        task = self.tasks[task_id]
        task.status = "skipped"
        return True

    def get_statistics(self) -> Dict[str, int]:
        """Get queue statistics"""
        stats = defaultdict(int)
        for task in self.tasks.values():
            stats[task.status] += 1
        stats['total'] = len(self.tasks)
        return dict(stats)

    def save(self, path: Optional[str] = None):
        """Save queue to file"""
        path = path or self.queue_file
        if not path:
            return

        data = {
            'counter': self._task_counter,
            'tasks': {
                tid: {
                    'task_id': t.task_id,
                    'sample_id': t.sample_id,
                    'image_path': t.image_path,
                    'uncertainty': t.uncertainty,
                    'priority': t.priority,
                    'status': t.status,
                    'created_at': t.created_at,
                    'assigned_to': t.assigned_to,
                    'completed_at': t.completed_at
                }
                for tid, t in self.tasks.items()
            }
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, path: str):
        """Load queue from file"""
        with open(path, 'r') as f:
            data = json.load(f)

        self._task_counter = data.get('counter', 0)
        self.tasks = {}

        for tid, t_data in data.get('tasks', {}).items():
            self.tasks[tid] = LabelingTask(**t_data)


class ActiveLearningLoop:
    """
    Main active learning loop coordinator
    Manages the cycle: predict -> select -> label -> retrain
    """

    def __init__(
        self,
        strategy: SamplingStrategy = SamplingStrategy.HYBRID,
        batch_size: int = 10,
        uncertainty_method: str = "entropy",
        uncertainty_weight: float = 0.5,
        diversity_weight: float = 0.5
    ):
        self.strategy = strategy
        self.batch_size = batch_size

        # Initialize samplers
        self.uncertainty_sampler = UncertaintySampler(method=uncertainty_method)
        self.diversity_sampler = DiversitySampler()
        self.hybrid_sampler = HybridSampler(
            uncertainty_weight=uncertainty_weight,
            diversity_weight=diversity_weight,
            uncertainty_method=uncertainty_method
        )

        # Sample pool
        self.samples: Dict[str, Sample] = {}
        self.labeling_queue = LabelingQueue()

        # Statistics
        self.iteration = 0
        self.history: List[Dict] = []

    def add_samples(self, samples: List[Sample]):
        """Add samples to the pool"""
        for sample in samples:
            self.samples[sample.sample_id] = sample

    def update_sample(
        self,
        sample_id: str,
        uncertainty: Optional[float] = None,
        embedding: Optional[np.ndarray] = None,
        is_labeled: bool = False,
        label_path: Optional[str] = None
    ):
        """Update sample information"""
        if sample_id not in self.samples:
            return

        sample = self.samples[sample_id]

        if uncertainty is not None:
            sample.uncertainty = uncertainty
        if embedding is not None:
            sample.embedding = embedding
        if is_labeled:
            sample.is_labeled = True
            sample.labeled_at = datetime.now().isoformat()
        if label_path:
            sample.label_path = label_path

    def select_batch(self) -> List[Sample]:
        """
        Select next batch of samples for labeling

        Returns:
            List of selected samples
        """
        unlabeled = [s for s in self.samples.values() if not s.is_labeled]
        labeled = [s for s in self.samples.values() if s.is_labeled]

        if not unlabeled:
            return []

        if self.strategy == SamplingStrategy.UNCERTAINTY:
            selected = self.uncertainty_sampler.rank_samples(unlabeled, self.batch_size)

        elif self.strategy == SamplingStrategy.DIVERSITY:
            selected = self.diversity_sampler.k_center_greedy(
                unlabeled, labeled, self.batch_size
            )

        elif self.strategy == SamplingStrategy.HYBRID:
            selected = self.hybrid_sampler.select_samples(
                unlabeled, labeled, self.batch_size
            )

        elif self.strategy == SamplingStrategy.RANDOM:
            indices = np.random.choice(
                len(unlabeled),
                min(self.batch_size, len(unlabeled)),
                replace=False
            )
            selected = [unlabeled[i] for i in indices]

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        return selected

    def create_labeling_batch(self) -> List[LabelingTask]:
        """Select samples and add to labeling queue"""
        selected = self.select_batch()
        tasks = self.labeling_queue.add_batch(selected, base_priority=self.iteration * 100)

        # Record iteration
        self.iteration += 1
        self.history.append({
            'iteration': self.iteration,
            'timestamp': datetime.now().isoformat(),
            'samples_selected': len(selected),
            'total_labeled': sum(1 for s in self.samples.values() if s.is_labeled),
            'total_unlabeled': sum(1 for s in self.samples.values() if not s.is_labeled)
        })

        return tasks

    def get_statistics(self) -> Dict:
        """Get active learning statistics"""
        total = len(self.samples)
        labeled = sum(1 for s in self.samples.values() if s.is_labeled)
        unlabeled = total - labeled

        avg_uncertainty = np.mean([
            s.uncertainty for s in self.samples.values()
            if not s.is_labeled and s.uncertainty > 0
        ]) if unlabeled > 0 else 0

        return {
            'iteration': self.iteration,
            'total_samples': total,
            'labeled_samples': labeled,
            'unlabeled_samples': unlabeled,
            'labeling_ratio': labeled / total if total > 0 else 0,
            'average_uncertainty': avg_uncertainty,
            'queue_stats': self.labeling_queue.get_statistics(),
            'strategy': self.strategy.value
        }

    def get_label_efficiency_curve(self) -> List[Tuple[int, float]]:
        """
        Get label efficiency data for plotting

        Returns:
            List of (num_labeled, performance_metric) tuples
        """
        # This would typically be computed during training
        # Placeholder for integration with training loop
        return [(h['total_labeled'], 0.0) for h in self.history]


# Test function
if __name__ == "__main__":
    print("Testing Active Learning Module...")

    # Create active learning loop
    al_loop = ActiveLearningLoop(
        strategy=SamplingStrategy.HYBRID,
        batch_size=5
    )

    # Add dummy samples
    samples = []
    for i in range(20):
        sample = Sample(
            sample_id=f"sample_{i:04d}",
            image_path=f"/data/images/img_{i:04d}.png",
            uncertainty=np.random.random(),
            embedding=np.random.randn(256)
        )
        samples.append(sample)

    al_loop.add_samples(samples)

    # Select first batch
    print("\n=== First Batch ===")
    tasks = al_loop.create_labeling_batch()
    for task in tasks:
        print(f"Task {task.task_id}: {task.sample_id} (uncertainty: {task.uncertainty:.3f})")

    # Simulate labeling
    for task in tasks[:3]:
        al_loop.labeling_queue.complete_task(task.task_id, f"/labels/{task.sample_id}.png")
        al_loop.update_sample(task.sample_id, is_labeled=True)

    # Get statistics
    print("\n=== Statistics ===")
    stats = al_loop.get_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nActive Learning module test completed!")
