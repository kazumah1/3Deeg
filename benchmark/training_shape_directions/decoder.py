"""A compact output for paired, category-conditioned point-cloud predictions."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def correspond(clouds, reference_index):
    """Match point ranks by recursive median splits along the reference's widest axis."""
    count, points, _ = clouds.shape
    indices = np.broadcast_to(np.arange(points), (count, 1, points)).copy()
    while indices.shape[-1] > 1:
        reference = clouds[reference_index][indices[reference_index]]
        axes = reference.var(axis=1).argmax(axis=1)
        values = clouds[np.arange(count)[:, None, None], indices, axes[None, :, None]]
        order = np.lexsort((indices, values), axis=-1)
        indices = np.take_along_axis(indices, order, axis=-1).reshape(count, -1, indices.shape[-1] // 2)
    return clouds[np.arange(count)[:, None], indices.reshape(count, points)]


@dataclass
class TrainingShapeBasis:
    average: np.ndarray
    directions: np.ndarray

    @classmethod
    def fit(cls, training_clouds):
        """Use equally sampled, normalized training shapes from one known category."""
        clouds = np.asarray(training_clouds)
        if clouds.ndim != 3 or clouds.shape[2] != 3 or len(clouds) < 2:
            raise ValueError('Provide at least two clouds with the same number of 3D points.')
        points = clouds.shape[1]
        if points < 2 or points & (points - 1) or not np.isfinite(clouds).all():
            raise ValueError('Each cloud must have a power-of-two number of finite points.')
        trees = [cKDTree(cloud) for cloud in clouds]
        costs = np.zeros(len(clouds))
        for i, cloud in enumerate(clouds):
            for j in range(i):
                distance = (trees[j].query(cloud)[0]**2).mean() + (trees[i].query(clouds[j])[0]**2).mean()
                costs[i] += distance
                costs[j] += distance
        aligned = correspond(clouds, int(costs.argmin())).astype(float)
        average = aligned.mean(axis=0)
        _, spread, directions = np.linalg.svd((aligned - average).reshape(len(clouds), -1), full_matrices=False)
        return cls(average, directions[spread > spread[0] * 1e-8])

    def encode_pair(self, target_draws, sibling_draws):
        """Encode the EEG-driven difference, given two groups of fixed-noise predictions."""
        target = np.asarray(target_draws)
        sibling = np.asarray(sibling_draws)
        if target.shape != sibling.shape or target.ndim != 3 or target.shape[-1] != 3 or min(target.shape[:2]) == 0:
            raise ValueError('Expected matched arrays shaped (draws, points, 3).')
        if not np.isfinite(target).all() or not np.isfinite(sibling).all():
            raise ValueError('Predicted coordinates must be finite.')
        offset = np.zeros_like(self.average)
        for own, other in zip(target, sibling, strict=True):
            own_nearest = own[cKDTree(own).query(self.average)[1]].astype(float)
            other_nearest = other[cKDTree(other).query(self.average)[1]].astype(float)
            offset += own_nearest - other_nearest
        # The historical edit moves halfway toward a prediction and removes the siblings' mean move.
        return self.directions @ (offset / (4 * len(target))).ravel()

    def decode(self, coefficients):
        values = np.asarray(coefficients)
        if values.shape != (len(self.directions),) or not np.isfinite(values).all():
            raise ValueError('Supply one finite coefficient for each fitted direction.')
        return self.average + (values @ self.directions).reshape(self.average.shape)
