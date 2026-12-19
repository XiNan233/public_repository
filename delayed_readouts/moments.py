"""Online class moments for relative Mahalanobis novelty scores."""
from dataclasses import dataclass
import numpy as np

@dataclass(slots=True)
class Moments:
    labels: np.ndarray
    counts: np.ndarray
    means: np.ndarray
    within_scatter: np.ndarray
    shrinkage: float
    variance_floor: float

    @classmethod
    def empty(cls, dimensions, shrinkage, floor, *, class_capacity):
        if type(dimensions) is not int or dimensions <= 0 or type(class_capacity) is not int or class_capacity <= 0:
            raise ValueError('Positive dimensions and declared class capacity required')
        if not np.isfinite(shrinkage) or not np.isfinite(floor) or not 0 <= shrinkage <= 1 or not floor > 0:
            raise ValueError('Invalid fixed variance regularizer')
        return cls(np.full(class_capacity, -1, np.int64), np.zeros(class_capacity, np.int64),
                   np.zeros((class_capacity, dimensions), np.float64), np.zeros(dimensions, np.float64),
                   float(shrinkage), float(floor))

    def update(self, X, y):
        X, y = (np.asarray(X, np.float64), np.asarray(y, np.int64))
        if X.shape != (len(y), self.means.shape[1]) or not np.isfinite(X).all() or np.any(y < 0):
            raise ValueError('Invalid delivered training features/labels')
        unseen = set(y.tolist()) - set(self.labels[self.counts > 0].tolist())
        if len(unseen) > int(np.sum(self.counts == 0)):
            raise ValueError('More admitted classes than the declared protocol')
        for label in np.unique(y):
            positions = np.flatnonzero(self.labels == label)
            j = int(positions[0]) if len(positions) else int(np.flatnonzero(self.counts == 0)[0])
            batch = X[y == label]
            n, m = (int(self.counts[j]), len(batch))
            mean = batch.mean(axis=0)
            delta = mean - self.means[j]
            self.within_scatter += np.square(batch - mean).sum(axis=0) + np.square(delta) * (n * m / (n + m))
            self.means[j] += delta * (m / (n + m))
            self.counts[j], self.labels[j] = (n + m, label)

    def parameters(self):
        active = self.counts > 0
        counts, means = (self.counts[active], self.means[active])
        n = int(counts.sum())
        if not n:
            raise ValueError('No delivered training moments')
        background = (means * counts[:, None]).sum(axis=0) / n
        between = (np.square(means - background) * counts[:, None]).sum(axis=0)

        def regularize(scatter):
            return np.maximum((1 - self.shrinkage) * scatter / n + self.shrinkage, self.variance_floor)
        return (means, regularize(self.within_scatter), background, regularize(self.within_scatter + between))
