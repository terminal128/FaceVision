import numpy as np

SIZE = 100
DEFAULT_LIMIT = 3000


class Eigenfaces:
    def __init__(self, mean, basis, projections, labels):
        self.mean = mean
        self.basis = basis
        self.projections = projections
        self.labels = labels

    @classmethod
    def train(cls, samples, labels):
        if len(samples) < 2:
            return None

        matrix = np.array(samples, dtype=np.float32).reshape(len(samples), SIZE * SIZE)

        mean = matrix.mean(axis=0)
        centered = matrix - mean

        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        if singular[0] < 1e-4:
            return None

        energy = np.cumsum(singular**2)
        target = 0.95 * energy[-1]
        required = int(np.searchsorted(energy, target)) + 1
        k = min(required, 60, len(samples) - 1)
        basis = vt[:k].copy()

        projections = centered @ basis.T
        return cls(mean, basis, projections, np.array(labels))

    def compare(self, sample, limit):
        centered = sample.flatten().astype(np.float32) - self.mean
        features = centered @ self.basis.T

        distances = np.linalg.norm(self.projections - features, axis=1)
        best = int(np.argmin(distances))

        restored = features @ self.basis
        residual = float(np.linalg.norm(centered - restored))
        accepted = distances[best] <= limit and residual <= limit
        person = None
        if accepted:
            person = str(self.labels[best])
        return person, distances, residual
