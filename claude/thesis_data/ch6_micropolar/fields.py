"""
fields.py - particle fields at chosen points for the figures of this directory: a quadratic moving-least-squares fit
of the particles around every point (the weights (1 - s)^4 (4 s + 1) of the validation tools), its values and
its gradients. Two and three dimensions.
"""
import numpy as np


def fit(positions: np.ndarray, values: np.ndarray, points: np.ndarray, radius: float, neighbours: int = 64,
        chunk: int = 20000) -> tuple:
    """(values at the points (n, fields), gradients (n, fields, dimension)): at every point the weighted quadratic
    least-squares fit of the nearest `neighbours` particles within `radius`. positions (N, D), values (N, fields),
    points (n, D), D = 2 or 3."""
    from scipy.spatial import cKDTree
    positions = np.asarray(positions, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    dimension = positions.shape[1]
    tree = cKDTree(positions)
    fitted = np.empty((points.shape[0], values.shape[1]))
    gradients = np.empty((points.shape[0], values.shape[1], dimension))
    for start in range(0, points.shape[0], chunk):
        part = points[start:start + chunk]
        distance, index = tree.query(part, k=neighbours, distance_upper_bound=radius)
        inside = np.isfinite(distance)
        index = np.where(inside, index, 0)
        offset = (positions[index] - part[:, None, :]) / radius
        scaled = np.where(inside, distance / radius, 1.0)
        weight = np.where(inside, (1.0 - scaled) ** 4 * (4.0 * scaled + 1.0), 0.0)
        columns = [np.ones_like(scaled)] + [offset[..., axis] for axis in range(dimension)]
        columns += [offset[..., first] * offset[..., second] for first in range(dimension)
                    for second in range(first, dimension)]
        basis = np.stack(columns, axis=-1)
        normal = np.einsum("pka,pk,pkb->pab", basis, weight, basis)
        right = np.einsum("pka,pk,pkf->paf", basis, weight, values[index])
        # a point with too few particles around it (outside the fluid) gets a regularised system and NaN values
        count = inside.sum(axis=1)
        poor = count < basis.shape[-1] + 2
        normal[poor] = np.eye(basis.shape[-1])
        coefficients = np.linalg.solve(normal, right)
        coefficients[poor] = np.nan
        fitted[start:start + chunk] = coefficients[:, 0, :]
        for axis in range(dimension):
            gradients[start:start + chunk, :, axis] = coefficients[:, 1 + axis, :] / radius
    return fitted, gradients
