"""Spatial descriptors and pairwise overlap metrics for selected MICrONS ROI masks.

Only finite, non-zero pixels are treated as ROI support. Coordinates are in
image pixels (row, column); these descriptors are geometric, not anatomical
or connectivity labels.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def mask_geometry(mask: Any) -> dict[str, Any]:
    """Describe the finite non-zero support of a 2-D ROI mask."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"ROI mask must be 2-D; got shape {array.shape}")
    numeric = np.asarray(array, dtype=np.float64)
    support = np.isfinite(numeric) & (numeric != 0)
    rows, cols = np.nonzero(support)
    count = int(rows.size)
    if count == 0:
        return {
            "support_pixels": 0,
            "bounding_box_row_col_exclusive": None,
            "centroid_row_col": None,
            "covariance_eigenvalues_pixels_squared": None,
            "major_axis_orientation_degrees_from_column_axis": None,
            "eccentricity": None,
        }

    coordinates = np.column_stack((rows, cols)).astype(np.float64)
    centroid = coordinates.mean(axis=0)
    if count >= 2:
        covariance = np.cov(coordinates, rowvar=False, ddof=0)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        major_index = int(np.argmax(eigenvalues))
        major = float(eigenvalues[major_index])
        minor = float(eigenvalues[1 - major_index])
        vector = eigenvectors[:, major_index]
        orientation = float(np.degrees(np.arctan2(vector[0], vector[1])))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - minor / major))) if major > 0 else 0.0
        eigenvalue_result = [float(eigenvalues[0]), float(eigenvalues[1])]
    else:
        orientation = None
        eccentricity = None
        eigenvalue_result = [0.0, 0.0]

    return {
        "support_pixels": count,
        "bounding_box_row_col_exclusive": [
            int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1
        ],
        "centroid_row_col": [float(centroid[0]), float(centroid[1])],
        "covariance_eigenvalues_pixels_squared": eigenvalue_result,
        "major_axis_orientation_degrees_from_column_axis": orientation,
        "eccentricity": eccentricity,
    }


def pairwise_mask_relationships(masks: dict[int, Any]) -> list[dict[str, Any]]:
    """Return pairwise support overlap and centroid distance for equal-sized masks."""
    supports: dict[int, np.ndarray] = {}
    geometries: dict[int, dict[str, Any]] = {}
    shape = None
    for mask_id, mask in masks.items():
        array = np.asarray(mask)
        if array.ndim != 2:
            raise ValueError(f"ROI mask {mask_id} must be 2-D")
        if shape is None:
            shape = array.shape
        elif array.shape != shape:
            raise ValueError("all selected ROI masks must have the same image shape")
        numeric = np.asarray(array, dtype=np.float64)
        supports[int(mask_id)] = np.isfinite(numeric) & (numeric != 0)
        geometries[int(mask_id)] = mask_geometry(array)

    results = []
    ids = sorted(supports)
    for index, first_id in enumerate(ids):
        for second_id in ids[index + 1:]:
            first = supports[first_id]
            second = supports[second_id]
            intersection = int(np.count_nonzero(first & second))
            union = int(np.count_nonzero(first | second))
            first_count = int(np.count_nonzero(first))
            second_count = int(np.count_nonzero(second))
            centroid_a = geometries[first_id]["centroid_row_col"]
            centroid_b = geometries[second_id]["centroid_row_col"]
            distance = None
            if centroid_a is not None and centroid_b is not None:
                distance = float(np.linalg.norm(np.asarray(centroid_a) - np.asarray(centroid_b)))
            results.append({
                "mask_id_a": first_id,
                "mask_id_b": second_id,
                "intersection_pixels": intersection,
                "union_pixels": union,
                "intersection_over_union": float(intersection / union) if union else 0.0,
                "fraction_a_overlapping_b": float(intersection / first_count) if first_count else 0.0,
                "fraction_b_overlapping_a": float(intersection / second_count) if second_count else 0.0,
                "centroid_distance_pixels": distance,
            })
    return results
