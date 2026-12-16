"""Functions copied from notebooks 01, 02 and 04, plus the line filter from 03."""

import cv2
import numpy as np


def equalize_hist(image):

    hist, bins = np.histogram(image.flatten(), 256, [0, 256])
    cdf = hist.cumsum()

    cdf_normalized = (cdf / cdf.max()) * 255

    equalized_image = np.interp(image.flatten(), bins[:-1], cdf_normalized).reshape(image.shape)
    return equalized_image.astype(np.uint8)


def create_gaussian_lowpass_filter(shape, D0):
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2
    x = np.arange(cols) - center_col
    y = np.arange(rows) - center_row
    X, Y = np.meshgrid(x, y)
    D = np.sqrt(X**2 + Y**2)
    H = np.exp(-D**2 / (2 * D0**2))
    return H


def line_openings(morf3):
    kernel = np.ones((1, 15), np.uint8)
    image_no_vertical = cv2.morphologyEx(morf3, cv2.MORPH_OPEN, kernel)

    kernel = np.ones((13, 1), np.uint8)
    image_no_horizontal = cv2.morphologyEx(morf3, cv2.MORPH_OPEN, kernel)
    return image_no_vertical, image_no_horizontal


def region_growing(max_distance, threshold_type, seed, kernel, region_image, base_image, iteration=1):

    seed_value = base_image[seed]
    seed_region = region_image[seed]

    # threshold type
    threshold = 0
    if threshold_type == 'constant':
        threshold = seed_value
    elif threshold_type == 'variable':
        total = 0
        count = 0
        for i in range(region_image.shape[0]):
            for j in range(region_image.shape[1]):
                if region_image[i, j] == seed_region:
                    total += base_image[i, j]
                    count += 1
        threshold = total / count

    # select current region pixels
    region_separated = np.zeros(region_image.shape, dtype=np.uint8)
    for i in range(region_image.shape[0]):
        for j in range(region_image.shape[1]):
            if region_image[i, j] == seed_region:
                region_separated[i, j] = 255

    # Candidate pixels of current region
    region_expanded = cv2.morphologyEx(region_separated, cv2.MORPH_DILATE, kernel, iterations=iteration)
    region_candidates = region_expanded - region_separated

    # Check candidates and current region
    for i in range(region_candidates.shape[0]):
        for j in range(region_candidates.shape[1]):
            if region_candidates[i, j] > 0:
                original_intensity = base_image[i, j]
                if abs(int(original_intensity) - int(threshold)) <= max_distance:
                    region_candidates[i, j] = seed_region
                else:
                    region_candidates[i, j] = 0

    # Check to end iteration
    is_changed = np.sum(region_candidates) != 0

    region_image += region_candidates

    return is_changed, region_image
