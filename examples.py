"""Reproduce the README examples without the original course datasets."""

from pathlib import Path

import cv2
import numpy as np

from methods import (create_gaussian_lowpass_filter, equalize_hist,
                     line_openings, region_growing)


def lowpass(image, cutoff):
    mask = create_gaussian_lowpass_filter(image.shape, cutoff)
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    result = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def grow(image, seed, tolerance):
    labels = np.zeros_like(image)
    labels[seed] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    changed = True
    while changed:
        changed, labels = region_growing(tolerance, "constant", seed, kernel, labels, image)
    return labels


def examples():
    # A gentle gradient and offset discs compressed into a narrow intensity range.
    y, x = np.indices((144, 256))
    ramp = (x + y) / 400
    discs = (x - 96)**2 + (y - 72)**2 <= 55**2
    overlap = (x - 160)**2 + (y - 72)**2 <= 55**2
    dim = (85 + 24*ramp + 12*discs + 12*overlap).astype(np.uint8)
    yield "contrast", dim, equalize_hist(dim)

    # Keep the round shapes and suppress the narrow vertical stripes.
    clean = 30 + 100*discs + 100*overlap
    stripe = np.array([24, 0, -24, 0])
    striped = (clean + stripe[x % 4]).astype(np.uint8)
    yield "filter", striped, lowpass(striped, 14)

    grid = np.zeros_like(dim)
    lines = ((x - 26) % 20 < 3) | ((y - 17) % 18 < 3)
    grid[17:128, 26:229] = 230 * lines[17:128, 26:229]
    horizontal, _ = line_openings(grid)
    yield "lines", grid, horizontal

    # Both rings have the same intensity. Only one contains the seed.
    rings = np.full_like(dim, 24)
    for center in (64, 192):
        cv2.circle(rings, (center, 72), 46, 195, 14)
    yield "region", rings, grow(rings, (72, 18), 10)


if __name__ == "__main__":
    folder = Path(__file__).parent / "examples"
    folder.mkdir(exist_ok=True)
    for name, before, after in examples():
        for label, pixels in (("input", before), ("output", after)):
            path = folder / f"{name}-{label}.png"
            if not cv2.imwrite(str(path), pixels):
                raise OSError(f"Could not write {path}")
            print(path.name)
