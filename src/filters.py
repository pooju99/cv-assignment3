import numpy as np

def gaussian_kernel(size: int = 25, sigma: float = 4.0) -> np.ndarray:
    """
    Create a normalized 2D Gaussian kernel.

    size must be odd (e.g., 9, 15, 25).
    """
    if size % 2 == 0:
        raise ValueError("size must be odd")

    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    k /= np.sum(k)
    return k
