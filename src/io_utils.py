import numpy as np

def to_grayscale_float01(img: np.ndarray) -> np.ndarray:
    """
    Convert image array to grayscale float in [0,1].
    Supports:
      - 2D grayscale
      - 3-channel BGR/RGB
    """
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] >= 3:
        # Assume BGR if loaded via cv2, but works similarly for RGB.
        b = img[..., 0].astype(np.float64)
        g = img[..., 1].astype(np.float64)
        r = img[..., 2].astype(np.float64)
        gray = 0.114*b + 0.587*g + 0.299*r
    else:
        raise ValueError("Unsupported image shape")

    gray = gray.astype(np.float64)
    if gray.max() > 1.0:
        gray /= 255.0
    return np.clip(gray, 0.0, 1.0)
