import numpy as np

def conv2d_spatial_same_zero(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Linear convolution in spatial domain with ZERO padding.
    Returns 'same' output size as image.
    """
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must be 2D arrays")

    H, W = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)),
                    mode="constant", constant_values=0)

    k = np.flipud(np.fliplr(kernel))  # flip for convolution
    out = np.zeros((H, W), dtype=np.float64)

    for i in range(H):
        for j in range(W):
            patch = padded[i:i+kh, j:j+kw]
            out[i, j] = np.sum(patch * k)

    return out


def conv2d_fft_same_linear(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Linear convolution via FFT (NOT circular):
    - zero-pad image and kernel to (H+kh-1, W+kw-1)
    - multiply spectra
    - inverse FFT
    - crop to 'same' size
    """
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must be 2D arrays")

    H, W = image.shape
    kh, kw = kernel.shape
    P, Q = H + kh - 1, W + kw - 1

    F = np.fft.fft2(image, s=(P, Q))

    kpad = np.zeros((P, Q), dtype=np.float64)
    kpad[:kh, :kw] = kernel
    K = np.fft.fft2(kpad)

    G = F * K
    g_full = np.fft.ifft2(G).real

    # crop to same (align kernel center)
    si, sj = kh // 2, kw // 2
    out = g_full[si:si+H, sj:sj+W]
    return out


def error_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    return {
        "max_abs_error": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
    }
