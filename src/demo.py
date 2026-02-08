import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

from src.filters import gaussian_kernel
from src.fft_conv import conv2d_spatial_same_zero, conv2d_fft_same_linear, error_metrics
from src.io_utils import to_grayscale_float01

def log_mag_spectrum(arr: np.ndarray) -> np.ndarray:
    A = np.fft.fftshift(np.fft.fft2(arr))
    return np.log1p(np.abs(A))

def main():
    print("Starting demo...")
    os.makedirs("outputs", exist_ok=True)

    image_path = "example.jpg"
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Missing {image_path} in repo root.")

    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"cv2 failed to read {image_path}")

    img = to_grayscale_float01(img_bgr)
    print(f"Loaded image {image_path}, shape={img.shape}")

    k = gaussian_kernel(size=25, sigma=4.0)
    print("Built Gaussian kernel.")

    blur_spatial = conv2d_spatial_same_zero(img, k)
    blur_fft = conv2d_fft_same_linear(img, k)

    metrics = error_metrics(blur_spatial, blur_fft)
    print("Metrics comparing spatial conv vs FFT conv:")
    print(metrics)

    diff = blur_spatial - blur_fft

    H, W = img.shape
    kh, kw = k.shape
    P, Q = H + kh - 1, W + kw - 1
    kpad = np.zeros((P, Q), dtype=np.float64)
    kpad[:kh, :kw] = k

    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    ax = ax.ravel()

    ax[0].imshow(img, cmap="gray", vmin=0, vmax=1); ax[0].set_title("Original"); ax[0].axis("off")
    ax[1].imshow(k, cmap="gray"); ax[1].set_title("Gaussian kernel"); ax[1].axis("off")
    ax[2].imshow(blur_spatial, cmap="gray", vmin=0, vmax=1); ax[2].set_title("Blur (spatial conv)"); ax[2].axis("off")
    ax[3].imshow(blur_fft, cmap="gray", vmin=0, vmax=1); ax[3].set_title("Blur (FFT multiply)"); ax[3].axis("off")
    ax[4].imshow(np.abs(diff), cmap="magma")
    ax[4].set_title(f"|Difference|\\nmax={metrics['max_abs_error']:.2e}, RMSE={metrics['rmse']:.2e}")
    ax[4].axis("off")
    ax[5].imshow(log_mag_spectrum(kpad), cmap="gray"); ax[5].set_title("log |FFT(kernel)|"); ax[5].axis("off")

    plt.tight_layout()
    out_path = "outputs/results.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()

