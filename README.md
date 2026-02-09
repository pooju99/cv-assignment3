# Image Blurring: Spatial Filtering vs Fourier-Domain Filtering

This repo demonstrates that:

- Blurring an image using **spatial-domain convolution** with a kernel `h(x,y)`  
  is equivalent to
- Blurring the same image using the **frequency-domain equivalent**:  
  `FFT(image) * FFT(kernel)` followed by inverse FFT.

It also verifies the convolution theorem numerically:
> Convolution in space ↔ multiplication in Fourier domain

## Theory (Convolution Theorem)

Let `g = f * h`. Then:

- Spatial domain:  
  g(x,y) = ΣΣ f(m,n) h(x-m, y-n)

- Fourier domain:  
  G(u,v) = F(u,v) · H(u,v)

To ensure the FFT method matches spatial convolution, we implement **linear convolution** by **zero-padding**:
- pad to (H+kh-1, W+kw-1)
- multiply FFTs
- inverse FFT
- crop back to "same" size

## How to run (VS Code / local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
python3 -m src.demo(from the repo root)



#command to run(from root)
python3 -m src.demo
