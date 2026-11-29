"""Simple benchmark: CPU only, GPU only, and CPU+GPU split (ResNet-18, one batch size)."""
import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchvision

BATCH, WARMUP, ITERS = 16, 5, 20

torch.manual_seed(0)
if torch.cuda.is_available():
    dev = "cuda"
elif torch.backends.mps.is_available():
    dev = "mps"
else:
    raise SystemExit("No GPU (CUDA/MPS) found")

cpu_model = torchvision.models.resnet18(weights=None).eval()
gpu_model = copy.deepcopy(cpu_model).to(dev).eval()
x = torch.randn(BATCH, 3, 224, 224)
pool = ThreadPoolExecutor(2)


@torch.inference_mode()
def run_cpu(a):
    return cpu_model(a)


@torch.inference_mode()
def run_gpu(a):
    return gpu_model(a.to(dev)).cpu()  # .cpu() waits for the GPU to finish


def run(alpha):
    """alpha = share of the batch processed on the CPU."""
    k = round(alpha * BATCH)
    futs = []
    if k > 0:
        futs.append(pool.submit(run_cpu, x[:k]))
    if k < BATCH:
        futs.append(pool.submit(run_gpu, x[k:]))
    for f in futs:
        f.result()


def timeit(alpha):
    for _ in range(WARMUP):
        run(alpha)
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        run(alpha)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


t_c = timeit(1.0)  # all on CPU
t_g = timeit(0.0)  # all on GPU
alpha_star = t_g / (t_c + t_g)
t_pred = t_c * t_g / (t_c + t_g)

print(f"device={dev}, batch={BATCH}")
print(f"CPU only: {t_c:.1f} ms")
print(f"GPU only: {t_g:.1f} ms")
print(f"theory:   alpha*={alpha_star:.2f}, T*={t_pred:.1f} ms")
print()
print("alpha  time_ms")
for a in sorted({0.25, 0.5, 0.75, round(alpha_star, 2)}):
    print(f"{a:.2f}   {timeit(a):.1f}")
