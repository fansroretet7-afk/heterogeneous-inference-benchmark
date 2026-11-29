# heterogeneous-inference-benchmark

Inference benchmark on a CPU and GPU (CUDA or Apple MPS) for ResNet-18:
CPU-only, GPU-only and a heterogeneous split with the optimal CPU share
alpha* = t_g / (t_c + t_g).

## Run
pip install -r requirements.txt
python benchmark_simple.py

## Results
Hardware: Apple Silicon, GPU via MPS, batch 16, median over 20 runs.
| Configuration | Time, ms |
|---|---|
| CPU-only | 256.9 |
| GPU-only | 37.4 |
| CPU+GPU (alpha = 0.13) | 35.4 |
