# CUDA Sparse Matrix-Vector Multiplication (CRS & SELL-C-$\sigma$)

Templated C++/CUDA implementation of Sparse Matrix-Vector Multiplication (**SpMV**) and Conjugate Gradient (**CG**) benchmarks on a 3D finite-element Laplacian matrix, comparing CPU (OpenMP), GPU **Compressed Row Storage (CRS)**, and GPU **ELLPACK / SELL-C-$\sigma$** ($C = 32$, $\sigma = 1$) coalesced memory layouts.

Developed for the *Accelerator-Based Programming* course at Uppsala University.

## Highlights & Measured Results (NVIDIA T4 GPU)

| Metric | CPU (OpenMP, CRS) | GPU (CUDA, CRS) | GPU (CUDA, SELL-C-$\sigma$, $C=32$) |
|---|---|---|---|
| **Peak SpMV Bandwidth** | ~70–80 GB/s | ~85 GB/s | **~250 GB/s** (~80% of 300 GB/s T4 peak) |
| **CG Solver Speedup vs. GPU CRS** | Baseline | 1.0× | **Up to +266%** (single & double precision) |
| **Memory Padding Overhead** | — | 0% | **≤ 2%** (decreases with problem size) |

- **Coalesced GPU Memory Access:** Grouping rows into 32-row chunks ($C = 32$) in column-major order aligns warp memory accesses (`compute_cs_spmv`), raising effective bandwidth from ~85 GB/s (CRS) to ~250 GB/s.
- **Numerical Equivalence:** L2 discretization error and CG residuals match between CRS and SELL-C-$\sigma$ across `float` and `double` template instantiations.
- **PCIe Transfer Analysis:** Separated host-to-device (`cudaMemcpy`) timing from kernel execution, demonstrating that one-shot SpMV is transfer-bound while iterative solvers (CG) amortize PCIe overhead.

## Repository Structure

```text
.
├── src/
│   ├── fem_application.cpp    # CPU (OpenMP) 3D FEM SpMV & CG benchmark driver
│   ├── fem_application.cu     # GPU (CUDA) 3D FEM SpMV & CG benchmark driver
│   ├── sparse_matrix.hpp      # SparseMatrix class + CRS & SELL-C-sigma CUDA kernels
│   ├── sparse_matrix.cu       # CRS & SELL-C-sigma constructors, add_row, copy_to_device, apply
│   └── vector.hpp             # Templated Host/CUDA Vector class + dot/update kernels
├── report/
│   └── accelerated_based_programming_report.pdf  # Full technical report & benchmark plots
└── README.md
```

## Build Notes

- Toggle between **CRS** and **SELL-C-$\sigma$** ($C = 32$) via `#define SELL_CS` in `src/sparse_matrix.hpp`.
- Note: `conjugate_gradient.hpp` was supplied as course-provided starter infrastructure and is omitted from this repository; `src/sparse_matrix.hpp`, `src/sparse_matrix.cu`, `src/vector.hpp`, and the benchmark drivers contain the implemented GPU/CPU sparse matrix and vector kernels.

### Example Compilation (CUDA)

```bash
# CRS mode
nvcc -O3 -Xcompiler -fopenmp src/fem_application.cu src/sparse_matrix.cu -o fem_cuda_crs

# SELL-C-sigma mode (C = 32)
nvcc -O3 -DSELL_CS -Xcompiler -fopenmp src/fem_application.cu src/sparse_matrix.cu -o fem_cuda_sellc
```

### Example Run

```bash
./fem_cuda_sellc -N 128 -repeat 100 -number double
```

## Report

See [`report/accelerated_based_programming_report.pdf`](report/accelerated_based_programming_report.pdf) for algorithm pseudocode, bandwidth/residual plots, PCIe transfer profiling, and a comparison with Kokkos `View` layouts.
