# Gated MLA on the RTX 4090 architecture

The first device path takes preprojected FP32 tensors. Triton fuses the latent score, shared key term, causal mask, online softmax, value projection and channel gate. PyTorch applies the final output projection in both arms. The input projection and cache construction are outside this measurement. These are small synthetic workloads with a PyTorch comparator. They do not reproduce the Etched implementation or the full Kimi K3 model.

## Reproduce without a GPU

Run in a full checkout with the CPU dependencies described in the README. The first command runs the fixture and failure tests. The second prints a blocked JSON record and exits 3 on a CPU-only host.

```sh
python -m pytest -q -rs tests/test_mla_device.py
python -m rek.mla_device
```

For compiler and interpreter checks use a Linux environment with PyTorch and Triton as recorded in `locks/gpu-wsl-rtx4090.txt`. Use separate interpreter processes. The script forces CUDA invisibility for both commands.

```sh
PYTHONPATH=src python tools/verify_mla_offline.py compile
PYTHONPATH=src python tools/verify_mla_offline.py interpret
```

[Offline evidence](../results/mla-offline.json) reports three sm_89 builds and 14 interpreter comparisons against the explicit float64 reference under the CPU tolerance. Each of seven shapes uses both prefill and decode. Extra sequence lengths 1, 15, 16, 17 and 33 test causal mask boundaries and partial tiles with non-power-of-two dimensions. Binary hashes identify this build and may vary with the compiler environment. The interpreter evaluates the Triton source on CPU. It does not execute the compiled binaries.

## Device verification

Use only an available, reserved device. Record placement, driver, clock, memory and contention before the run.

```sh
REK_MLA_GPU=1 python -m pytest -q -rs tests/test_mla_device.py
python -m rek.mla_device --seed 7 --warmup 10 --blocks 20
```

The small repeated copy calibration can be served by cache. It cannot establish a DRAM roofline. CUDA event distributions are diagnostic. A device speed claim still needs independent profiling, random paired comparisons against a tuned reference, cold and warm cache controls, and new shapes. The benchmark leaves timings empty for comparisons that fail verification.
