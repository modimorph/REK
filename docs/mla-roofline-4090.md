# Gated MLA on a single RTX 4090

Measured on 20 December 2026. The scripts in this change extend 4d186ab. They leave the original launcher, API bounds, acceptance tests and tolerances intact. [Evidence](../results/mla-roofline-4090.json) includes measured counters, graph timing distributions, configuration and comparisons.

## What was measured

For a 256-token causal prefill with eight heads, latent width 64, shared width 8 and value width 16, the measured operation starts with projected tensors and ends at the gated result. Output projection is checked separately against the float64 reference. A CUDA graph repeats the kernel 50 times, four replays per timed block, 30 blocks. No tensor allocation or final projection is inside the captured launch.

| Warps | Graph median | Useful TFLOP/s | DRAM read / write bytes per profiled launch | Empirical roofline fraction |
| --- | ---: | ---: | ---: | ---: |
| 4 | 43.71 µs | 1.76 | 10,624 / 0 | 2.93% |
| 1 | 18.63 µs | 4.14 | 15,104 / 0 | 6.87% |

We count 77,090,816 useful operations per launch under the convention in `conservative_useful_flops`. We divide by graph median duration and compare with the lower of measured no-TF32 FP32 GEMM throughput and streaming bandwidth times measured arithmetic intensity. The two calibrations gave about 60.25 TFLOP/s and 916.6 GB/s. The four-warp run used the original fixed four-warp helper before adding the explicit warp option. The one-warp run used the selectable helper. The default remains four.

Nsight Compute 2026.4.1 measured the second eager launch after validation. Clock locking and forced cache flushing were off. Both runs have very little measured DRAM traffic. Zero observed DRAM writes during the counter interval is compatible with cached stores. It does not imply zero logical writes. Measured arithmetic intensity exceeds the empirical ridge point in both cases. Applying the compute ceiling to the graph timings is an estimate under these warm-cache conditions. The profiler and CUDA graph runs are separate. The model omits limits from on-chip bandwidth, special functions, scheduling and occupancy. A GEMM-derived ceiling may be unattainable for this mix. SM throughput is a separate counter. Neither run meets 90%.

## A separate public-width check

[Public configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) and [model code](https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py) informed the isolated experiment. It uses 17 synthetic tokens, 96 heads, latent width 512, content width 128, shared width 64, value width 128 and scale 1/sqrt(192). Expanded float64 attention supplies the reference for absorbed FP32 prefill and last-token decode. Both GPU seeds pass, with a largest absolute error below 6.68e-7. Removing the shared key fails all four controls. The separate launcher checks a fixed geometry. It does not relax the production path.

This does not test trained weights, BF16, the complete model or Etched hardware. Comparison with the [reported Etched result](https://openai.com/index/faster-inference-with-etched/) needs a matching workload manifest, precisions, mask and cache conventions, validated reference outputs, target compiler and hardware access, and the original ceiling model. Matching outputs alone cannot identify an implementation.

## Reproduction

Use the locked CPU and GPU environments, a free reserved GPU, and a full checkout. The host measurements used PyTorch 2.14.1+cu132 and Triton 3.8.0.

```sh
python -m pytest -q tests/test_mla_{device,probe,profile,roofline}.py
python tools/mla_public_width.py --device cpu
REK_MLA_GPU=1 python -m pytest -q tests/test_mla_{device,probe,profile,roofline}.py
for seed in 7 99137; do python tools/mla_public_width.py --device gpu --seed "$seed"; done
for w in 4 1; do
  ncu --clock-control none --cache-control none --kernel-name regex:rek_gated_mla_fused_kernel --launch-skip 1 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed --csv --page raw --print-units base python tools/mla_roofline.py --profile-mode ncu --num-warps "$w"
  python tools/mla_roofline.py --num-warps "$w"
done
```

Check the target name, grid, block size, fixture digest and byte units before using the two matching per-launch byte counters with `--dram-read-bytes`, `--dram-write-bytes` and `--counter-source` in graph mode. The CLI cannot authenticate supplied counters. Without them it abstains.

The Mac run had 42 passes and 16 device skips. All 58 passed on the GPU host. An initial simulated kernel used a non-subscriptable mock. Replacing it with a class implementing indexing fixed the failing CPU test. The public-width CPU comparison was also corrected to use the CPU tolerance and rerun. A truncated profiler capture and interrupted SSH attempts were excluded. No external replication yet.

## Larger case and experimental tiling

With 1,024 keys, seed 99137 and one warp, the graph median was 195.29 µs over 30 blocks of 20 kernels. The measured fraction was 10.01% using the same model and a fresh calibration. Use the commands above with `--tokens 1024 --seed 99137 --num-warps 1` and add `--graph-launches 10 --replays-per-block 2` to the graph run. These are reduced head widths, independent of the public-width checks.

Run `PYTHONPATH=src python -m tools.screen_mla_tiles` from the root to replay the alternative schedule screen. The first tuple (0,16,1) denotes the one-query reference. Twelve alternatives span 16 or 32 queries, 16 or 32 keys and one, two or four warps. We selected (16,32,2) among tiled candidates on 256 keys, seed 7. It was slightly slower than the reference there (18.75 vs 18.55 µs). We froze the choice before new lengths with seed 99137.

| Keys | Tiled µs | One-query µs |
| --- | ---: | ---: |
| 257 | 27.29 | 17.88 |
| 384 | 36.26 | 42.94 |
| 512 | 53.86 | 54.34 |

These are exploratory unpaired medians, not a production routing policy. The tail regression at 257 keys rules out a blanket substitution. The tiled path stays opt-in. No existing dispatch was changed.
