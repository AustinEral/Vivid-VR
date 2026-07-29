# Preliminary Fast-Path Benchmarks

These measurements document the development system and establish a preliminary
performance result. They are not yet a public-dataset benchmark.

## Hardware And Software

- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- VRAM: 97,887 MiB
- driver: 595.71.05
- Python: 3.11.15
- PyTorch: 2.9.1+cu130
- CUDA runtime reported by PyTorch: 13.0
- Diffusers: 0.31.0
- Transformers: 4.42.4
- Accelerate: 1.11.0

The development fixture was a private 1088x1920 portrait video. No private
media, captions, names, or paths are included in this repository.

## Structural Tiling Probe

The 121-frame latent shape was `[1, 32, 16, 240, 136]`.

Released geometry:

- latent tile: 128x128
- stride: 64x64
- six tiles per denoising step
- the two width tiles begin only eight latent pixels apart
- measured rate: approximately 210 seconds per step

Fast-path geometry:

- latent tile: 128x136
- stride: 112x136
- two full-width tiles per denoising step
- 16 latent pixels of vertical overlap
- measured rate: 77.54 seconds per step

The same-source structural improvement is:

```text
210 / 77.54 = 2.71x
```

The fast-path probe used three sampling steps to retain all 121 frames while
measuring the repeated denoising structure. Its wall time was 7:31.48,
including model setup, captioning, VAE work, and export.

## Compiled Quality Fixture

A separate 33-frame crop measured the complete regional-compilation path:

| Steps | Pre-denoise | Denoise | Decode | Color/export | Cold wall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 12.27 s | 294.11 s | 25.43 s | 1.67 s | 6:18.56 |
| 50 | 12.74 s | 508.33 s | 26.51 s | 1.68 s | 9:55.08 |

Both runs used:

- 33 frames at 1088x1920
- BF16
- CFG 6
- seed 42
- restoration guidance 1
- two 128x136 full-width latent tiles
- 16-pixel vertical overlap
- cosine blending
- 480x720 VAE tiles
- resident models
- regional default-mode `torch.compile`

The 30-step run peaked at:

- 71,805 MiB allocated VRAM
- 89,032 MiB reserved VRAM
- 33,955,868 KiB host RSS
- zero CUDA OOMs
- zero process swap

## What Can Be Claimed

The `2.71x` result is a same-source structural comparison between released and
two-tile geometry. The 33-frame results demonstrate the complete compiled path,
but must not be combined with the 121-frame released rate to advertise a larger
end-to-end multiplier.

The current wording is:

> A two-tile high-VRAM portrait configuration reduced measured denoising time
> per step by approximately 2.7x on an RTX PRO 6000 Blackwell, while retaining
> visually acceptable output on the development fixture.

The result is not bit-exact. See [LIMITATIONS.md](LIMITATIONS.md).

## Public Benchmark Follow-Up

A follow-up should use a small, representative subset of Vivid-VR's official
UGC50 or AIGC50 test material:

1. one portrait clip
2. one landscape clip
3. one square or near-square clip

Released and fast paths must use identical source frames, resolution, steps,
CFG, restoration guidance, seed, BF16 precision, and output codec. Report:

- source hash
- exact command and Git commit
- denoising and wall time
- cold versus warm compilation
- allocated and reserved VRAM
- host RSS and swap
- PSNR, SSIM, and a temporal metric where meaningful
- side-by-side output media

Running the complete public test set is intentionally outside the initial
release scope.
