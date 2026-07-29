# High-VRAM Fast Path

The optional high-VRAM inference path targets systems where the restoration
pipeline fits on the GPU and where the released
square tiling geometry performs unnecessary work on rectangular videos.

The implementation is contained in `high_vram_fast_path/`. It does not modify
`VRDiT/inference.py`, `VRDiT/utils.py`, or the released Diffusers pipeline.
Standard Vivid-VR commands therefore retain their original behavior. Removing
this directory removes the fast path completely.

The fast path does not change model weights, BF16 precision, scheduler, CFG,
sampling steps, or restoration guidance. It adds:

- independent latent tile height, width, and overlap controls
- optional cosine blending with normalized overlap weights
- resident restoration models instead of CPU offload
- content-aware caption caching
- cached rotary embeddings and repeated tile state
- regional `torch.compile` for transformer and ControlNet blocks
- configurable VAE tile dimensions
- synchronized timing and peak-memory reporting

See [BENCHMARKS.md](BENCHMARKS.md) for preliminary measurements and
[LIMITATIONS.md](LIMITATIONS.md) before comparing output fidelity.

## Tested Environment

- NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB
- Python 3.11.15
- PyTorch 2.9.1 with CUDA 13.0
- Diffusers 0.31.0 from this repository
- Transformers 4.42.4
- Accelerate 1.11.0
- at least 64 GB system RAM recommended
- approximately 58 GiB for required checkpoints

The accepted portrait configuration peaked at approximately 70.1 GiB allocated
and 87.0 GiB reserved VRAM. An 80 GB GPU has not been validated.

## Example

This example preserves the source resolution and uses two full-width latent
tiles for a portrait video:

```bash
export PYTHONPATH="$PWD/src"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/torchinductor"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

python high_vram_fast_path/inference.py \
  --ckpt_dir=./ckpts \
  --cogvideox_ckpt_path=./ckpts/CogVideoX1.5-5B \
  --cogvlm2_ckpt_path=./ckpts/cogvlm2-llama3-caption \
  --input_dir=/path/to/input \
  --output_dir=/path/to/output \
  --caption_cache_dir="$PWD/.cache/captions" \
  --upscale=1.0 \
  --tile_height=128 \
  --tile_width=0 \
  --tile_overlap_height=16 \
  --tile_overlap_width=0 \
  --tile_blend=cosine \
  --vae_tile_height=480 \
  --vae_tile_width=720 \
  --num_temporal_process_frames=121 \
  --num_inference_steps=30 \
  --guidance_scale=6 \
  --restoration_guidance_scale=1 \
  --resident_models \
  --compile_repeated_blocks
```

`--tile_width=0` means the full latent width. This is appropriate for the
tested portrait geometry. Do not assume the same values are optimal for
landscape or square inputs.

Add `--profile_cuda` when collecting synchronized component timings and peak
memory. It is intended for benchmarking rather than routine output.

The equivalent repository runner is:

```bash
VIVID_PYTHON=/path/to/python \
  high_vram_fast_path/run_portrait.sh /path/to/input /path/to/output
```

Override sampling with `VIVID_STEPS`, `VIVID_GUIDANCE_SCALE`, and
`VIVID_RESTORATION_GUIDANCE`. Set `VIVID_PROFILE=0` for routine output after
the configuration has been benchmarked.

## Internal Video Captions

Vivid-VR uses CogVLM2 to describe spatial regions of every input video. Those
descriptions become internal positive prompts for restoration; they are not
sidecar captions and do not restrict which videos can be processed.

The caption cache avoids loading and running the approximately 24 GiB captioner
again when the same content and settings are reused. Cache identity includes:

- SHA-256 of the input video or frame directory
- captioner installation fingerprint
- frame segment
- FPS and output resolution
- tile geometry
- fixed positive and negative prompt text

Replacing a file at the same path therefore generates a new cache entry instead
of silently reusing captions from the old content. An explicit
`--caption_cache_namespace` can identify a managed captioner revision.

## Compilation Behavior

Regional compilation wraps repeated transformer and ControlNet blocks rather
than compiling the complete pipeline. The first run pays compilation cost.
Subsequent runs with compatible shapes can reuse the TorchInductor cache.

The experimental cache occupied approximately 1.1 GiB after many probe shapes.
A focused production cache should be smaller.

## Lower-Memory Operation

Omit `--resident_models` to retain upstream model CPU offload. Upstream reports
approximately 43 GB VRAM with model CPU offload and approximately 25 GB with
sequential CPU offload, at lower speed. The optimized lower-memory combination
has not yet been benchmarked.

## Tests

Run the CPU-only cache and tiling tests with:

```bash
VIVID_PYTHON=/path/to/python high_vram_fast_path/run_tests.sh
```
