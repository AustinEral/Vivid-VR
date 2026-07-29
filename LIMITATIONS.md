# Fast-Path Limitations

## Fidelity Status

The fast path preserves BF16 model weights, scheduler, CFG, sampling steps, and
restoration guidance. It is not bit-exact with released Vivid-VR.

Expected computation-preserving changes:

- synchronized profiling
- integer native-resolution metadata
- cached tile indices and weights
- cached rotary embeddings for identical shapes
- releasing the captioner after prompt generation
- keeping restoration models resident rather than CPU-offloaded

Numerically close but not bit-exact:

- regional `torch.compile`
- larger VAE tile windows

Intentionally output-changing:

- rectangular full-width latent tiles change spatial context
- reduced overlap changes how often regions are evaluated
- cosine blending replaces hard tile ownership in overlap regions
- different tile geometry changes the regions described by CogVLM2 and
  therefore the internal restoration prompts

The correct claim is "quality-preserving on tested fixtures," not
"zero-regression."

## Validation Boundaries

- one private portrait source has received full visual review
- tested source dimensions are 1088x1920
- tested lengths are 33 and 121 frames
- landscape, square, and other resolutions need public validation
- multi-window videos longer than 121 frames need validation
- only an RTX PRO 6000 Blackwell environment has been measured
- an 80 GB GPU has not been tested
- lower-memory CPU-offload combinations have not been benchmarked
- no automated temporal-quality regression suite exists yet
- audio is not processed or preserved by Vivid-VR

## Rejected Experiments

### MXFP8

Selective transformer MXFP8 reduced warmed transformer time by approximately
10%, but saved only 24 seconds on the 33-frame, 30-step cold run. It introduced
dense colored speckling and measured 0.9353 SSIM against the BF16 three-step
control. It is rejected from the production path.

### Compilation And Attention

- fused QKV was approximately 2% to 3% slower
- `max-autotune-no-cudagraphs` was slower than default regional compilation
- `reduce-overhead` failed because a CUDA graph partition overwrote an output
  used by a later partition
- forced Flash and cuDNN SDPA differed by only 1.4%; automatic selection won

### Tile And VAE Experiments

- batching two spatial tiles did not improve runtime
- full-frame and larger VAE tiles exceeded available memory
- channels-last 3D VAE weights plus cuDNN benchmarking slowed decode
- compiling the VAE encoder materially changed the source latent
- compiling only the VAE decoder improved warm decode from 26.07 to 19.60
  seconds at PSNR 49.54 dB and SSIM 0.9935, but required approximately three
  clips in one resident process to recover its cold compilation cost

## Operational Limitation

Even after the measured structural speedup, full generative restoration remains
expensive. A 33-frame, 50-step portrait run took 9:55 on the tested 96 GB GPU.
The fast path is best treated as a high-cost restoration option rather than a
real-time or multi-minute default.
