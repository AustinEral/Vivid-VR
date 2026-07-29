import itertools
import math

import torch


POS_PROMPT = (
    "Cinematic, High Contrast, highly detailed, taken using a Canon EOS R camera, "
    "hyper detailed photo - realistic maximum detail, 32k, Color Grading, ultra "
    "HD, extreme meticulous detailing, skin pore detailing, hyper sharpness, "
    "perfect without deformations."
)
NEG_PROMPT = (
    "painting, oil painting, illustration, drawing, art, sketch, oil painting, "
    "cartoon, CG Style, 3D render, unreal engine, blurring, dirty, messy, worst "
    "quality, low quality, frames, watermark, signature, jpeg artifacts, "
    "deformed, lowres, over-smooth"
)


def spatial_pair(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected a spatial pair, got {value}")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def create_start_indices(size, tile_size, tile_stride):
    if size <= tile_size:
        tile_stride = tile_size
    else:
        num_tiles = (size - tile_size) // tile_stride + 1
        if (size - tile_size) % tile_stride != 0:
            num_tiles += 1
        tile_stride = math.ceil((size - tile_size) / (num_tiles - 1))

    starts = list(range(0, max(1, size - tile_size + 1), tile_stride))
    if size >= tile_size and (size - tile_size) % tile_stride != 0:
        starts.append(size - tile_size)
    return starts, tile_size, tile_stride


def prepare_caption_tiles(
    latents,
    enable_spatial_tiling=False,
    enable_temporal_tiling=False,
    tile_size=1024,
    tile_stride=512,
    temporal_tile_size=121,
    temporal_tile_stride=60,
):
    _, num_frames, _, height, width = latents.shape
    tile_height, tile_width = spatial_pair(tile_size)
    stride_height, stride_width = spatial_pair(tile_stride)

    if not enable_spatial_tiling:
        tile_height, tile_width = height, width
        stride_height, stride_width = height, width
    if not enable_temporal_tiling:
        temporal_tile_size = num_frames

    time_starts, time_size, _ = create_start_indices(
        num_frames, temporal_tile_size, temporal_tile_stride
    )
    height_starts, height_size, _ = create_start_indices(
        height, tile_height, stride_height
    )
    width_starts, width_size, _ = create_start_indices(
        width, tile_width, stride_width
    )

    tiles = []
    for time_start, height_start, width_start in itertools.product(
        time_starts, height_starts, width_starts
    ):
        tiles.append(
            (
                slice(None),
                slice(time_start, min(time_start + time_size, num_frames)),
                slice(None),
                slice(height_start, min(height_start + height_size, height)),
                slice(width_start, min(width_start + width_size, width)),
            )
        )
    return tiles


def _valid_weights_range(start, end, size, tile_size, tile_stride):
    float_padding = (tile_size - tile_stride) / 2
    valid_end = tile_size - math.floor(float_padding) if end < size else tile_size
    valid_start = math.ceil(float_padding) if start > 0 else 0
    remainder = start % tile_stride
    if remainder > 0:
        valid_start = tile_size - (math.floor(float_padding) + remainder)
    return slice(valid_start, valid_end)


def _cosine_axis_weights(starts, index, tile_size, axis_size, device, dtype):
    start = starts[index]
    end = min(start + tile_size, axis_size)
    weights = torch.ones(end - start, device=device, dtype=dtype)

    if index > 0:
        previous_end = min(starts[index - 1] + tile_size, axis_size)
        overlap = max(0, previous_end - start)
        if overlap:
            phase = torch.arange(1, overlap + 1, device=device, dtype=torch.float32)
            ramp = 0.5 - 0.5 * torch.cos(math.pi * phase / (overlap + 1))
            weights[:overlap] = ramp.to(dtype=dtype)

    if index + 1 < len(starts):
        next_start = starts[index + 1]
        overlap = max(0, end - next_start)
        if overlap:
            phase = torch.arange(overlap, 0, -1, device=device, dtype=torch.float32)
            ramp = 0.5 - 0.5 * torch.cos(math.pi * phase / (overlap + 1))
            weights[-overlap:] = ramp.to(dtype=dtype)
    return weights


def prepare_denoising_tiles(
    latents,
    enable_spatial_tiling=False,
    enable_temporal_tiling=False,
    tile_size=128,
    tile_stride=64,
    temporal_tile_size=31,
    temporal_tile_stride=15,
    blend_mode="hard",
):
    if not enable_spatial_tiling and not enable_temporal_tiling:
        yield slice(None), torch.ones_like(latents)
        return

    _, num_frames, _, height, width = latents.shape
    tile_height, tile_width = spatial_pair(tile_size)
    stride_height, stride_width = spatial_pair(tile_stride)

    if not enable_spatial_tiling:
        tile_height, tile_width = height, width
        stride_height, stride_width = height, width
    if not enable_temporal_tiling:
        temporal_tile_size = num_frames

    time_starts, time_size, time_stride = create_start_indices(
        num_frames, temporal_tile_size, temporal_tile_stride
    )
    height_starts, height_size, height_stride = create_start_indices(
        height, tile_height, stride_height
    )
    width_starts, width_size, width_stride = create_start_indices(
        width, tile_width, stride_width
    )

    tiles = []
    for time_index, height_index, width_index in itertools.product(
        range(len(time_starts)),
        range(len(height_starts)),
        range(len(width_starts)),
    ):
        time_start = time_starts[time_index]
        height_start = height_starts[height_index]
        width_start = width_starts[width_index]
        time_end = min(time_start + time_size, num_frames)
        height_end = min(height_start + height_size, height)
        width_end = min(width_start + width_size, width)
        tile_slice = (
            slice(None),
            slice(time_start, time_end),
            slice(None),
            slice(height_start, height_end),
            slice(width_start, width_end),
        )

        if blend_mode == "cosine":
            time_weights = _cosine_axis_weights(
                time_starts, time_index, time_size, num_frames, latents.device, latents.dtype
            )
            height_weights = _cosine_axis_weights(
                height_starts, height_index, height_size, height, latents.device, latents.dtype
            )
            width_weights = _cosine_axis_weights(
                width_starts, width_index, width_size, width, latents.device, latents.dtype
            )
            weights = (
                time_weights.view(1, -1, 1, 1, 1)
                * height_weights.view(1, 1, 1, -1, 1)
                * width_weights.view(1, 1, 1, 1, -1)
            )
        elif blend_mode == "hard":
            weights = torch.zeros(
                (1, time_end - time_start, 1, height_end - height_start, width_end - width_start),
                device=latents.device,
                dtype=latents.dtype,
            )
            time_valid = _valid_weights_range(
                time_start, time_end, num_frames, time_size, time_stride
            )
            height_valid = _valid_weights_range(
                height_start, height_end, height, height_size, height_stride
            )
            width_valid = _valid_weights_range(
                width_start, width_end, width, width_size, width_stride
            )
            weights[:, time_valid, :, height_valid, width_valid] = 1
        else:
            raise ValueError(f"Unsupported tile blend mode: {blend_mode}")
        tiles.append((tile_slice, weights))

    if blend_mode == "cosine":
        weight_sum = torch.zeros(
            (1, num_frames, 1, height, width),
            device=latents.device,
            dtype=latents.dtype,
        )
        for tile_slice, weights in tiles:
            weight_sum[tile_slice] += weights
        if torch.any(weight_sum <= 0):
            raise RuntimeError("Cosine tile blending left part of the latent uncovered")
        for tile_slice, weights in tiles:
            yield tile_slice, weights / weight_sum[tile_slice]
        return

    yield from tiles


def prepare_validation_prompts(
    video_for_caption,
    video_fps,
    captioner_model,
    tile_size,
    tile_stride,
    device="cuda",
):
    tiling_infos = prepare_caption_tiles(
        latents=video_for_caption.unsqueeze(0),
        enable_spatial_tiling=True,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )

    print(f"Captioning video with {len(tiling_infos)} tiles")
    captioner_model.to(device)
    prompts = []
    for tile_slice in tiling_infos:
        tile_video = video_for_caption[tile_slice[1:]]
        prompts.append(captioner_model(tile_video, fps=video_fps))
    captioner_model.to(torch.device("cpu"))

    prompt_list = [f"{prompt} {POS_PROMPT}" for prompt in prompts]
    negative_prompt_list = [NEG_PROMPT for _ in prompts]
    print(
        f"Generating 1 video with prompt: {prompt_list}, "
        f"and negative prompt: {negative_prompt_list}"
    )
    return prompt_list, negative_prompt_list
