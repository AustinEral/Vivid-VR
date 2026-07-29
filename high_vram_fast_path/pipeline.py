import math
import time
from typing import Any, Dict, Optional, Tuple, Union

import torch
from diffusers import CogVideoXDPMScheduler, CogVideoXVividVRControlNetPipeline
from diffusers.pipelines.cogvideo.pipeline_cogvideox_vividvr import (
    prepare_rotary_positional_embeddings,
)

from high_vram_fast_path.tiling import prepare_denoising_tiles


class HighVramVividVRPipeline(CogVideoXVividVRControlNetPipeline):
    """Vivid-VR pipeline with isolated high-VRAM tiling and cache behavior."""

    def denoise_step(
        self,
        timestep_index,
        latents,
        control_latents,
        prompt_embeds,
        negative_prompt_embeds,
        timesteps,
        ofs_emb,
        old_pred_original_sample,
        use_dynamic_cfg,
        guidance_scale,
        num_inference_steps,
        do_classifier_free_guidance,
        attention_kwargs,
        extra_step_kwargs,
        restoration_guidance_scale=-1.0,
    ):
        timestep = timesteps[timestep_index]
        timestep_expand = timestep.expand(latents.shape[0])
        profile_cuda = bool(getattr(self, "_profile_cuda", False)) and latents.is_cuda

        if profile_cuda:
            torch.cuda.synchronize(latents.device)
        last_time = time.perf_counter()
        image_rotary_emb = None
        if self.transformer.config.use_rotary_positional_embeddings:
            rope_key = (
                latents.shape[1],
                latents.shape[-2],
                latents.shape[-1],
                str(latents.device),
                latents.dtype,
            )
            rope_cache = getattr(self, "_vivid_rope_cache", {})
            image_rotary_emb = rope_cache.get(rope_key)
            if image_rotary_emb is None:
                image_rotary_emb = prepare_rotary_positional_embeddings(
                    latent_height=latents.shape[-2],
                    latent_width=latents.shape[-1],
                    num_frames=latents.shape[1],
                    patch_size=self.transformer.config.patch_size,
                    patch_size_t=self.transformer.config.patch_size_t,
                    attention_head_dim=self.transformer.config.attention_head_dim,
                    device=latents.device,
                    sample_height=self.transformer.config.sample_height,
                    sample_width=self.transformer.config.sample_width,
                )
                rope_cache[rope_key] = image_rotary_emb
                self._vivid_rope_cache = rope_cache
        if profile_cuda:
            torch.cuda.synchronize(latents.device)
        print(f"[Time] Prepare RoPE {time.perf_counter() - last_time:.2f} s")
        last_time = time.perf_counter()

        latent_model_input = (
            torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        )
        latent_model_input = self.scheduler.scale_model_input(
            latent_model_input, timestep
        )
        control_model_input = (
            torch.cat([control_latents] * 2)
            if do_classifier_free_guidance
            else control_latents
        )
        prompt_embeds = (
            torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            if do_classifier_free_guidance
            else prompt_embeds
        )
        concat_latent_model_input = torch.cat(
            [latent_model_input, control_model_input], dim=2
        )

        control_hidden_states = self.controlnet(
            hidden_states=latent_model_input,
            encoder_hidden_states=prompt_embeds,
            control_states=control_model_input,
            image_rotary_emb=image_rotary_emb,
            timestep=timestep_expand,
            ofs=ofs_emb,
            return_dict=False,
        )[0]
        control_hidden_states = [
            [value.to(prompt_embeds.dtype) for value in state]
            for state in control_hidden_states
        ]
        if profile_cuda:
            torch.cuda.synchronize(latents.device)
        print(f"[Time] Controlnet {time.perf_counter() - last_time:.2f} s")
        last_time = time.perf_counter()

        noise_pred = self.transformer(
            hidden_states=concat_latent_model_input,
            encoder_hidden_states=prompt_embeds,
            control_hidden_states=control_hidden_states,
            image_rotary_emb=image_rotary_emb,
            timestep=timestep_expand,
            ofs=ofs_emb,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0].float()
        if profile_cuda:
            torch.cuda.synchronize(latents.device)
        print(f"[Time] Transformer {time.perf_counter() - last_time:.2f} s")
        last_time = time.perf_counter()

        if use_dynamic_cfg:
            self._guidance_scale = 1 + guidance_scale * (
                (
                    1
                    - math.cos(
                        math.pi
                        * (
                            (num_inference_steps - timestep.item())
                            / num_inference_steps
                        )
                        ** 5.0
                    )
                )
                / 2
            )
        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

        if not isinstance(self.scheduler, CogVideoXDPMScheduler):
            latents = self.scheduler.step(
                noise_pred,
                timestep,
                latents,
                **extra_step_kwargs,
                return_dict=False,
            )[0]
        else:
            latents, old_pred_original_sample = self.scheduler.step(
                noise_pred,
                old_pred_original_sample if timestep_index > 0 else None,
                timestep,
                timesteps[timestep_index - 1] if timestep_index > 0 else None,
                latents,
                **extra_step_kwargs,
                return_dict=False,
                restoration_guidance_scale=restoration_guidance_scale,
                restoration_ori_latent=control_latents,
            )
        latents = latents.to(prompt_embeds.dtype)
        if profile_cuda:
            torch.cuda.synchronize(latents.device)
        print(f"[Time] Scheduler {time.perf_counter() - last_time:.2f} s")
        return latents, old_pred_original_sample

    @torch.no_grad()
    def denoise_process(
        self,
        latents,
        old_pred_original_sample,
        control_latents,
        prompt_embeds,
        negative_prompt_embeds,
        ofs_emb,
        timesteps,
        timestep_index,
        num_inference_steps: int = 50,
        guidance_scale: float = 6,
        use_dynamic_cfg: bool = False,
        do_classifier_free_guidance: bool = False,
        extra_step_kwargs: Optional[Dict[str, Any]] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        enable_spatial_tiling: bool = False,
        tile_size: Union[int, Tuple[int, int]] = 128,
        tile_stride: Union[int, Tuple[int, int]] = 64,
        restoration_guidance_scale: float = -1.0,
    ):
        tiling_cache_key = (
            tuple(latents.shape),
            str(latents.device),
            latents.dtype,
            enable_spatial_tiling,
            tuple(tile_size) if isinstance(tile_size, (tuple, list)) else tile_size,
            tuple(tile_stride)
            if isinstance(tile_stride, (tuple, list))
            else tile_stride,
            getattr(self, "_vivid_tile_blend", "hard"),
        )
        tiling_cache = getattr(self, "_vivid_tiling_cache", {})
        tiling_infos = tiling_cache.get(tiling_cache_key)
        if tiling_infos is None:
            tiling_infos = list(
                prepare_denoising_tiles(
                    latents=latents,
                    enable_spatial_tiling=enable_spatial_tiling,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                    blend_mode=getattr(self, "_vivid_tile_blend", "hard"),
                )
            )
            tiling_cache[tiling_cache_key] = tiling_infos
            self._vivid_tiling_cache = tiling_cache

        latents_meshgrid = torch.zeros_like(latents)
        old_sample_meshgrid = torch.zeros_like(latents)
        weights_meshgrid = torch.zeros_like(latents)

        for tile_index, (tile_slice, tile_weights) in enumerate(tiling_infos):
            print(f"TileIndex {tile_index}, Slice {tile_slice}")
            if bool(getattr(self, "_profile_cuda", False)) and latents.is_cuda:
                torch.cuda.synchronize(latents.device)
                torch.cuda.reset_peak_memory_stats(latents.device)
            last_time = time.perf_counter()
            prompt_slice = slice(tile_index, tile_index + 1)

            tile_latents, tile_old_sample = self.denoise_step(
                timestep_index=timestep_index,
                latents=latents[tile_slice],
                control_latents=control_latents[tile_slice],
                prompt_embeds=prompt_embeds[prompt_slice],
                negative_prompt_embeds=negative_prompt_embeds[prompt_slice],
                timesteps=timesteps,
                ofs_emb=ofs_emb,
                old_pred_original_sample=(
                    old_pred_original_sample[tile_slice]
                    if old_pred_original_sample is not None
                    else None
                ),
                use_dynamic_cfg=use_dynamic_cfg,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                do_classifier_free_guidance=do_classifier_free_guidance,
                attention_kwargs=attention_kwargs,
                extra_step_kwargs=extra_step_kwargs,
                restoration_guidance_scale=restoration_guidance_scale,
            )

            latents_meshgrid[tile_slice] += tile_latents * tile_weights
            old_sample_meshgrid[tile_slice] += tile_old_sample * tile_weights
            weights_meshgrid[tile_slice] += tile_weights
            if bool(getattr(self, "_profile_cuda", False)) and latents.is_cuda:
                torch.cuda.synchronize(latents.device)
                peak_gib = torch.cuda.max_memory_allocated(latents.device) / (1024**3)
                print(f"TilePeakAllocatedGiB: {peak_gib:.2f}")
            print(f"TileProcessDuration: {time.perf_counter() - last_time}")

        return (
            latents_meshgrid / weights_meshgrid,
            old_sample_meshgrid / weights_meshgrid,
        )
