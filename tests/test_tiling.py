import unittest

import torch

from VRDiT.utils import prepare_tiling_infos_generator as prepare_caption_tiles
from diffusers.pipelines.cogvideo.pipeline_cogvideox_vividvr import (
    prepare_tiling_infos_generator as prepare_denoising_tiles,
)


class CaptionTilingTest(unittest.TestCase):
    def test_scalar_upstream_geometry_produces_six_portrait_tiles(self):
        latents = torch.zeros((1, 4, 1, 240, 136))

        tiles = prepare_caption_tiles(
            latents,
            enable_spatial_tiling=True,
            tile_size=128,
            tile_stride=64,
        )

        self.assertEqual(len(tiles), 6)

    def test_full_width_portrait_geometry_produces_two_tiles(self):
        latents = torch.zeros((1, 4, 1, 240, 136))

        tiles = prepare_caption_tiles(
            latents,
            enable_spatial_tiling=True,
            tile_size=(128, 136),
            tile_stride=(112, 136),
        )

        self.assertEqual(len(tiles), 2)
        self.assertEqual(tiles[0][-2:], (slice(0, 128), slice(0, 136)))
        self.assertEqual(tiles[1][-2:], (slice(112, 240), slice(0, 136)))

    def test_full_height_landscape_geometry_produces_two_tiles(self):
        latents = torch.zeros((1, 4, 1, 136, 240))

        tiles = prepare_caption_tiles(
            latents,
            enable_spatial_tiling=True,
            tile_size=(136, 128),
            tile_stride=(136, 112),
        )

        self.assertEqual(len(tiles), 2)
        self.assertEqual(tiles[0][-2:], (slice(0, 136), slice(0, 128)))
        self.assertEqual(tiles[1][-2:], (slice(0, 136), slice(112, 240)))

    def test_invalid_spatial_pair_is_rejected(self):
        latents = torch.zeros((1, 4, 1, 64, 64))

        with self.assertRaises(ValueError):
            prepare_caption_tiles(
                latents,
                enable_spatial_tiling=True,
                tile_size=(32, 32, 32),
                tile_stride=(16, 16),
            )


class DenoisingTilingTest(unittest.TestCase):
    @staticmethod
    def accumulate_weights(latents, **kwargs):
        weight_sum = torch.zeros_like(latents)
        tiles = list(prepare_denoising_tiles(latents=latents, **kwargs))
        for tile_slice, weights in tiles:
            weight_sum[tile_slice] += weights
        return tiles, weight_sum

    def test_cosine_two_tile_weights_sum_to_one(self):
        latents = torch.zeros((1, 4, 1, 240, 136))

        tiles, weight_sum = self.accumulate_weights(
            latents,
            enable_spatial_tiling=True,
            tile_size=(128, 136),
            tile_stride=(112, 136),
            blend_mode="cosine",
        )

        self.assertEqual(len(tiles), 2)
        torch.testing.assert_close(weight_sum, torch.ones_like(weight_sum))

    def test_cosine_weights_cover_non_divisible_dimensions(self):
        latents = torch.zeros((1, 4, 1, 241, 137))

        _, weight_sum = self.accumulate_weights(
            latents,
            enable_spatial_tiling=True,
            tile_size=(128, 128),
            tile_stride=(96, 96),
            blend_mode="cosine",
        )

        torch.testing.assert_close(weight_sum, torch.ones_like(weight_sum))

    def test_hard_weights_leave_no_uncovered_pixels(self):
        latents = torch.zeros((1, 4, 1, 241, 137))

        _, weight_sum = self.accumulate_weights(
            latents,
            enable_spatial_tiling=True,
            tile_size=(128, 128),
            tile_stride=(64, 64),
            blend_mode="hard",
        )

        self.assertTrue(torch.all(torch.isfinite(weight_sum)))
        self.assertTrue(torch.all(weight_sum > 0))

    def test_smaller_than_tile_uses_one_tile(self):
        latents = torch.zeros((1, 4, 1, 64, 48))

        tiles, weight_sum = self.accumulate_weights(
            latents,
            enable_spatial_tiling=True,
            tile_size=(128, 128),
            tile_stride=(64, 64),
            blend_mode="cosine",
        )

        self.assertEqual(len(tiles), 1)
        torch.testing.assert_close(weight_sum, torch.ones_like(weight_sum))

    def test_unknown_blend_mode_is_rejected(self):
        latents = torch.zeros((1, 4, 1, 64, 48))

        with self.assertRaises(ValueError):
            list(
                prepare_denoising_tiles(
                    latents=latents,
                    enable_spatial_tiling=True,
                    tile_size=(64, 48),
                    tile_stride=(64, 48),
                    blend_mode="unknown",
                )
            )


if __name__ == "__main__":
    unittest.main()
