import os
import tempfile
import unittest
from pathlib import Path

from high_vram_fast_path.cache_utils import (
    build_caption_cache_key,
    path_content_sha256,
    path_manifest_fingerprint,
)


class CaptionCacheTest(unittest.TestCase):
    def test_file_content_change_invalidates_digest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / "input.mp4"
            video.write_bytes(b"first video")
            first_digest = path_content_sha256(video)

            video.write_bytes(b"other video")
            second_digest = path_content_sha256(video)

            self.assertNotEqual(first_digest, second_digest)

    def test_frame_directory_digest_includes_names_and_contents(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frames = Path(temp_dir) / "frames"
            frames.mkdir()
            (frames / "0001.png").write_bytes(b"frame one")
            (frames / "0002.png").write_bytes(b"frame two")
            first_digest = path_content_sha256(frames)

            (frames / "0002.png").write_bytes(b"changed frame")
            second_digest = path_content_sha256(frames)

            self.assertNotEqual(first_digest, second_digest)

    def test_captioner_manifest_change_invalidates_identity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / "captioner"
            model.mkdir()
            config = model / "config.json"
            config.write_text('{"version": 1}', encoding="utf-8")
            first_identity = path_manifest_fingerprint(model)

            config.write_text('{"version": 2}', encoding="utf-8")
            stat = config.stat()
            os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
            second_identity = path_manifest_fingerprint(model)

            self.assertNotEqual(first_identity, second_identity)

    def test_cache_key_changes_with_input_or_captioner(self):
        common = {
            "segment": {"kind": "whole", "frames": 33},
            "fps": 30,
            "resolution": (1920, 1088),
            "tile_size": (128, 136),
            "tile_stride": (112, 136),
            "positive_prompt": "positive",
            "negative_prompt": "negative",
        }
        first = build_caption_cache_key(
            input_sha256="input-a",
            captioner_identity="model-a",
            **common,
        )
        changed_input = build_caption_cache_key(
            input_sha256="input-b",
            captioner_identity="model-a",
            **common,
        )
        changed_model = build_caption_cache_key(
            input_sha256="input-a",
            captioner_identity="model-b",
            **common,
        )

        self.assertNotEqual(first, changed_input)
        self.assertNotEqual(first, changed_model)


if __name__ == "__main__":
    unittest.main()
