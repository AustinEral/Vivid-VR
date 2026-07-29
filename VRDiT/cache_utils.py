import hashlib
import json
from pathlib import Path


CAPTION_CACHE_SCHEMA_VERSION = 2


def _update_file_digest(digest, path, chunk_size=8 * 1024 * 1024):
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)


def path_content_sha256(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()

    if path.is_file():
        _update_file_digest(digest, path)
        return digest.hexdigest()

    if path.is_dir():
        files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
        for candidate in files:
            digest.update(candidate.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
            _update_file_digest(digest, candidate)
        return digest.hexdigest()

    raise FileNotFoundError(path)


def path_manifest_fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()

    if path.is_file():
        candidates = [path]
        root = path.parent
    elif path.is_dir():
        candidates = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
        root = path
    else:
        raise FileNotFoundError(path)

    for candidate in candidates:
        stat = candidate.stat()
        digest.update(candidate.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")

    return digest.hexdigest()


def build_caption_cache_key(
    *,
    input_sha256,
    captioner_identity,
    segment,
    fps,
    resolution,
    tile_size,
    tile_stride,
    positive_prompt,
    negative_prompt,
):
    payload = {
        "schema_version": CAPTION_CACHE_SCHEMA_VERSION,
        "input_sha256": input_sha256,
        "captioner_identity": captioner_identity,
        "segment": segment,
        "fps": float(fps),
        "resolution": list(resolution),
        "tile_size": list(tile_size),
        "tile_stride": list(tile_stride),
        "positive_prompt": positive_prompt,
        "negative_prompt": negative_prompt,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def caption_cache_path(cache_dir, cache_key):
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    return str(Path(cache_dir) / f"{digest}.json")
