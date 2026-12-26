"""See what a picture shows, with a small vision model that runs on an ordinary processor.

Archives file a fort's gate, a coin in its display case and a visitor's portrait under the same place. The
model (SigLIP 2, Apache-2.0) tells them apart, and finds pictures by a description in words. It is optional:
`pip install agentmap[finds]`, and 95 MB fetched on first use; searching by words fetches another 320 MB.

Scores rank pictures against each other. They are not proof of what a picture shows.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError
from agentmap.core.http import cache_dir
from agentmap.core.picture import forget, picture

from .http import Http

_MODEL = "onnx-community/siglip2-base-patch16-224-ONNX"
_REVISION = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
_WORDS = "onnx/text_model_quantized.onnx"
_loading = threading.RLock()
_VECTORS = Path(__file__).with_name("shots.npz")

# What a picture is, for someone who wants to rebuild the place. Each kind is the best of its descriptions.
SHOTS: dict[str, tuple[str, ...]] = {
    "exterior": (
        "a photo of the outside of a building",
        "a photo of a fort or tower seen from outside",
        "a photo of a mosque or church facade",
        "a photo of a monument in a square",
        "a photo of the walls and windows of an old building",
    ),
    "street": (
        "a photo of a street with buildings",
        "a photo of a narrow old alley between houses",
        "a photo of a public square or waterfront",
        "a photo of a market street with shops",
    ),
    "aerial": ("an aerial photo of a city", "a skyline seen from high above"),
    "courtyard": ("a photo of the courtyard of a historic house",),
    "interior": (
        "a photo of the inside of a room",
        "a photo of an exhibition hall in a museum",
        "a photo of a ceiling or dome from inside",
    ),
    "detail": (
        "a close-up photo of a wooden door",
        "a close-up photo of a wall, its stone and plaster",
        "a close-up photo of architectural ornament",
    ),
    "object": (
        "a photo of a museum object in a display case",
        "a photo of an old manuscript or book page",
        "a photo of a painting hanging on a wall",
        "a photo of pottery, coins or weapons",
        "a photo of an embroidered textile with calligraphy",
        "a photo of a carpet or a curtain",
        "a photo of a globe or an old scientific instrument",
        "a photo of souvenirs and antiques for sale",
        "a photo of food",
        "a photo of a car",
    ),
    "people": (
        "a portrait photo of a person",
        "a group of people posing for the camera",
        "a crowd at an event",
        "a photo of a man sitting and working with his hands",
    ),
    "nature": ("a photo of an animal", "a photo of a plant or flower", "a photo of the empty sea or sky"),
    "plan": (
        "a scale model of a town in a museum",
        "an information panel with floor plans",
        "a street map of a town",
    ),
    "graphic": (
        "a logo or a poster with text",
        "a photo of an information panel with text and a picture",
        "a map of a country or region",
    ),
}
PLACE_SHOTS = ("exterior", "street", "aerial", "courtyard")


def _file(name: str) -> Path:
    """A model file, from the cache or fetched once."""
    url = f"https://huggingface.co/{_MODEL}/resolve/{_REVISION}/{name}"
    return Http().download(
        url, cache_dir() / "models" / "siglip2-base-224" / Path(name).name, limit=400_000_000
    )


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _session(name: str):
    with _loading:  # two threads would load the same model twice
        return _load(name)


@cache
def _load(name: str):
    return _open_model(name)


def _open_model(name: str):
    try:
        import onnxruntime
    except ImportError as e:
        raise AgentMapError("seeing what pictures show needs the extra: pip install 'agentmap[finds]'") from e
    onnxruntime.set_default_logger_severity(3)
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False  # otherwise it keeps all it ever needed
    return onnxruntime.InferenceSession(str(_file(name)), options, providers=["CPUExecutionProvider"])


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def embed(images: Sequence[Image.Image | str | Path], batch: int = 16) -> np.ndarray:
    """One unit vector per picture. Similar content gives similar vectors."""

    def pixels(image) -> np.ndarray:
        if not isinstance(image, Image.Image):
            with picture(image, 448) as opened:
                return pixels(opened)
        small = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR, reducing_gap=3)
        return (np.asarray(small, np.float32) / 127.5 - 1).transpose(2, 0, 1)

    session = _session("onnx/vision_model_quantized.onnx")
    parts = [
        session.run(
            ["pooler_output"], {"pixel_values": np.stack([pixels(i) for i in images[k : k + batch]])}
        )[0]
        for k in range(0, len(images), batch)
    ]
    return _unit(np.concatenate(parts)) if parts else np.zeros((0, 768), np.float32)


def encode(texts: Sequence[str], turn: AbstractContextManager = nullcontext()) -> np.ndarray:  # noqa: B008
    """One unit vector per description, comparable with those of pictures. Kept, as the model is large.

    `turn` is held while the model is in memory, but not while it is fetched.
    """
    said = json.dumps([_REVISION, *texts]).encode()
    note = cache_dir() / "models" / "said" / f"{hashlib.sha256(said).hexdigest()[:32]}.npy"
    if note.exists():
        return np.load(note)
    for name in (_WORDS, "tokenizer.json"):
        _file(name)
    with turn:
        vectors = _encode(texts)
        forget()  # what the model took goes back before large pictures are opened
    note.parent.mkdir(parents=True, exist_ok=True)
    part = note.with_name(f".{uuid.uuid4().hex}.npy")
    np.save(part, vectors)
    part.replace(note)
    return vectors


def _encode(texts: Sequence[str]) -> np.ndarray:
    session = _open_model(_WORDS)  # not kept: 400 MB for one sentence
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(_file("tokenizer.json")))
    if hasattr(tokenizer, "compile"):  # version 1 separates editing from encoding
        tokenizer = tokenizer.compile()
    ids = np.zeros((len(texts), 64), np.int64)  # the model was trained on exactly 64, padded with 0
    for row, text in zip(ids, texts, strict=True):
        tokens = tokenizer.encode(text.lower()).ids[:64]
        row[: len(tokens)] = tokens
    return _unit(session.run(["pooler_output"], {"input_ids": ids})[0])


@cache
def _shots() -> tuple[list[str], np.ndarray]:
    stored = np.load(_VECTORS)
    return list(stored["kinds"]), stored["vectors"].astype(np.float32)


def classify(vectors: np.ndarray) -> np.ndarray:
    """For each picture vector, its share of every kind in SHOTS, in that order; each row sums to 1."""
    kinds, known = _shots()
    logits = 117.0 * vectors @ known.T  # the model's own trained scale
    best = np.stack([logits[:, [k == n for k in kinds]].max(axis=1) for n in SHOTS], axis=1)
    share = np.exp(best - best.max(axis=1, keepdims=True))
    return share / share.sum(axis=1, keepdims=True)


def build_vectors() -> None:
    """Recompute the stored description vectors after changing SHOTS."""
    kinds, texts = zip(*[(k, t) for k, group in SHOTS.items() for t in group], strict=True)
    np.savez_compressed(_VECTORS, kinds=np.array(kinds), vectors=encode(texts).astype(np.float16))
