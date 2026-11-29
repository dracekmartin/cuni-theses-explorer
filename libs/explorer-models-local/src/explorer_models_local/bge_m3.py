"""BGE-M3 as an encoder in the process, set up like the setup bge-m3-semantic of experiment 05.

The registry imports this module to check parameters, so the module imports torch only when
a model loads.
"""

import gc
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, Unavailable
from explorer.models.embedding import Device, Vectors
from explorer.registry import Factory, Need
from explorer_models_local._encode import encode
from explorer_models_local.reference import check_stored_reference

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

NAME = "embed.bge-m3.v1"
MODEL = "BAAI/bge-m3"
# The revision that experiment 05 downloaded. Another revision gets a new name.
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSION = 1024
# Longer texts are cut. The model accepts 8192 tokens, experiment 05 used 512.
MAX_TOKENS = 512
_BATCH_SIZE = 32


class BgeM3Params(ConfigModel):
    """Parameters of BGE-M3. The device comes from the deployment, not from an index spec."""

    device: Device = "cpu"


class BgeM3Encoder:
    """Embeds queries and chunks alike, without prefixes, normalized to length 1."""

    def __init__(self, model: "SentenceTransformer") -> None:
        self._model = model

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        return DIMENSION

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per query."""
        return self._embed(texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per chunk."""
        return self._embed(texts)

    def _embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, DIMENSION), dtype=np.float32)
        return encode(self._model, texts, _BATCH_SIZE)


@cache
def load_model(device: Device) -> "SentenceTransformer":
    """Return BGE-M3 on the device, loaded once per process."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as err:
        raise ConfigurationError(
            "explorer-models-local is installed without torch, install it with the extra cpu "
            "or cu126"
        ) from err
    if device == "cuda" and not torch.cuda.is_available():
        raise ConfigurationError("the deployment asks for CUDA, but torch finds no GPU")
    # float16 on the GPU like experiment 05. The CPU computes float16 slowly.
    precision = torch.float16 if device == "cuda" else torch.float32
    try:
        model = SentenceTransformer(
            MODEL, device=device, revision=REVISION, model_kwargs={"dtype": precision}
        )
    except OSError as err:
        # Neither the cache of Hugging Face has the model nor the network answered.
        raise Unavailable(f"cannot load {MODEL} at {REVISION}: {err}") from err
    model.max_seq_length = MAX_TOKENS
    # Each full collection scanned the 450,000 objects of the model, 0.2 s every time.
    gc.freeze()
    return model


def build(params: BgeM3Params) -> BgeM3Encoder:
    """Return the encoder after it has given its reference outputs."""
    encoder = BgeM3Encoder(load_model(params.device))
    check_stored_reference(encoder, NAME, MODEL, REVISION)
    return encoder


FACTORY = Factory(
    params_model=BgeM3Params,
    build=build,
    contract_params=BgeM3Params(),
    needs=frozenset({Need.MODEL}),
)
