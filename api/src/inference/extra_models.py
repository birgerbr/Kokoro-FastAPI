"""Extra local Kokoro models served under their own voice names.

A fine-tune for a language Kokoro does not ship (configured in
``settings.extra_models``) is a whole model: its own weights, voicepack and
espeak language. The backend loads one on the first request for its voice,
beside the stock model, and drops it when the backend unloads.
"""

import math
import re
from typing import Dict, Iterable, Optional, Tuple

import torch
from misaki.espeak import EspeakG2P

from ..core.config import ExtraModel, settings

# KModel's parts, each a key of a Kokoro state dict
MODEL_PARTS = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")

# Weight-norm keys as torch >= 2.1's parametrize API saves them; Kokoro's
# modules expect the older weight_g / weight_v
_PARAMETRIZED = re.compile(r"\.parametrizations\.weight\.original[01]$")


class UnconvertedWeightsError(RuntimeError):
    """A weights file whose keys do not match KModel's modules one to one."""


class MixedExtraVoiceError(ValueError):
    """An extra model's voice combined with another voice's tensor."""


def extra_model(voice_name: Optional[str]) -> Optional[ExtraModel]:
    """The extra model a voice name selects, or None for a stock voice."""
    if not voice_name:
        return None
    return settings.extra_models.get(voice_name)


def extra_languages() -> set:
    """The espeak languages of the configured extra models."""
    return {model.language for model in settings.extra_models.values()}


def refuse_mixing(voice_names: Iterable[str]) -> None:
    """Raise if an extra model's voice is about to be combined or reweighted.

    Called with the names of a voice expression that needs a combined tensor.
    A voicepack only fits the model it was trained with, so a mix of an extra
    voice and a stock one has no model to speak it, and a combined tensor is
    saved under the expression, not the voice name, so even a lone weighted
    extra voice would reach the stock model.
    """
    extras = [name for name in voice_names if extra_model(name) is not None]
    if extras:
        raise MixedExtraVoiceError(
            f"voice {extras[0]!r} is a separate model and cannot be combined or weighted"
        )


class ReplacingEspeakG2P(EspeakG2P):
    """espeak G2P followed by fixed phoneme replacements.

    For a model trained on espeak's output with some symbols mapped to others.
    Without the replacement the model is handed symbols it never learned.
    """

    def __init__(self, language: str, replacements: Optional[Dict[str, str]] = None):
        super().__init__(language=language)
        self.replacements = list((replacements or {}).items())

    def __call__(self, text) -> Tuple[str, None]:
        phonemes, tokens = super().__call__(text)
        for old, new in self.replacements:
            phonemes = phonemes.replace(old, new)
        return phonemes.strip(), tokens


def load_weights_strictly(model: torch.nn.Module, path: str) -> None:
    """Load a Kokoro state dict into `model`, refusing any key that does not fit.

    KModel's own loader falls back to ``strict=False`` and logs nothing at INFO,
    so a file whose keys differ (weight-norm saved by newer torch, for one)
    loads with hundreds of weights left at their initial values and speaks
    noise. Here every part must be present and every key must match. A uniform
    ``module.`` prefix (a DataParallel save) is accepted and stripped.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise UnconvertedWeightsError(f"{path}: not a Kokoro state dict")
    absent = [part for part in MODEL_PARTS if part not in state]
    if absent:
        raise UnconvertedWeightsError(f"{path}: missing parts {absent}")
    for part, part_state in state.items():
        if part not in MODEL_PARTS:
            raise UnconvertedWeightsError(f"{path}: unknown part {part!r}")
        if part_state and all(key.startswith("module.") for key in part_state):
            part_state = {
                key.removeprefix("module."): value for key, value in part_state.items()
            }
        parametrized = [key for key in part_state if _PARAMETRIZED.search(key)]
        if parametrized:
            raise UnconvertedWeightsError(
                f"{path}: {part} has {len(parametrized)} weight-norm keys saved as "
                f"'.parametrizations.weight.original0/1' (e.g. {parametrized[0]!r}); "
                "convert the file to '.weight_g/.weight_v' before serving it"
            )
        missing, unexpected = getattr(model, part).load_state_dict(
            part_state, strict=False
        )
        if missing or unexpected:
            raise UnconvertedWeightsError(
                f"{path}: {part} has {len(missing)} missing and {len(unexpected)} "
                f"unexpected keys, e.g. {(list(missing) + list(unexpected))[:3]}"
            )


def gain_factor(model: ExtraModel) -> float:
    """The linear amplitude factor for a model's gain_db."""
    return math.pow(10.0, model.gain_db / 20.0) if model.gain_db else 1.0
