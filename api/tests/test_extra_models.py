"""Extra local models keyed by voice name (settings.extra_models)."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch import nn

from api.src.core.config import ExtraModel, settings
from api.src.inference import extra_models
from api.src.inference.extra_models import (
    MixedExtraVoiceError,
    ReplacingEspeakG2P,
    UnconvertedWeightsError,
    load_weights_strictly,
    refuse_mixing,
)
from api.src.inference.kokoro_v1 import KokoroV1, _espeak_word_timestamps


@pytest.fixture
def extra_voice(monkeypatch, tmp_path):
    """One extra model, `xx_test`, with a voicepack on disk."""
    voice = tmp_path / "voice.pt"
    torch.save(torch.full((4, 1, 8), 0.5), voice)
    spec = ExtraModel(
        weights=str(tmp_path / "weights.pth"),
        voice=str(voice),
        language="de",
        phoneme_replacements={"ʏ": "y"},
        gain_db=-6.0,
    )
    monkeypatch.setattr(settings, "extra_models", {"xx_test": spec})
    return spec


# --- routing --------------------------------------------------------------


class _FakePipeline:
    """Stands in for KPipeline: records calls, yields one espeak result."""

    def __init__(self, model, g2p=None, phonemes="ab cd", graphemes="hei du"):
        self.model = model
        self.g2p = g2p
        self.calls = []
        self._result = SimpleNamespace(
            audio=torch.ones(8),
            tokens=None,
            graphemes=graphemes,
            phonemes=phonemes,
            pred_dur=torch.tensor([4, 4, 4, 4, 4, 4, 0]),
            output=None,
        )

    def __call__(self, text, voice, speed, model):
        self.calls.append((text, model))
        yield self._result


async def test_extra_voice_speaks_with_its_own_model(extra_voice):
    backend = KokoroV1()
    backend._model = MagicMock(name="stock")
    extra = _FakePipeline(MagicMock(name="extra", vocab=None))
    backend._extra_pipelines["xx_test"] = extra

    with patch.object(backend, "_get_pipeline") as stock_pipeline:
        chunks = [
            chunk
            async for chunk in backend.generate(
                "hei du", ("xx_test", extra_voice.voice), lang_code="x"
            )
        ]

    stock_pipeline.assert_not_called()
    assert extra.calls == [("hei du", extra.model)]
    # gain_db=-6 is applied to the model's output
    assert np.allclose(chunks[0].audio, math.pow(10, -6 / 20))


async def test_stock_voice_never_reaches_an_extra_model(extra_voice, tmp_path):
    backend = KokoroV1()
    backend._model = MagicMock(name="stock")
    stock = _FakePipeline(backend._model)
    voice = tmp_path / "af_test.pt"
    torch.save(torch.ones(4, 1, 8), voice)

    with patch.object(backend, "_get_pipeline", return_value=stock) as get:
        with patch.object(backend, "_load_extra_pipeline") as load_extra:
            chunks = [
                c
                async for c in backend.generate(
                    "x", ("af_test", str(voice)), lang_code="a"
                )
            ]

    get.assert_called_once_with("a")
    load_extra.assert_not_called()
    assert stock.calls == [("x", backend._model)]
    assert np.allclose(chunks[0].audio, 1.0)  # no gain on the stock model


async def test_extra_model_loads_once_with_its_language(extra_voice, monkeypatch):
    backend = KokoroV1()
    backend._model = MagicMock(name="stock")
    backend._device = "cpu"
    backend._config_path = "/stock/config.json"
    kmodel = MagicMock(name="KModel")
    kmodel.return_value.eval.return_value.cpu.return_value = MagicMock(name="extra")
    pipeline = MagicMock(name="KPipeline")
    strict = MagicMock()
    monkeypatch.setattr("api.src.inference.kokoro_v1.KModel", kmodel)
    monkeypatch.setattr("api.src.inference.kokoro_v1.KPipeline", pipeline)
    monkeypatch.setattr("api.src.inference.kokoro_v1.load_weights_strictly", strict)
    monkeypatch.setattr(
        "api.src.inference.kokoro_v1.ReplacingEspeakG2P",
        lambda language, replacements: ("g2p", language, replacements),
    )

    first = await backend._select_pipeline("xx_test", "x")
    second = await backend._select_pipeline("xx_test", "x")

    kmodel.assert_called_once_with(
        repo_id=settings.model_repo_id,
        config="/stock/config.json",
        model=extra_voice.weights,
    )
    strict.assert_called_once_with(kmodel.return_value, extra_voice.weights)
    assert first[0] is second[0] is pipeline.return_value
    assert pipeline.return_value.g2p == ("g2p", "de", {"ʏ": "y"})

    backend.unload()
    assert backend._extra_pipelines == {}


async def test_espeak_subclass_gets_word_times(extra_voice):
    """The word-time path checks isinstance, so a G2P subclass still gets times."""
    backend = KokoroV1()
    backend._model = MagicMock(name="stock")
    g2p = ReplacingEspeakG2P.__new__(ReplacingEspeakG2P)
    extra = _FakePipeline(MagicMock(name="extra", vocab=None), g2p=g2p)
    backend._extra_pipelines["xx_test"] = extra

    chunks = [
        c
        async for c in backend.generate(
            "hei du", ("xx_test", extra_voice.voice), return_timestamps=True
        )
    ]

    words = [(w.word, w.start_time, w.end_time) for w in chunks[0].word_timestamps]
    assert words == [("hei", 0.1, 0.3), ("du", 0.4, 0.6)]


# --- word times when the vocab drops a phoneme -----------------------------


def test_word_times_skip_phonemes_the_vocab_drops():
    """KModel drops 'X' before predicting, so it has no duration of its own.

    pred_dur: BOS, a, b, ' ', c, d, EOS (no entry for X). Counting X would
    shift 'du' one phoneme late.
    """
    vocab = {"a": 1, "b": 2, "c": 3, "d": 4, " ": 5}
    pred_dur = torch.tensor([4, 4, 4, 4, 4, 8, 0])

    times = _espeak_word_timestamps("hei du", "aXb cd", pred_dur, vocab=vocab)

    assert [(w.word, w.start_time, w.end_time) for w in times] == [
        ("hei", 0.1, 0.3),
        ("du", 0.4, 0.7),
    ]


def test_word_times_without_vocab_misalign_after_a_dropped_phoneme():
    """The control: the same input without the vocab is the old behaviour."""
    pred_dur = torch.tensor([4, 4, 4, 4, 4, 8, 0])
    times = _espeak_word_timestamps("hei du", "aXb cd", pred_dur)
    assert [(w.word, w.start_time) for w in times] != [("hei", 0.1), ("du", 0.4)]


# --- the unconverted-weights guard -----------------------------------------


class _TinyKModel(nn.Module):
    """KModel's five parts, small; the decoder carries a weight-normed conv."""

    def __init__(self):
        super().__init__()
        self.bert = nn.Linear(2, 2)
        self.bert_encoder = nn.Linear(2, 2)
        self.predictor = nn.Linear(2, 2)
        self.text_encoder = nn.Linear(2, 2)
        self.decoder = nn.Module()
        self.decoder.conv = nn.utils.weight_norm(nn.Conv1d(2, 2, 1))
        self.decoder.norm = nn.InstanceNorm1d(2, affine=True)


def _state(model):
    return {
        part: getattr(model, part).state_dict() for part in extra_models.MODEL_PARTS
    }


def test_converted_weights_load(tmp_path):
    source, target = _TinyKModel(), _TinyKModel()
    path = tmp_path / "w.pth"
    torch.save(_state(source), path)

    load_weights_strictly(target, str(path))

    assert torch.equal(target.bert.weight, source.bert.weight)
    assert torch.equal(target.decoder.conv.weight_v, source.decoder.conv.weight_v)


def test_dataparallel_prefix_is_accepted(tmp_path):
    source, target = _TinyKModel(), _TinyKModel()
    state = {
        part: {f"module.{k}": v for k, v in sd.items()}
        for part, sd in _state(source).items()
    }
    path = tmp_path / "w.pth"
    torch.save(state, path)

    load_weights_strictly(target, str(path))

    assert torch.equal(target.predictor.weight, source.predictor.weight)


def test_parametrized_weight_norm_keys_are_refused(tmp_path):
    """The newer-torch save that KModel's own loader skips without a word."""
    state = _state(_TinyKModel())
    decoder = dict(state["decoder"])
    decoder["conv.parametrizations.weight.original0"] = decoder.pop("conv.weight_g")
    decoder["conv.parametrizations.weight.original1"] = decoder.pop("conv.weight_v")
    state["decoder"] = decoder
    path = tmp_path / "w.pth"
    torch.save(state, path)

    with pytest.raises(UnconvertedWeightsError, match="weight-norm keys"):
        load_weights_strictly(_TinyKModel(), str(path))


def test_missing_keys_are_refused(tmp_path):
    """InstanceNorm affine weights left out of a save would stay at their init."""
    state = _state(_TinyKModel())
    state["decoder"] = {
        k: v for k, v in state["decoder"].items() if not k.startswith("norm.")
    }
    path = tmp_path / "w.pth"
    torch.save(state, path)

    with pytest.raises(UnconvertedWeightsError, match="2 missing"):
        load_weights_strictly(_TinyKModel(), str(path))


def test_missing_part_is_refused(tmp_path):
    state = _state(_TinyKModel())
    del state["predictor"]
    path = tmp_path / "w.pth"
    torch.save(state, path)

    with pytest.raises(UnconvertedWeightsError, match="missing parts"):
        load_weights_strictly(_TinyKModel(), str(path))


# --- voices, mixing, language ----------------------------------------------


async def test_extra_voice_is_listed_and_resolved(extra_voice):
    from api.src.inference.voice_manager import VoiceManager

    manager = VoiceManager()
    with patch("api.src.core.paths.list_voices", return_value=["af_heart"]):
        assert await manager.list_voices() == ["af_heart", "xx_test"]
    assert await manager.get_voice_path("xx_test") == extra_voice.voice


def test_mixing_an_extra_voice_is_refused(extra_voice):
    with pytest.raises(MixedExtraVoiceError, match="xx_test"):
        refuse_mixing(["af_heart", "xx_test"])
    refuse_mixing(["af_heart", "af_bella"])  # stock mixes are untouched


async def test_process_voices_refuses_an_extra_mix(extra_voice):
    from api.src.routers.openai_compatible import process_and_validate_voices

    service = MagicMock()
    with pytest.raises(ValueError, match="cannot be combined"):
        await process_and_validate_voices(
            "af_heart+xx_test", service, available_voices=["af_heart", "xx_test"]
        )
    assert (
        await process_and_validate_voices(
            "xx_test", service, available_voices=["af_heart", "xx_test"]
        )
        == "xx_test"
    )


async def test_weighted_extra_voice_is_refused_in_the_service(extra_voice, monkeypatch):
    from api.src.services.tts_service import TTSService

    monkeypatch.setattr(settings, "voice_weight_normalization", False)
    service = TTSService()
    service._voice_manager = MagicMock()
    with pytest.raises(MixedExtraVoiceError):
        await service.get_voices_path("xx_test(0.5)")


def test_extra_language_passes_the_request_validator(extra_voice):
    from api.src.structures.schemas import _known_lang_code

    assert _known_lang_code("de") == "de"
    with pytest.raises(ValueError, match="unsupported lang_code"):
        _known_lang_code("qq")


def test_extra_models_parse_from_the_environment(monkeypatch):
    from api.src.core.config import Settings

    monkeypatch.setenv(
        "EXTRA_MODELS",
        '{"xx_test": {"weights": "/w.pth", "voice": "/v.pt", "language": "de", "gain_db": -6.0}}',
    )
    parsed = Settings().extra_models
    assert parsed["xx_test"].language == "de"
    assert parsed["xx_test"].gain_db == -6.0
    assert parsed["xx_test"].phoneme_replacements == {}


def test_replacing_g2p_maps_phonemes():
    """Real espeak-ng: the replacement is applied to its output."""
    plain = extra_models.EspeakG2P(language="de")("Hütte")[0]
    replaced = ReplacingEspeakG2P("de", {"ʏ": "y"})("Hütte")[0]
    assert "ʏ" in plain
    assert replaced == plain.replace("ʏ", "y")
