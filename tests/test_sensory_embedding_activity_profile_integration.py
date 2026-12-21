"""End-to-end coverage for real sensory embedding profiling."""

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from perception.audio import SelfSupervisedAudioEncoder
from perception.vision import SelfSupervisedVisionEncoder
from evaluation.sensory_embedding_activity_profile import profile_checkpoint


def _save_checkpoint(path, model, config, training=None):
    torch.save(
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "model_config": config,
            "training": training or {},
        },
        path,
    )


def test_profile_checkpoint_runs_real_vision_preprocessing_and_encoder(tmp_path):
    cv2 = pytest.importorskip("cv2")
    config = {"embedding_dim": 8, "image_size": 16}
    model = SelfSupervisedVisionEncoder(**config)
    checkpoint = tmp_path / "vision.pt"
    _save_checkpoint(checkpoint, model, config)

    samples = tmp_path / "images"
    samples.mkdir()
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[:, :, 1] = 127
    assert cv2.imwrite(str(samples / "frame.png"), image)

    report = profile_checkpoint(
        modality="vision",
        checkpoint_path=checkpoint,
        input_root=samples,
        device_name="cpu",
        max_samples=4,
        batch_size=2,
    )

    assert report["modality"] == "vision"
    assert report["device"] == "cpu"
    assert report["activity"]["sample_count"] == 1
    assert report["activity"]["feature_count"] == 8
    assert report["samples"] == [str(samples / "frame.png")]


def test_profile_checkpoint_runs_real_audio_preprocessing_and_encoder(tmp_path):
    config = {"embedding_dim": 8, "window_samples": 256}
    model = SelfSupervisedAudioEncoder(**config)
    checkpoint = tmp_path / "audio.pt"
    _save_checkpoint(
        checkpoint,
        model,
        config,
        {"sample_rate_hz": 16000, "objective": "test"},
    )

    samples = tmp_path / "audio"
    samples.mkdir()
    waveform = (np.sin(np.linspace(0, 8 * np.pi, 512)) * 12000).astype(np.int16)
    wav_path = samples / "sample.wav"
    wavfile.write(wav_path, 16000, waveform)

    report = profile_checkpoint(
        modality="audio",
        checkpoint_path=checkpoint,
        input_root=samples,
        device_name="cpu",
        max_samples=4,
        batch_size=2,
    )

    assert report["modality"] == "audio"
    assert report["device"] == "cpu"
    assert report["activity"]["sample_count"] == 1
    assert report["activity"]["feature_count"] == 8
    assert report["training_metadata"]["sample_rate_hz"] == 16000
    assert report["samples"] == [str(wav_path)]
