"""CPU characterization of explicit environment-based voice settings."""

import unittest

from src.settings import (
    DEFAULT_STT_MODEL_ID,
    LIGHTWEIGHT_STT_MODEL_ID,
    resolve_device,
    resolve_settings,
)


class TestDeviceResolution(unittest.TestCase):
    def test_cpu_without_cuda_resolves_to_cpu(self):
        device = resolve_device(env={}, cuda_available=lambda: False)

        self.assertEqual(device, "cpu")

    def test_cuda_without_visible_devices_resolves_to_first_gpu(self):
        device = resolve_device(env={}, cuda_available=lambda: True)

        self.assertEqual(device, "cuda:0")

    def test_cuda_with_visible_devices_uses_value_verbatim(self):
        device = resolve_device(
            env={"CUDA_VISIBLE_DEVICES": "2"}, cuda_available=lambda: True
        )

        self.assertEqual(device, "cuda:2")


class TestStartupDefaults(unittest.TestCase):
    def test_empty_env_resolves_documented_defaults(self):
        settings = resolve_settings(env={}, cuda_available=lambda: True)

        self.assertEqual(settings.tts_provider, "kokoro")
        self.assertEqual(settings.default_voice, "af_heart")
        self.assertEqual(settings.stt_model_id, LIGHTWEIGHT_STT_MODEL_ID)
        self.assertEqual(settings.device, "cpu")
        self.assertEqual(settings.kokoro_sample_rate, 24000)
        self.assertEqual(settings.parakeet_sample_rate, 16000)

    def test_environment_overrides_are_used_and_provider_lowercased(self):
        settings = resolve_settings(
            env={
                "VOICE_MODE": "quality",
                "STT_MODEL_ID": "custom/stt-model",
                "TTS_PROVIDER": "Fish",
                "TTS_VOICE": "bf_emma",
            },
            cuda_available=lambda: False,
        )

        self.assertEqual(settings.stt_model_id, "custom/stt-model")
        self.assertEqual(settings.tts_provider, "fish")
        self.assertEqual(settings.default_voice, "bf_emma")


class TestLightweightMode(unittest.TestCase):
    @staticmethod
    def _no_probe():
        raise AssertionError("lightweight mode must not touch CUDA")

    def test_resolves_to_cpu_without_probing_cuda(self):
        settings = resolve_settings(
            env={"VOICE_MODE": "Lightweight", "CUDA_VISIBLE_DEVICES": "0"},
            cuda_available=self._no_probe,
        )

        self.assertEqual(settings.mode, "lightweight")
        self.assertEqual(settings.device, "cpu")
        self.assertEqual(settings.stt_model_id, "ai-sage/GigaAM-Multilingual-v2")
        self.assertEqual(settings.stt_language, "auto")
        self.assertEqual(settings.cpu_threads, 4)

    def test_language_threads_and_model_directory_are_configurable(self):
        settings = resolve_settings(
            env={
                "VOICE_MODE": "lightweight",
                "STT_LANGUAGE": "EN",
                "STT_MODEL_DIR": "/models/x",
                "VOICE_CPU_THREADS": "2",
            },
            cuda_available=self._no_probe,
        )

        self.assertEqual(settings.stt_language, "en")
        self.assertEqual(settings.stt_model_dir, "/models/x")
        self.assertEqual(settings.cpu_threads, 2)

    def test_tinyasr_is_selected_by_name_and_defaults_to_english(self):
        settings = resolve_settings(
            env={"STT_MODEL": "TinyASR", "STT_LANGUAGE": "auto"},
            cuda_available=self._no_probe,
        )

        self.assertEqual(settings.stt_model, "tinyasr")
        self.assertEqual(settings.stt_model_id, "dkaraush/tinyasr")
        self.assertEqual(settings.stt_model_dir, "/app/models/tinyasr")
        self.assertEqual(settings.stt_language, "en")

    def test_gigaam_is_the_default_model_and_unknown_models_are_refused(self):
        settings = resolve_settings(env={}, cuda_available=self._no_probe)

        self.assertEqual(settings.stt_model, "gigaam")
        self.assertEqual(settings.stt_model_dir, "/app/models/gigaam")
        with self.assertRaisesRegex(ValueError, "STT_MODEL"):
            resolve_settings(env={"STT_MODEL": "whisper"}, cuda_available=self._no_probe)

    def test_lightweight_is_the_default_and_other_modes_are_refused(self):
        settings = resolve_settings(env={}, cuda_available=self._no_probe)

        self.assertEqual(settings.mode, "lightweight")
        with self.assertRaisesRegex(ValueError, "VOICE_MODE"):
            resolve_settings(env={"VOICE_MODE": "fast"}, cuda_available=lambda: False)
        with self.assertRaisesRegex(ValueError, "VOICE_CPU_THREADS"):
            resolve_settings(env={"VOICE_MODE": "lightweight", "VOICE_CPU_THREADS": "0"})


class TestQualityMode(unittest.TestCase):
    def test_resolves_to_parakeet_on_the_gpu(self):
        settings = resolve_settings(
            env={"VOICE_MODE": "quality"}, cuda_available=lambda: True
        )

        self.assertEqual(settings.mode, "quality")
        self.assertEqual(settings.stt_model_id, DEFAULT_STT_MODEL_ID)
        self.assertEqual(settings.device, "cuda:0")


if __name__ == "__main__":
    unittest.main()
