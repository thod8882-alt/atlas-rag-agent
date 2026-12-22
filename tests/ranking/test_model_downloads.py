"""Offline checks for the public, pinned artifacts used by the CPU trainers."""
from pathlib import Path
from unittest import TestCase, mock

import download_model


class ModelDownloadTests(TestCase):
    def test_verified_reranker_training_weights_are_reused_without_network(self):
        with mock.patch.object(Path, "mkdir"), mock.patch.object(download_model, "verified", return_value=True) as valid, \
                mock.patch.object(download_model.requests, "get") as get, mock.patch("builtins.print"):
            download_model.install("bge-reranker-train")
        get.assert_not_called()
        names = [call.args[0].name for call in valid.call_args_list]
        self.assertCountEqual(names, ["config.json", "model.safetensors", "sentencepiece.bpe.model",
                                     "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"])
        self.assertTrue(all(call.args[0].parent.name == "base" and len(call.args[2]) == 64
                            for call in valid.call_args_list))

    def test_unknown_models_fail_before_network_or_file_changes(self):
        with mock.patch.object(Path, "mkdir") as create, mock.patch.object(download_model, "verified", return_value=True), \
                mock.patch("builtins.print"), self.assertRaisesRegex(ValueError, "Unknown"):
            download_model.install("misspelled")
        create.assert_not_called()

