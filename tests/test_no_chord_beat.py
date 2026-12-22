import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
import torch
from transformers import BertConfig, BertModel, BertTokenizer

import train


class TinyCodec(torch.nn.Module):
    def encode(self, audio):
        codes = (audio[:, :, ::320] > 0).long().unsqueeze(0)
        return {"audio_codes": codes, "audio_scales": None}


class NoChordBeatTests(unittest.TestCase):
    def test_audio_text_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i, word in enumerate(["slow", "fast"]):
                name = f"{i}.wav"
                sf.write(root / name, torch.full((2400,), i - 0.5).numpy(), 24000)
                rows.append({"location": name, "main_caption": word})
            (root / "data.json").write_text(json.dumps(rows))
            (root / "labels.json").write_text("[[0], [1]]")
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nslow\nfast\n")
            BertTokenizer(vocab_file=str(vocab)).save_pretrained(root)
            BertModel(BertConfig(vocab_size=7, hidden_size=8, num_hidden_layers=1,
                                 intermediate_size=16, num_attention_heads=2),
                      add_pooling_layer=False).save_pretrained(root)
            args = train.build_parser().parse_args([
                "--no-chord-beat", "--device", "cpu", "--epochs", "1",
                "--batch-size", "2", "--max-seconds", "0.1",
                "--data", str(root / "data.json"), "--val-data", str(root / "data.json"),
                "--labels", str(root / "labels.json"), "--val-labels", str(root / "labels.json"),
                "--audio-root", tmp, "--text-model", tmp,
            ])
            with patch("musicmodel.model.EncodecModel.from_pretrained", return_value=TinyCodec()), \
                 patch("train.save_training_plot"), contextlib.chdir(root):
                weights = root / "reconstruction.pth"
                pretrained = train.AudioEncoder().state_dict()
                torch.save(pretrained, weights)
                self.assertTrue(args.no_chord_weights.endswith("best_model_reconstruction_only.pth"))
                args.no_chord_weights = str(weights)
                args.musicconrec_freeze_ratio = 0.5
                train.train(args)
            ck = torch.load(root / "checkpoints/mulix_no_chord_beat.pt", weights_only=True)
            self.assertTrue(ck["no_chord_beat"])
            self.assertEqual(ck["musicconrec_weights"], str(weights))
            torch.testing.assert_close(ck["musicconrec_model"]["code_embedding.weight"],
                                       pretrained["code_embedding.weight"])
            self.assertEqual(ck["musicconrec_freeze_ratio"], 0.5)
            keys = {k.split(".")[0] for k in ck["musicconrec_model"]}
            self.assertEqual(keys, {"code_embedding", "audio_pool", "audio_proj"})
