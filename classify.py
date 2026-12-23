"""Rank candidate captions for a music clip."""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from safetensors.torch import load_file
from transformers import EncodecConfig

from language_model import E5TextEncoder
from musicmodel.contrastive import TextAudioContrastiveModel
from musicmodel.model import AudioEncoder, Model


class MuLiX:
    def __init__(self, folder=Path(__file__).parent, device="cpu", *, no_chord_beat=False):
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text())
        self.device = device
        encoder = AudioEncoder if no_chord_beat else Model
        weights = "model_no_chord_beat.safetensors" if no_chord_beat else "model.safetensors"
        self.audio = encoder(encodec_config=EncodecConfig.from_pretrained(folder / "encodec"))
        self.model = TextAudioContrastiveModel(
            text_encoder=E5TextEncoder(folder / "e5", from_config=True),
            embedding_dim=config["embedding_dim"], temperature=config["temperature"]
        )
        modules = torch.nn.ModuleDict({"audio": self.audio, "contrastive": self.model})
        modules.load_state_dict(load_file(folder / weights), strict=True)
        modules.eval().to(device)

    def _encode_segment(self, samples, rate):
        x = torch.from_numpy(samples.T.copy())
        if rate != 24000:
            x = torchaudio.functional.resample(x, rate, 24000)
        x = x.mean(0)[:240000]
        x = torch.nn.functional.pad(x, (0, 240000 - x.numel())).to(self.device)
        a = self.audio
        z, h, *_ = a._encode_audio(x, a.encodec, a.code_embedding, a.audio_pool, a.audio_proj)
        return self.model.encode_audio(h, z)

    def _encode_track(self, path):
        total = None
        weight_sum = 0.0
        with sf.SoundFile(path) as f:
            frames = f.samplerate * 10
            for samples in f.blocks(blocksize=frames, dtype="float32", always_2d=True):
                embedding = self._encode_segment(samples, f.samplerate)
                # Give a padded tail credit only for its recorded duration.
                weight = len(samples) / frames
                if total is None:
                    if weight < 1:
                        return embedding
                    total = embedding
                else:
                    total = total + weight * embedding
                weight_sum += weight
        if total is None:
            raise ValueError("Empty audio file")
        if weight_sum == 1:
            return total
        return torch.nn.functional.normalize(total / weight_sum, dim=-1)

    @torch.inference_mode()
    def classify(self, path, labels):
        if isinstance(labels, str) or not labels or any(not s.strip() for s in labels):
            raise ValueError("Provide a list of nonempty candidate captions")
        audio = self._encode_track(path)
        text = self.model.text_projection(self.model.text_encoder(labels))
        sims = (audio @ torch.nn.functional.normalize(text, dim=-1).T)[0]
        scores = (sims / self.model.temperature).softmax(0)
        return [{"label": labels[i], "score": scores[i].item(), "cosine": sims[i].item()}
                for i in scores.argsort(descending=True).tolist()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-chord-beat", action="store_true",
                        help="Use MuLiX trained with reconstruction-only MusicConRec")
    args = parser.parse_args()
    print(json.dumps(MuLiX(device=args.device, no_chord_beat=args.no_chord_beat).classify(args.audio, args.labels), indent=2))
