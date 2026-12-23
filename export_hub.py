import json
import shutil
import tempfile
from pathlib import Path

import torch
import soundfile as sf
from transformers import AutoConfig, AutoTokenizer, EncodecConfig
from safetensors.torch import save_file
from classify import MuLiX

root = Path(__file__).resolve().parent
out = root / "checkpoints" / "hub"
out.mkdir(exist_ok=True)
ck = torch.load(root / "checkpoints/mulix_text_audio.pt", map_location="cpu", weights_only=True)
for name in ["classify.py", "language_model.py", "langauge_model.py", "musicmodel/model.py",
             "musicmodel/chordbeat_encoder.py", "musicmodel/projection.py",
             "musicmodel/attention_weighted_pooling.py", "musicmodel/contrastive.py"]:
    (out / name).parent.mkdir(exist_ok=True)
    shutil.copyfile(root / name, out / name)
AutoConfig.from_pretrained(ck["text_model"]).save_pretrained(out / "e5")
AutoTokenizer.from_pretrained(ck["text_model"]).save_pretrained(out / "e5")
EncodecConfig.from_pretrained("facebook/encodec_24khz").save_pretrained(out / "encodec")
(out / "config.json").write_text(json.dumps(dict(text_model=ck["text_model"],
    embedding_dim=ck["embedding_dim"], temperature=0.07, sample_rate=24000, max_seconds=10), indent=2))
save_file({f"{prefix}.{key}": value.contiguous() for prefix, part in
           [("audio", "musicconrec_model"), ("contrastive", "model")]
           for key, value in ck[part].items()}, out / "model.safetensors")
shared = (ck["text_model"], ck["embedding_dim"])
del ck
second = root / "checkpoints/mulix_no_chord_beat.pt"
if second.exists():
    ck = torch.load(second, map_location="cpu", weights_only=True)
    if ck.get("no_chord_beat") is not True or (ck["text_model"], ck["embedding_dim"]) != shared:
        raise ValueError("Expected a no-chord-beat checkpoint matching the shared text and embedding config")
    save_file({f"{prefix}.{key}": value.contiguous() for prefix, part in
               [("audio", "musicconrec_model"), ("contrastive", "model")]
               for key, value in ck[part].items()}, out / "model_no_chord_beat.safetensors")
    del ck

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "tone.wav"
    tone = torch.sin(torch.arange(176000) * (2 * torch.pi * 440 / 16000))
    sf.write(path, torch.stack([tone, tone], 1).numpy(), 16000)
    for no_chord_beat in ([False, True] if second.exists() else [False]):
        classifier = MuLiX(out, no_chord_beat=no_chord_beat)
        result = classifier.classify(path, ["solo piano", "rock music", "a steady high tone"])
        print(no_chord_beat, result)
        assert len(result) == 3 and abs(sum(r["score"] for r in result) - 1) < 1e-5
        del classifier
shutil.copyfile(root / "hub_card.md", out / "README.md")
(out / "requirements.txt").write_text("\n".join(line for line in (root / "requirements.txt").read_text().splitlines()
    if line.split("==")[0] in {"torch","torchaudio","transformers","soundfile","huggingface_hub","safetensors","numpy"}) + "\n")
