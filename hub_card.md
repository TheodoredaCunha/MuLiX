---
pipeline_tag: audio-classification
library_name: pytorch
tags:
- zero-shot-audio-classification
- music
- audio-text
- contrastive-learning
---

# MuLiX Text Audio

Rank English descriptions against a music clip without training a classifier.
MuLiX combines MusicConRec audio features from EnCodec with E5-base-v2 text embeddings.
The checkpoint includes both encoders and the learned projections in SafeTensors format.

## Run locally

Use Python 3.12 in a fresh environment. Download the repository including its weights.
This model uses the included Python classifier.

```bash
pip install huggingface_hub==0.36.2
hf download theodoredc/MuLiX-Text-Audio --local-dir mulix
cd mulix
pip install -r requirements.txt
python classify.py song.wav "solo acoustic piano" "distorted electric guitars and drums" "electronic dance music"
```

Reuse the same model for multiple clips in Python.

```python
from classify import MuLiX

model = MuLiX()  # use device="cuda" with a CUDA-enabled PyTorch installation
print(model.classify("song.wav", ["slow piano ballad", "fast dance music"]))
```

MuLiX reads the entire recording in consecutive ten-second segments, resamples each
to 24 kHz and mixes it to mono. Short clips and partial final segments are zero-padded.
For longer tracks, MuLiX averages normalized segment embeddings by recorded duration
and L2-normalizes the result before scoring captions. For example, the final five
seconds of a 25-second song count half as much as each full segment.
The encoder adds the music caption prompt.
Each result reports cosine similarity and a softmax score across the supplied captions
at temperature 0.07. Scores depend on the candidate set and are not calibrated probabilities.
The model will rank candidates even when none fit. No benchmark accuracy is claimed.

