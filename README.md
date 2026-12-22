# MuLiX training

The text encoder defaults to `intfloat/e5-base-v2`. It adds the `query:`
prefix to captions, including curriculum-conditioned captions, and uses masked
mean pooling. Use the same preprocessing at inference time.

Run training with `python main.py train`. Set `text_encoder_freeze_ratio` in
`hyperparameters.json`, or pass `--text-encoder-freeze-ratio`, to freeze a
fraction of E5's layer groups in order: embeddings, then Transformer blocks.
`0` trains all groups and `1` freezes all groups. The old
`flan_t5_freeze_ratio` config key and `--flan-t5-freeze-ratio` option remain
supported as aliases.

E5 and FLAN-T5 checkpoints have different text-encoder weights and are not
interchangeable. Train a new checkpoint after changing encoders.

## Train without chord-beat supervision

Run from the repository root with the MusicBench audio directory containing
the WAV files or the relative paths listed in the train and validation JSON.

```bash
python train.py --no-chord-beat --audio-root /path/to/MusicBench
```

This mode loads the best reconstruction-only MusicConRec checkpoint from
`Tuning Experiments 2/no chord-beat`. Copy `best_model_reconstruction_only.pth`
into `musicconrec_weights/` on the training machine or pass its path with
`--musicconrec-weights`. The file is excluded from Git. Loading is strict.
The audio encoder uses the pretrained code embeddings, attention pooling
and projection without a chord encoder, momentum copies or queues.
Both runs use the same configured audio and E5 freeze ratios.

The default checkpoint is `checkpoints/mulix_no_chord_beat.pt` with separate
metrics and plot files. Its `musicconrec_model` state loads into
`musicmodel.model.AudioEncoder`. Omit the flag for the original training run.
