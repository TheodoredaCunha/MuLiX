import torch

checkpoint = torch.load(
    "checkpoints/mulix_text_audio.pt",
    map_location="cpu",
    weights_only=True,
)

print("Checkpoint keys:")
print(checkpoint.keys())

print("\nBase text model:")
print(checkpoint["text_model"])

print("\nText encoder freeze ratio:")
print(checkpoint["text_encoder_freeze_ratio"])

print("\nModel weights:")
for name, tensor in checkpoint["model"].items():
    print(name, tensor.shape)