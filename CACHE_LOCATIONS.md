`./model_cache` stores Hugging Face, Torch, and NeMo models (~3 GB); it is bind-mounted and must live on bulk storage.

The lightweight image carries its exported GigaAM model (~780 MB) at `/app/models/gigaam` and TinyASR (~45 MB) at `/app/models/tinyasr`; they are part of the image, not cache mounts.
