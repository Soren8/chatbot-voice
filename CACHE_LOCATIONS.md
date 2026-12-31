`./model_cache` stores Hugging Face, Torch, and NeMo models (~3 GB); it is bind-mounted and must live on bulk storage.

The lightweight image carries its exported GigaAM model (~780 MB) at `/app/models/gigaam`; it is part of the image, not a cache mount.
