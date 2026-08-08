# Hugging Face Hub Storage Integration

This module provides storage adapters for saving and loading checkpoints to/from Hugging Face Hub.

## Features

- Automatic checkpoint upload during training
- Local and remote storage management
- Checkpoint cleanup (keep N most recent)
- Model card upload
- SafeFileHandler support

## Installation

```bash
pip install huggingface_hub safetensors
```

## Quick Start

### 1. Configure Storage

```python
from tepid_h1 import HuggingFaceStorageConfig

config = HuggingFaceStorageConfig(
    repo_id="your-username/tepid-h1-checkpoints",
    token="hf_xxxxx",  # Or set HF_TOKEN env var
    save_interval=100,  # Upload every 100 steps
    max_keep=5,  # Keep only 5 most recent
)
```

### 2. Use in Training

```python
from tepid_h1 import HuggingFaceStorage
from tepid_h1.checkpoint_manager import RemoteCheckpointManager

# Create manager
manager = RemoteCheckpointManager(
    local_dir="./checkpoints",
    hf_config=config,
    upload_interval=100,
)

# Save checkpoint
result = manager.save(
    path="checkpoints/step_100.pt",
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    step=100,
    metadata={"loss": 0.5},
)

if result["uploaded"]:
    print(f"Uploaded to: {result['hf_url']}")
```

### 3. Load Checkpoint

```python
# Load latest
step, metadata = manager.load(model=model, optimizer=optimizer)

# Load specific step
step, metadata = manager.load(model=model, step=100)
```

## CLI Usage

```bash
# Save checkpoint
python -m tepid_h1.cli save-checkpoint \
    --checkpoint checkpoints/step_100.pt \
    --repo-id your-username/tepid-h1 \
    --token $HF_TOKEN

# Upload model card
python -m tepid_h1.cli upload-model-card \
    --repo-id your-username/tepid-h1 \
    --card README.md
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | Hugging Face API token |
| `HF_HOME` | Cache directory (default: ~/.cache/huggingface) |

## Repository Structure

```
your-username/tepid-h1
├── README.md              # Model card
├── checkpoints/
│   ├── step_100.pt        # Checkpoint at step 100
│   ├── step_200.pt        # Checkpoint at step 200
│   └── metadata_step_100.json
└── config.json            # Model config
```

## Security Notes

- Never commit your HF token to Git
- Use environment variables or `.env` files
- Tokens should have `write` scope for uploads

## Limitations

- Single file size limit: 4GB (use safetensors for large models)
- Upload speed depends on your internet connection
- Rate limits apply (check HF docs for details)
