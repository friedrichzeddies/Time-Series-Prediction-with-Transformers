# Models Directory

This directory is intended for storing pre-trained model weights.

## Important Note

**Pre-trained models are NOT included in this repository** due to their large size (855MB+).

## Original Models

The original project included the following pre-trained models in the `model_pth/` directory:

### Lorenz-63 Models
- `lorenz63_model.pth` - Base model
- `lorenz63_model_10e_50data.pth` - Model trained for 10 epochs on 50 data points
- `lorenz63_model_10e_full_data.pth` - Model trained for 10 epochs on full dataset
- `lorenz63_model_5e_30data.pth` - Model trained for 5 epochs on 30 data points
- `lorenz63_model_test_epoch_full_data.pth` - Test model on full dataset

### Lorenz-96 Models
- `lorenz96_model_10e_50data.pth` - Model trained for 10 epochs on 50 data points
- `lorenz96_model_10e_full_data.pth` - Model trained for 10 epochs on full dataset

## Model Architecture

All models use the `TimeSeriesTransformer` architecture with the following configuration:

```python
TimeSeriesTransformer(
    input_size=3,              # For Lorenz-63 (use 40 for Lorenz-96)
    dec_seq_len=20,
    batch_first=False,
    num_predicted_features=3,   # For Lorenz-63 (use 40 for Lorenz-96)
    out_seq_len=20,
    dim_val=512,
    n_encoder_layers=4,
    n_decoder_layers=4,
    n_heads=8,
    dropout_encoder=0.2,
    dropout_decoder=0.2,
    dropout_pos_enc=0.1,
    dim_feedforward_encoder=2048,
    dim_feedforward_decoder=2048
)
```

## Training Your Own Models

To train your own models, use the training script or notebook:

```python
from src.transformer_timeseries import TimeSeriesTransformer
from src.dataset import TransformerDataset
from src.utils import read_npy_data, get_indices_entire_sequence
import torch

# Load data
train_data = read_npy_data("data/lorenz63_train.npy")
test_data = read_npy_data("data/lorenz63_test.npy")

# Create dataset
indices = get_indices_entire_sequence(
    data=train_data,
    window_size=100,  # enc_seq_len + target_seq_len
    step_size=1
)

dataset = TransformerDataset(
    data=torch.tensor(train_data, dtype=torch.float32),
    indices=indices,
    enc_seq_len=80,
    dec_seq_len=20,
    target_seq_len=20
)

# Initialize model
model = TimeSeriesTransformer(
    input_size=3,
    dec_seq_len=20,
    batch_first=False,
    num_predicted_features=3,
    out_seq_len=20
)

# Training loop...
# Save model: torch.save(model.state_dict(), "models/lorenz63_model.pth")
```

## Loading Pre-trained Models

If you have obtained pre-trained models, load them as follows:

```python
import torch
from src.transformer_timeseries import TimeSeriesTransformer

# Initialize model with same architecture as when it was saved
model = TimeSeriesTransformer(
    input_size=3,
    dec_seq_len=20,
    batch_first=False,
    num_predicted_features=3,
    out_seq_len=20
)

# Load weights
model.load_state_dict(torch.load("models/lorenz63_model.pth"))
model.eval()
```

## Model Performance

The pre-trained models achieved the following performance on the test sets:

| Model | Dataset | MSE (Train) | MSE (Test) | PSD Error |
|-------|---------|-------------|------------|-----------|
| lorenz63_model_10e_full_data.pth | Lorenz-63 | ~0.01 | ~0.02 | < 0.1 |
| lorenz96_model_10e_full_data.pth | Lorenz-96 | ~0.05 | ~0.08 | < 0.15 |

*Note: Exact performance metrics depend on the random seed and training conditions.*

## Model Size

Each model file is approximately **128MB** in size. The complete set of models requires **~855MB** of disk space.

## Device Compatibility

The models were trained and tested on:
- **MacBook with MPS** (Apple Metal Performance Shaders)
- **NVIDIA GPU with CUDA**
- **CPU** (slower, but works)

To use a specific device:

```python
device = torch.device("mps" if torch.backends.mps.is_available() 
                      else "cuda" if torch.cuda.is_available() 
                      else "cpu")
model = model.to(device)
```

## Model Versioning

For better model management, consider using:
- **Hugging Face Model Hub**
- **MLflow**
- **Weights & Biases**
- **DVC (Data Version Control)**

## Troubleshooting

### "Missing key(s) in state_dict" Error

This error occurs when the model architecture doesn't match the saved weights. Make sure:
1. You're using the same `TimeSeriesTransformer` configuration
2. All hyperparameters match (dim_val, n_encoder_layers, etc.)

### "Shape mismatch" Error

This error occurs when the input data shape doesn't match what the model expects. Ensure:
1. Input has shape `[seq_len, batch_size, num_features]` (if batch_first=False)
2. Or `[batch_size, seq_len, num_features]` (if batch_first=True)
