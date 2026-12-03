# Time Series Prediction with Transformers

**Friedrich Zeddies**
Dynamic Systems Theory & Machine Learning
_Final Project - WS2024/25_

---

## Overview

This project implements a **Transformer-based architecture for Time Series Prediction** of chaotic dynamical systems, specifically the **Lorenz-63** and **Lorenz-96** systems. The implementation is based on the architecture described in Wu et al. (2020) "Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case" and adapts it for reconstruction tasks.

<p align="center">
  <img src="assets/lorenz63_attractor.gif" alt="Lorenz63" width="500">
</p>

## Features

- PyTorch implementation of Transformer for time series forecasting/reconstruction
- Support for both Lorenz-63 (3-dimensional) and Lorenz-96 (high-dimensional) systems
- Power Spectral Density (PSD) analysis for evaluating reconstruction quality
- Flexible architecture allowing for different sequence lengths and prediction horizons
- Comprehensive evaluation and visualization tools

## Installation

### Prerequisites

- Python 3.9 or higher
- PyTorch 2.0 or higher (with CUDA support recommended for GPU acceleration)
- Mac users: PyTorch with MPS (Metal Performance Shaders) support

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd "Time Series Prediction with Transformers"

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate data (see data/README.md for details)
# Place your .npy files in the data/ directory, or generate them:
python -c "from scipy.integrate import solve_ivp; import numpy as np; \
def lorenz63(t, s, sigma=10, rho=28, beta=8/3): \
    x,y,z=s; return [sigma*(y-x), x*(rho-z)-y, x*y-beta*z]; \
sol=solve_ivp(lorenz63,(0,1000),[0,1,1.05],t_eval=np.arange(0,1000,0.05)); \
np.save('data/lorenz63_on0.05_train.npy', sol.y.T[:8000]); \
np.save('data/lorenz63_test.npy', sol.y.T[8000:])"

# Run the notebook
jupyter notebook notebooks/Zeddies_TSR.ipynb
# Then: Kernel → Restart & Run All
```

## Requirements

The project dependencies are listed in `requirements.txt`:

```
numpy>=1.21.0
torch>=2.0.0
scipy>=1.7.0
matplotlib>=3.4.0
pandas>=1.3.0
jupyter>=1.0.0
tqdm>=4.62.0
```

## Project Structure

```
Time Series Prediction with Transformers/
├── README.md                    # This file
├── LICENSE                      # License information
├── .gitignore                   # Git ignore patterns
├── requirements.txt             # Python dependencies
├── src/                         # Source code
│   ├── __init__.py
│   ├── dataset.py               # Dataset handling for transformer models
│   ├── inference.py             # Inference utilities
│   ├── positional_encoder.py    # Positional encoding implementation
│   ├── psd.py                   # Power Spectral Density analysis
│   ├── transformer_timeseries.py # Transformer model implementation
│   └── utils.py                 # Utility functions
├── notebooks/                   # Jupyter notebooks
│   └── Zeddies_TSR.ipynb         # Main workflow notebook
├── docs/                        # Documentation
│   ├── Zeddies_TSR.pdf          # Full project report
│   └── Zeddies_Transformer_Summary.pdf  # Summary of results
├── data/                        # Data directory (empty by default)
│   └── README.md                # Data generation instructions
└── models/                      # Model directory (empty by default)
    └── README.md                # Model usage instructions
```

## Quick Start

### Using the Jupyter Notebook

The easiest way to get started is to open the provided Jupyter notebook:

```bash
cd notebooks
jupyter notebook Zeddies_Time Series Prediction.ipynb
```

The notebook contains the complete workflow including:
- Data loading and preprocessing
- Model configuration and training
- Evaluation and visualization
- PSD analysis

### Programmatic Usage

```python
import torch
from src.transformer_timeseries import TimeSeriesTransformer
from src.dataset import TransformerDataset
from src.utils import read_npy_data, get_indices_entire_sequence

# Load data
data = read_npy_data("data/lorenz63_train.npy")

# Create dataset
indices = get_indices_entire_sequence(
    data=data,
    window_size=100,
    step_size=1
)

dataset = TransformerDataset(
    data=torch.tensor(data, dtype=torch.float32),
    indices=indices,
    enc_seq_len=80,
    dec_seq_len=20,
    target_seq_len=20
)

# Initialize model
model = TimeSeriesTransformer(
    input_size=3,  # Lorenz-63 has 3 dimensions
    dec_seq_len=20,
    batch_first=False,
    num_predicted_features=3,
    out_seq_len=20,
    dim_val=512,
    n_encoder_layers=4,
    n_decoder_layers=4,
    n_heads=8
)

# Training loop would go here...
```

## Data

### Lorenz Systems

This project uses two chaotic dynamical systems:

1. **Lorenz-63**: A 3-dimensional system exhibiting the butterfly effect
2. **Lorenz-96**: A higher-dimensional system (typically 40 dimensions) used in atmospheric modeling

### Data Generation

To generate your own Lorenz system data:

```python
from scipy.integrate import solve_ivp
import numpy as np

def lorenz63(t, state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

# Generate trajectory
sol = solve_ivp(lorenz63, (0, 100), [0, 1, 1.05], t_eval=np.arange(0, 100, 0.01))
trajectory = sol.y.T
```

### Pre-generated Data

The original project used pre-generated `.npy` files:
- `lorenz63_on0.05_train.npy` - Training data for Lorenz-63
- `lorenz63_test.npy` - Test data for Lorenz-63
- `lorenz96_on0.05_train.npy` - Training data for Lorenz-96
- `lorenz96_test.npy` - Test data for Lorenz-96

**Note**: These files are not included in the repository due to their size. See the [Data Preparation](#data-preparation) section for instructions on obtaining or generating this data.

## Data Preparation

To use this project, you need to generate or obtain the Lorenz system data:

1. **Option A: Generate your own data** (Recommended)
   - Use the `generate_lorenz.py` script (coming soon)
   - Or implement the ODE solvers as shown above

2. **Option B: Use pre-generated data**
   - Contact the author for access to the original `.npy` files
   - Or generate equivalent data using the parameters in the notebook

3. **Option C: Use different data**
   - The architecture is flexible and can work with any time series data
   - Just ensure your data is in the correct format (2D array: [timesteps, features])

## Model Architecture

The transformer model consists of:

1. **Input Layer**: Maps input features to the model dimension (d_model)
2. **Positional Encoder**: Adds positional information to the input sequences
3. **Encoder**: Stack of transformer encoder layers
4. **Decoder**: Stack of transformer decoder layers
5. **Output Layer**: Maps back to the predicted feature space

### Key Parameters

| Parameter          | Description                   | Default Value     |
| ------------------ | ----------------------------- | ----------------- |
| `input_size`       | Number of input features      | 3 (for Lorenz-63) |
| `dec_seq_len`      | Decoder input sequence length | 20                |
| `dim_val`          | Model dimension (d_model)     | 512               |
| `n_encoder_layers` | Number of encoder layers      | 4                 |
| `n_decoder_layers` | Number of decoder layers      | 4                 |
| `n_heads`          | Number of attention heads     | 8                 |
| `dropout_encoder`  | Encoder dropout rate          | 0.2               |
| `dropout_decoder`  | Decoder dropout rate          | 0.2               |

## Training

The training process involves:

1. Creating sequences with the `TransformerDataset` class
2. Using the `generate_square_subsequent_mask` function for attention masks
3. Training with standard PyTorch training loops

### Example Training Script

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.transformer_timeseries import TimeSeriesTransformer
from src.dataset import TransformerDataset
from src.utils import generate_square_subsequent_mask

# Configuration
batch_size = 32
learning_rate = 0.001
num_epochs = 100

# Device
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# Model
model = TimeSeriesTransformer(...).to(device)

# Optimizer and loss
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.MSELoss()

# DataLoader
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for src, trg, trg_y in dataloader:
        src, trg, trg_y = src.to(device), trg.to(device), trg_y.to(device)
        
        # Create masks
        tgt_mask = generate_square_subsequent_mask(
            dim1=trg.size(0),
            dim2=trg.size(0),
            device=device
        )
        src_mask = generate_square_subsequent_mask(
            dim1=trg.size(0),
            dim2=src.size(0),
            device=device
        )
        
        # Forward pass
        output = model(src, trg, src_mask, tgt_mask)
        
        # Compute loss
        loss = criterion(output, trg_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
```

## Inference

Use the `run_encoder_decoder_inference` function from `inference.py`:

```python
from src.inference import run_encoder_decoder_inference

model.eval()
with torch.no_grad():
    # src should be your input sequence
    # forecast_window is how many steps to predict
    predictions = run_encoder_decoder_inference(
        model=model,
        src=src,
        forecast_window=50,
        batch_size=1,
        device=device,
        batch_first=False
    )
```

## Evaluation

### Metrics

The project uses several evaluation metrics:

1. **Mean Squared Error (MSE)**: Standard regression metric
2. **Power Spectral Density Error**: Measures how well the frequency spectrum is preserved
3. **Trajectory Visualization**: 3D plots for Lorenz-63

### PSD Analysis

The `psd.py` module provides functions for Power Spectral Density analysis:

```python
from src.psd import power_spectrum_error, get_average_spectrum

# Compute PSD error between true and generated sequences
psd_error = power_spectrum_error(x_gen, x_true)

# Get average spectrum
spectrum = get_average_spectrum(data)
```

## Results

For detailed results, see:
- `docs/Zeddies_Time Series Prediction.pdf` - Full project report with all results
- `docs/Zeddies_Transformer_Summary.pdf` - Summary of key findings

### Key Findings

- The transformer architecture successfully reconstructs both Lorenz-63 and Lorenz-96 systems
- PSD analysis shows good preservation of frequency characteristics
- The model performs well even with limited training data
- Attention mechanisms capture important temporal dependencies

## References

### Scientific Papers

The implementation is based on the following papers:

1. **Wu, N., Green, B., Ben, X., O'banion, S.** (2020). *Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case*. arXiv:2001.08317 [cs, stat].
   - Available at: http://arxiv.org/abs/2001.08317

2. **Vaswani, A. et al.** (2017). *Attention Is All You Need*. arXiv:1706.03762 [cs].
   - Available at: http://arxiv.org/abs/1706.03762

### BibTeX

```bibtex
@article{wu2020deep,
  title={Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case},
  author={Wu, Nicholas and Green, Ben and Ben, Xing and O'banion, Sam},
  journal={arXiv preprint arXiv:2001.08317},
  year={2020}
}

@article{vaswani2017attention,
  title={Attention Is All You Need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and Kaiser, Lukasz and Polosukhin, Illia},
  journal={arXiv preprint arXiv:1706.03762},
  year={2017}
}
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is licensed under the **MIT License** - see the `LICENSE` file for details.

## Contact

For questions or inquiries, please contact Friedrich Zeddies.

---

*Last updated: February 2025*
