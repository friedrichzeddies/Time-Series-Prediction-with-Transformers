# Data Directory

This directory is intended for storing time series data for the Transformer-based Time Series Prediction project.

## Data Files

The original project used the following data files (not included in the repository due to size):

- `lorenz63_on0.05_train.npy` - Training data for Lorenz-63 system
- `lorenz63_test.npy` - Test data for Lorenz-63 system
- `lorenz96_on0.05_train.npy` - Training data for Lorenz-96 system (40 dimensions)
- `lorenz96_test.npy` - Test data for Lorenz-96 system (40 dimensions)

## Data Format

All data files are NumPy arrays with shape `(num_timesteps, num_features)`:
- **Lorenz-63**: `(T, 3)` - 3 dimensional system
- **Lorenz-96**: `(T, 40)` - 40 dimensional system (default)

## Data Generation

### Option 1: Generate Lorenz-63 Data

```python
from scipy.integrate import solve_ivp
import numpy as np

def lorenz63(t, state, sigma=10, rho=28, beta=8/3):
    """Lorenz-63 system ODEs."""
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

# Generate training data
sol = solve_ivp(
    lorenz63,
    t_span=(0, 1000),
    y0=[0.0, 1.0, 1.05],
    t_eval=np.arange(0, 1000, 0.05),
    method='RK45'
)
train_data = sol.y.T
np.save('data/lorenz63_on0.05_train.npy', train_data)

# Generate test data
sol = solve_ivp(
    lorenz63,
    t_span=(1000, 1200),
    y0=train_data[-1],
    t_eval=np.arange(1000, 1200, 0.05),
    method='RK45'
)
test_data = sol.y.T
np.save('data/lorenz63_test.npy', test_data)
```

### Option 2: Generate Lorenz-96 Data

```python
from scipy.integrate import solve_ivp
import numpy as np

def lorenz96(t, state, N=40, F=8):
    """Lorenz-96 system ODEs."""
    dstate = np.zeros_like(state)
    for i in range(N):
        dstate[i] = (state[(i+1) % N] - state[(i-2) % N]) * state[(i-1) % N] - state[i] + F
    return dstate

# Generate training data
N = 40  # Number of dimensions
initial_state = np.random.randn(N) * 0.01

sol = solve_ivp(
    lambda t, y: lorenz96(t, y, N=N, F=8),
    t_span=(0, 1000),
    y0=initial_state,
    t_eval=np.arange(0, 1000, 0.05),
    method='RK45'
)
train_data = sol.y.T
np.save('data/lorenz96_on0.05_train.npy', train_data)

# Generate test data
sol = solve_ivp(
    lambda t, y: lorenz96(t, y, N=N, F=8),
    t_span=(1000, 1200),
    y0=train_data[-1],
    t_eval=np.arange(1000, 1200, 0.05),
    method='RK45'
)
test_data = sol.y.T
np.save('data/lorenz96_test.npy', test_data)
```

### Option 3: Use Different Time Step

The original data uses a time step of 0.05. To generate data with a different time step:

```python
# For time step of 0.01
t_eval = np.arange(0, 1000, 0.01)
# For time step of 0.1
t_eval = np.arange(0, 1000, 0.1)
```

## Using Your Own Data

The transformer architecture is flexible and can work with any time series data. To use your own data:

1. Ensure your data is in a NumPy array with shape `(num_timesteps, num_features)`
2. Save it as a `.npy` file
3. Update the data loading code in your notebook or script

## Data Normalization

The model expects normalized data. The original implementation uses:

```python
# Standard normalization
data = (data - data.mean(axis=0)) / data.std(axis=0)
```

## Data Splitting

The original project used an 80/20 train-test split:
- Training: First 80% of the data
- Test: Last 20% of the data

## Notes

- The Lorenz systems are chaotic, so small changes in initial conditions can lead to very different trajectories
- For reproducibility, use a fixed random seed when generating initial conditions
- The time step (dt) affects the dynamics - smaller steps capture more detail but require more computation
