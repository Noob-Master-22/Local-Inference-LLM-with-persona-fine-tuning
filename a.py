import mlx_lm
import inspect
print("mlx_lm version:", mlx_lm.__version__)

# Check what generate_step actually accepts
from mlx_lm.generate import generate_step
print("\ngenerate_step signature:")
print(inspect.signature(generate_step))
