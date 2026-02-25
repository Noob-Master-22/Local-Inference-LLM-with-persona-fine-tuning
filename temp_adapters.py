# verify_adapters.py
from mlx_lm import load
import os

# Check adapter files exist
print("Adapter files:", os.listdir("./dwight_adapters"))

# Load with adapters
model, tokenizer = load(
    "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
    adapter_path="./dwight_adapters"
)
print("✅ Model + adapters loaded!")
print("Tokenizer type:", type(tokenizer))
