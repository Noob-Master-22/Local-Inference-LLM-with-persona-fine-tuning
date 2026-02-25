from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.2-4bit")


print("Test vanilla Mistral:")
sampler = make_sampler(temp=0.8, top_p=0.95)

response = generate(
    model=model,
    tokenizer=tokenizer,
    prompt="Explain beets.",
    max_tokens=100,
    sampler=sampler
)
print(response)