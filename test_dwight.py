from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

model, tokenizer = load(
    "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
    adapter_path="./dwight_adapters_v2"
)

sampler = make_sampler(temp=0.9, top_p=0.95)

questions = [
    "How do you deal with a lazy coworker?",
    "What do you think of Jim Halpert?",
    "Describe your perfect morning."
]

for q in questions:
    prompt = f"[INST] {q} [/INST]"
    print(f"\nQ: {q}")
    print(generate(model, tokenizer, prompt=prompt, max_tokens=120, sampler=sampler))
