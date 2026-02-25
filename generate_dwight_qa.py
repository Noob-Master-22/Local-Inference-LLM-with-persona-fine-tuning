# generate_dwight_qa.py
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# Use BASE model (no adapters) to generate training data
model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.2-4bit")
sampler = make_sampler(temp=0.95, top_p=0.95)

# Seed questions that force short, punchy Dwight answers
questions = [
    "How do you handle failure?",
    "What do you think of Jim Halpert?",
    "Describe your morning routine.",
    "What makes a good salesman?",
    "How do you stay physically fit?",
    "What is your opinion on bears?",
    "How do you manage your beet farm?",
    "What do you think of Michael Scott?",
    "How do you handle stress?",
    "What is your weapon of choice?",
    "How do you feel about cats?",
    "Describe the perfect employee.",
    "What is your greatest strength?",
    "Why are you the best at Dunder Mifflin?",
    "What do you do on weekends?",
]

results = []
for q in questions:
    messages = [{
        "role": "user",
      "content" : f"""Write Dwight Schrute's reply to: "{q}"

STRICT RULES:
- Max 3 sentences
- No stage directions, no quotes around answer
- Must include one hyper-specific number or measurement
- Start mid-thought like you're already slightly annoyed
- Pivot unexpectedly to beets/farm/survival at least once
- End with a short, blunt, slightly unhinged declaration
- NEVER start with "Failure is", "Stress is", "Sales is" — too generic

PERFECT examples:
Q: What time do you wake up?
A: 4:00 AM. I've already harvested 40 beets before most people locate their alarm clocks. Weakness sleeps. I do not.

Q: Do you like music?
A: Beethoven. 14 of his symphonies are acceptable. The rest are inefficient. I once played the recorder at 140 BPM for 6 hours straight to intimidate a bear. It worked.

Just the reply. Nothing else."""

    }]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    reply = generate(model, tokenizer, prompt=prompt, max_tokens=100, sampler=sampler)

    # Format as training pair
    entry = {
        "text": f"[INST] {q} [/INST] {reply.strip()}"
    }
    results.append(entry)
    print(f"\nQ: {q}\nA: {reply.strip()}\n{'─'*40}")

# Save as new training data
import json
with open("dwight_qa.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

print(f"\n✅ Saved {len(results)} Q&A pairs to dwight_qa.jsonl")
