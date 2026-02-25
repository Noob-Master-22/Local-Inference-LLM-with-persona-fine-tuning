# prepare_data.py
import json
import os
import random


with open("dwight_qa.jsonl", "r") as f:
    data = [json.loads(line) for line in f if line.strip()]


random.seed(42)
random.shuffle(data)

# Split 90/10 train/valid
split = int(len(data) * 0.9)
train_data = data[:split]
valid_data = data[split:]


os.makedirs("data", exist_ok=True)

with open("data/train.jsonl", "w") as f:
    for item in train_data:
  
        f.write(json.dumps({"text": item["text"]}) + "\n")

with open("data/valid.jsonl", "w") as f:
    for item in valid_data:
        f.write(json.dumps({"text": item["text"]}) + "\n")

print(f"✅ Train: {len(train_data)} | Valid: {len(valid_data)}")
print("Sample train example:")
print(train_data[0])
