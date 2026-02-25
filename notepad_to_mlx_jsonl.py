# notepad_to_mlx_jsonl.py
import re, json, random, os

INPUT_PATH = "dwight_notepad.txt"
OUT_DIR = "data"
TRAIN_NAME = "train.jsonl"
VALID_NAME = "valid.jsonl"
VALID_FRAC = 0.1
SEED = 42

def normalize(s: str) -> str:
    s = s.strip()
    # Remove leading Dwight label if present
    s = re.sub(r'^\s*Dwight:\s*', '', s, flags=re.IGNORECASE)
    # Remove wrapping quotes if the whole answer is quoted
    if (len(s) >= 2) and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "“") or (s[0] == s[-1] == "”")):
        s = s[1:-1].strip()
    # Collapse excessive whitespace
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# Split into blocks by Q:
chunks = re.split(r'\n(?=Q:\s*)', text)
pairs = []

for ch in chunks:
    ch = ch.strip()
    if not ch.startswith("Q:"):
        continue

    m_q = re.search(r'^Q:\s*(.+?)\s*$', ch, flags=re.MULTILINE)
    m_a = re.search(r'\nA:\s*(.+)$', ch, flags=re.DOTALL)
    if not m_q or not m_a:
        continue

    q = normalize(m_q.group(1))
    a = normalize(m_a.group(1))

    # Basic quality filters
    if len(q) < 3 or len(a) < 10:
        continue

    # Mistral instruct-style text sample
    sample = {"text": f"[INST] {q} [/INST] {a}"}
    pairs.append(sample)

# Deduplicate by question (keep first occurrence)
seen = set()
deduped = []
for p in pairs:
    # Extract question from the [INST] block
    q = re.search(r'\[INST\]\s*(.*?)\s*\[/INST\]', p["text"]).group(1).strip().lower()
    if q in seen:
        continue
    seen.add(q)
    deduped.append(p)

random.seed(SEED)
random.shuffle(deduped)

n_valid = max(1, int(len(deduped) * VALID_FRAC))
valid = deduped[:n_valid]
train = deduped[n_valid:]

os.makedirs(OUT_DIR, exist_ok=True)
train_path = os.path.join(OUT_DIR, TRAIN_NAME)
valid_path = os.path.join(OUT_DIR, VALID_NAME)

with open(train_path, "w", encoding="utf-8") as f:
    for ex in train:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

with open(valid_path, "w", encoding="utf-8") as f:
    for ex in valid:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print(f"Saved {len(train)} train + {len(valid)} valid examples to ./{OUT_DIR}/")
