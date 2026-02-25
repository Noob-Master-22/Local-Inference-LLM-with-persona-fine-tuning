from datasets import load_dataset
import json
import pandas as pd
import numpy as np

ds = load_dataset("plaguss/the_office_dialogs", split="train")
df = ds.to_pandas()


speaker_cols = ['speaker', 'character', 'speaker_name', 'name']
dwight_col = None
for col in speaker_cols:
    if col in df.columns:
        dwight_df = df[df[col].str.contains('Dwight', case=False, na=False)]
        if len(dwight_df) > 0:
            dwight_col = col
            print(f"Found Dwight in '{col}' column: {len(dwight_df)} lines")
            break

if dwight_col is None:

    text_cols = df.select_dtypes(include=['object']).columns
    dwight_mask = df[text_cols].astype(str).apply(lambda col: col.str.contains('Dwight', case=False, na=False)).any(axis=1)
    dwight_df = df[dwight_mask]
    print(f"Found {len(dwight_df)} Dwight lines via text search")


line_col = 'line' if 'line' in dwight_df.columns else 'dialogue' if 'dialogue' in dwight_df.columns else dwight_df.columns[0]
print(f"Using line column: {line_col}")

data = []
for _, row in dwight_df.iterrows():
    line_text = str(row[line_col])
    if pd.notna(line_text) and len(line_text.strip()) > 10:  # Quality filter
        data.append({"text": f"Dwight: {line_text}"})

print(f"Final dataset: {len(data)} examples")

with open("dwight.jsonl", "w") as f:
    for item in data:
        f.write(json.dumps(item) + "\n")


