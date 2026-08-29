import json
import io
import sys

with open("sample_generation.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        source = "".join(cell["source"])
        print(f"Executing cell {idx}...")
        
        # Modify code to run inside local environment without jupyter magic
        source_clean = []
        for line in source.split("\n"):
            if line.strip().startswith("!"):
                # skip jupyter shell command in python exec
                continue
            source_clean.append(line)
            
        exec("\n".join(source_clean), globals())

print("Execution completed successfully!")
