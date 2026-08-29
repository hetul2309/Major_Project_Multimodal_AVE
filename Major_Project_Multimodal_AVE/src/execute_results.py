import json

with open("result_image_generation.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        source = "".join(cell["source"])
        print(f"Executing cell {idx}...")
        
        # Strip Jupyter shell command if any
        source_clean = []
        for line in source.split("\n"):
            if line.strip().startswith("!"):
                continue
            source_clean.append(line)
            
        exec("\n".join(source_clean), globals())

print("Execution completed successfully!")
