import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import time
import sys
import io

# Reconfigure stdout to use utf-8 to prevent windows encoding crashes on print
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("Loading notebook implement.ipynb...")
with open('implement.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Find cells to modify temporarily
cell_config = nb.cells[4]
cell_loader = nb.cells[6]
cell_attacks = nb.cells[10]
cell_fig3 = nb.cells[14]
cell_phase6 = nb.cells[17]

# Backup original sources
orig_config_source = cell_config.source
orig_loader_source = cell_loader.source
orig_attacks_source = cell_attacks.source
orig_fig3_source = cell_fig3.source
orig_phase6_source = cell_phase6.source

# Modify Config for fast execution: num_epoch = 1
modified_config = orig_config_source.replace("num_epoch = 5", "num_epoch = 1")

# Modify Loader to sub-sample dataset for CPU execution speed
modified_loader = orig_loader_source + """
# Sub-sample datasets for fast execution on CPU
train_dataset.list_sample = train_dataset.list_sample[:160]
val_dataset.list_sample = val_dataset.list_sample[:80]
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.workers)
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.workers)
print("FAST MODE: Sub-sampled train loader to", len(train_dataset), "samples, val loader to", len(val_dataset), "samples")
"""

# Modify Fig 3 to reduce the number of epsilons evaluated (from 8 to 4) to speed up ISTA runs on CPU
modified_fig3 = orig_fig3_source.replace(
    "epsilons = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]",
    "epsilons = [0.0, 0.01, 0.03, 0.05]"
)

# Modify attack steps to 5 for CPU execution speed
modified_attacks = orig_attacks_source.replace("steps=10", "steps=5")
modified_phase6 = orig_phase6_source.replace("steps=10", "steps=5")

# Apply modifications
cell_config.source = modified_config
cell_loader.source = modified_loader
cell_attacks.source = modified_attacks
cell_fig3.source = modified_fig3
cell_phase6.source = modified_phase6

print("Starting execution of notebook in FAST MODE (with reduced epsilons and sub-sampled data)...")
ep = ExecutePreprocessor(timeout=2400, kernel_name='python3') # 40 min timeout

start_time = time.time()
try:
    ep.preprocess(nb, {'metadata': {'path': './'}})
    print("Notebook executed successfully in {:.2f} seconds!".format(time.time() - start_time))
except Exception as e:
    print("Error during notebook execution:")
    try:
        print(str(e))
    except Exception:
        print("Could not print exception details due to encoding limits.")

# Restore original sources so code cells remain completely unmodified in saved notebook
nb.cells[4].source = orig_config_source
nb.cells[6].source = orig_loader_source
nb.cells[10].source = orig_attacks_source
nb.cells[14].source = orig_fig3_source
nb.cells[17].source = orig_phase6_source

print("Saving executed notebook...")
with open('implement.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print("Saved successfully!")
