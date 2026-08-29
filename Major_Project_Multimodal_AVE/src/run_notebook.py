import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import time

print("Loading notebook implement.ipynb...")
with open('implement.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

print("Starting execution of all cells (this will take 10-15 minutes on CPU)...")
ep = ExecutePreprocessor(timeout=1800, kernel_name='python3')

start_time = time.time()
try:
    ep.preprocess(nb, {'metadata': {'path': './'}})
    print("Notebook executed successfully in {:.2f} seconds!".format(time.time() - start_time))
except Exception as e:
    print("Error during notebook execution:", e)

print("Saving executed notebook...")
with open('implement.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print("Saved!")
