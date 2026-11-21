#!/bin/bash
#SBATCH --job-name=advfm
#SBATCH --account=CHANGE_ME            # ask your department (the manual's sample uses faculty1)
#SBATCH --partition=h200-fullgpu       # or rtx6000-fullgpu; use *-mig only if you accept the smaller memory slice
#SBATCH --gres=gpu:h200:1              # rtx6000-fullgpu -> gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00                # keep SESSION_DEADLINE_HOURS in the notebook ~1 h below this
#SBATCH --output=advfm-%j.out
#SBATCH --error=advfm-%j.err

# ONE-TIME SETUP on the login node (not inside this script):
#   module load anaconda3-2025-12-2 && source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
#   conda create -n advfm python=3.11 -y && conda activate advfm
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128     # Blackwell needs CUDA 12.8+ builds
#   pip install timm diffusers lpips transformers accelerate huggingface_hub safetensors scikit-image scipy pandas matplotlib tabulate tqdm jupyter nbconvert ipykernel
#   python prefetch_weights.py     # downloads SiT / VAE / classifier weights into ~/.cache (shared with the GPU nodes)

cd $SLURM_SUBMIT_DIR
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate advfm
nvidia-smi
# results are appended to outputs_advfm/results/*.jsonl as they finish, so after a timeout just `sbatch` again and it resumes
jupyter nbconvert --to notebook --execute advfm_cluster.ipynb --output advfm_cluster_executed.ipynb --ExecutePreprocessor.timeout=-1
