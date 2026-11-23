#!/bin/bash
#SBATCH --job-name=advfm_cam_v2
#SBATCH --account=f201991007
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=advfm_cam_v2-%j.out
#SBATCH --error=advfm_cam_v2-%j.err

cd $SLURM_SUBMIT_DIR
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate advfm

export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi
# results are appended to outputs_advfm_cam_v2/results/*.jsonl, so after a timeout just sbatch again and it resumes
jupyter nbconvert --to notebook --execute advfm_cam_cluster_v2.ipynb --output advfm_cam_cluster_v2_executed.ipynb --ExecutePreprocessor.timeout=-1
