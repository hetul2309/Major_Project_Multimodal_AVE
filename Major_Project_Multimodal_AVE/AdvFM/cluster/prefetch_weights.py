# Run ONCE on the login node (has internet). Downloads everything the notebook needs into ~/.cache and ./SiT/pretrained_models.
import os, subprocess, torchvision.models as tvm, timm
from diffusers.models import AutoencoderKL
from huggingface_hub import hf_hub_download, list_repo_files
if not os.path.exists("SiT/models.py"):   # clone the SiT repo first so the weights folder lands inside it
    subprocess.run(["git", "clone", "-q", "https://github.com/willisma/SiT.git", "SiT"], check=True)
subprocess.run(["git", "checkout", "-q", "cbde832a40b153ccc79603412409da9c9b0c568c"], cwd="SiT", check=True)
for f in (tvm.vgg19, tvm.resnet50, tvm.densenet161, tvm.efficientnet_b7):
    f(weights="DEFAULT"); print("ok", f.__name__)
for n in ("vit_base_patch16_224", "swin_base_patch4_window7_224", "deit_base_patch16_224", "visformer_small"):
    timm.create_model(n, pretrained=True); print("ok", n)
AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse"); print("ok VAE")
fn = [x for x in list_repo_files("nyu-visionx/SiT-collections") if "XL" in x and "256" in x and "512" not in x and x.endswith((".pt", ".pth", ".safetensors"))]
print("SiT candidates:", fn)
p = hf_hub_download("nyu-visionx/SiT-collections", sorted(fn, key=lambda x: "SiT-XL-2-256" not in x)[0], local_dir=os.path.join("SiT", "pretrained_models")); print("ok SiT ->", p)
