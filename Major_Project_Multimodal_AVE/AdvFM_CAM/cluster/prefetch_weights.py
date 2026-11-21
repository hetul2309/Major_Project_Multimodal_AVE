"""Check (and fetch if missing) every weight the CAM notebook needs.
Run on the LOGIN node (has internet). Compute nodes are offline (HF_HUB_OFFLINE=1).
Safe to re-run: already cached files are not downloaded again."""
import os, torch, torchvision, timm, lpips
from torchvision.models import ResNet50_Weights

def ok(name, fn):
    try:
        fn(); print("OK   ", name)
    except Exception as e:
        print("FAIL ", name, "->", repr(e)[:150])

# Source model: must be V1 (the notebook's classifier), not "DEFAULT" (= V2)
ok("resnet50 IMAGENET1K_V1", lambda: torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1))
# Target models (same as AdvFM eval)
ok("vgg19", lambda: torchvision.models.vgg19(weights="IMAGENET1K_V1"))
ok("densenet161", lambda: torchvision.models.densenet161(weights="IMAGENET1K_V1"))
for n in ["tf_efficientnet_b7.ns_jft_in1k", "vit_base_patch16_224", "swin_base_patch4_window7_224",
          "deit_base_patch16_224", "visformer_small"]:
    ok(n, lambda n=n: timm.create_model(n, pretrained=True))
# LPIPS (AlexNet backbone)
ok("lpips alex", lambda: lpips.LPIPS(net="alex"))
# SD-VAE + SiT-XL/2 (already cached from the AdvFM run; only re-downloaded if missing)
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
ok("sd-vae-ft-ema", lambda: AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema"))
ok("SiT-XL-2-256.pt", lambda: hf_hub_download("nyu-visionx/SiT-collections", "SiT-XL-2-256.pt"))
print("\nIf any FAIL: fix on the login node (HF_HUB_OFFLINE must be unset here), then re-run.")