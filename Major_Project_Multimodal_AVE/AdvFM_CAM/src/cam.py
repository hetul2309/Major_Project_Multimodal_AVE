"""Grad-CAM helpers for CAM-guided AdvFM (ResNet50 source model).
Modes: 'cam' (top-k CAM region), 'random' (same-area random region, control), 'inverted' (lowest-CAM region, control).
"""
import torch
import torch.nn.functional as F


def gradcam(model, x, labels=None, layer=None):
    """Grad-CAM for a torchvision ResNet. x: (B,3,H,W) in the model's input space.
    labels: (B,) class ids (use the true/clean label); None -> predicted class.
    Returns (B,H,W) in [0,1]. Gradients w.r.t. the model only (no grad on x)."""
    layer = layer if layer is not None else model.layer4
    store = {}
    def fwd(m, i, o):  # tensor hook avoids full_backward_hook trouble with in-place ReLU
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))
    h1 = layer.register_forward_hook(fwd)
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            logits = model(x)
            if labels is None:
                labels = logits.argmax(1)
            score = logits.gather(1, labels.view(-1, 1)).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
    finally:
        h1.remove(); model.train(was_training)
    a, g = store["a"].detach(), store["g"].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    mn = cam.flatten(1).min(1)[0].view(-1, 1, 1)
    mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    return (cam - mn) / (mx - mn + 1e-8)


def make_mask(cam, mode="cam", keep_frac=0.3, soft=False, gamma=1.0, generator=None):
    """Turn CAM (B,H,W) into a perturbation mask (B,H,W).
    keep_frac: fraction of pixels allowed to change (same area for all modes -> fair controls).
    soft=True: weights = cam**gamma (mode 'cam') instead of a binary mask."""
    B, H, W = cam.shape
    k = max(1, int(keep_frac * H * W))
    flat = cam.flatten(1)
    if mode == "cam":
        if soft:
            return (cam ** gamma)
        idx = flat.topk(k, dim=1).indices
    elif mode == "inverted":
        idx = (-flat).topk(k, dim=1).indices
    elif mode == "random":
        r = torch.rand(flat.shape, device=cam.device, generator=generator)
        idx = r.topk(k, dim=1).indices
    elif mode == "none":
        return torch.ones_like(cam)
    else:
        raise ValueError(f"unknown mode {mode}")
    m = torch.zeros_like(flat)
    m.scatter_(1, idx, 1.0)
    return m.view(B, H, W)


def to_latent_mask(mask, size=32, smooth=True):
    """Downsample a pixel mask (B,H,W) to the VAE latent grid -> (B,1,size,size) in [0,1].
    Broadcasts over the 4 latent channels. smooth=True keeps fractional coverage."""
    m = F.adaptive_avg_pool2d(mask.unsqueeze(1), size) if smooth else F.interpolate(mask.unsqueeze(1), size=size, mode="nearest")
    return m.clamp(0, 1)


def apply_mask(delta, mask):
    """delta: (B,C,h,w) perturbation; mask: (B,1,h,w) or (B,h,w)."""
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    return delta * mask


def cam_peakiness(cam):
    """Per-image score in [0,1]: 1 = attention concentrated, 0 = spread out. Used to rank flow steps."""
    p = cam.flatten(1)
    p = p / (p.sum(1, keepdim=True) + 1e-8)
    ent = -(p * (p + 1e-8).log()).sum(1)
    return 1 - ent / torch.log(torch.tensor(float(p.shape[1])))


def select_steps(scores, k, mode="cam"):
    """scores: (T,) per-flow-step score (e.g. mean cam_peakiness of the decoded x1 estimate).
    Returns sorted list of k step indices. mode: 'cam' top-k, 'inverted' bottom-k, 'random' k random."""
    T = len(scores)
    if mode == "cam":
        idx = torch.as_tensor(scores).topk(k).indices
    elif mode == "inverted":
        idx = (-torch.as_tensor(scores)).topk(k).indices
    elif mode == "random":
        idx = torch.randperm(T)[:k]
    else:
        raise ValueError(mode)
    return sorted(idx.tolist())
