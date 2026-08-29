import torch
import torch.nn.functional as F
import numpy as np
import cv2

from dataset import IMAGENET_MEAN, IMAGENET_STD, FRAME_TRANSFORM


def uniform_stride_sample_indices(total_frames, num_samples):
    if total_frames <= 0:
        return []
    segment_size = total_frames / num_samples
    indices = []
    for i in range(num_samples):
        start = int(i * segment_size)
        end   = int((i + 1) * segment_size)
        end   = min(end, total_frames)
        start = min(start, total_frames - 1)
        mid   = (start + end) // 2
        indices.append(mid)
    return indices


def load_video_frames_uniform(video_path, num_frames):
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Could not read frame count: " + video_path)

    frame_indices  = uniform_stride_sample_indices(total_frames, num_frames)
    raw_frames     = []
    transformed    = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        raw_frames.append(frame)
        transformed.append(FRAME_TRANSFORM(frame))

    cap.release()
    video_tensor = torch.stack(transformed, dim=0)
    return video_tensor, raw_frames


def aggregate_mean(frame_probabilities):
    avg_probs   = frame_probabilities.mean(dim=0)
    final_class = torch.argmax(avg_probs).item()
    confidence  = avg_probs[final_class].item()
    return final_class, confidence


def aggregate_cam_weighted(frame_probabilities, cam_heatmaps):
    frame_importance = cam_heatmaps.mean(dim=(1, 2)).cpu()

    importance_sum = frame_importance.sum()
    if importance_sum < 1e-8:
        return aggregate_mean(frame_probabilities)

    weights = frame_importance / importance_sum

    probs_cpu = frame_probabilities.cpu()
    weighted_probs = torch.zeros(probs_cpu.shape[1])
    for i in range(probs_cpu.shape[0]):
        weighted_probs += weights[i] * probs_cpu[i]

    final_class = torch.argmax(weighted_probs).item()
    confidence  = weighted_probs[final_class].item()
    return final_class, confidence


def predict_frames_inference(model, frames_tensor):
    model.eval()
    with torch.no_grad():
        logits        = model(frames_tensor)
        probabilities = F.softmax(logits, dim=1)
        predictions   = torch.argmax(probabilities, dim=1)
    return predictions, probabilities


def run_inference_mean(model, video_path, num_frames, device):
    from dataset import load_video_frames
    video_tensor, raw_frames = load_video_frames(video_path, num_frames)
    video_tensor = video_tensor.to(device)
    preds, probs = predict_frames_inference(model, video_tensor)
    final_class, confidence = aggregate_mean(probs)
    return final_class, confidence, video_tensor, raw_frames, preds, probs


def run_inference_cam_weighted(model, video_path, num_frames, device):
    from dataset   import load_video_frames
    from gradcam   import compute_gradcam

    video_tensor, raw_frames = load_video_frames_uniform(video_path, num_frames)
    video_tensor = video_tensor.to(device)

    preds, probs = predict_frames_inference(model, video_tensor)
    cam_heatmaps = compute_gradcam(model, video_tensor, target_class_indices=preds)

    final_class, confidence = aggregate_cam_weighted(probs, cam_heatmaps)
    return final_class, confidence, video_tensor, raw_frames, preds, probs, cam_heatmaps


def compute_accuracy_mean(model, eval_records, num_frames, device):
    correct = 0
    total   = 0

    for record in eval_records:
        try:
            final_class, _, _, _, _, _ = run_inference_mean(
                model, record["video_path"], num_frames, device
            )
            if final_class == record["label"]:
                correct += 1
            total += 1
        except Exception:
            pass

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total


def compute_accuracy_cam_weighted(model, eval_records, num_frames, device):
    correct = 0
    total   = 0

    for record in eval_records:
        try:
            final_class, _, _, _, _, _, _ = run_inference_cam_weighted(
                model, record["video_path"], num_frames, device
            )
            if final_class == record["label"]:
                correct += 1
            total += 1
        except Exception:
            pass

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total
