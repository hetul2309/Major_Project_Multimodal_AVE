import os
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []


# DATASET_PATH = "/kaggle/input/datasets/pevogam/ucf101/UCF101/UCF-101"
DATASET_PATH = "/kaggle/input/datasets/hetulkadiya2309/ucf101-audio-mel-spectrograms"

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")

FRAME_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count


def uniform_sample_indices(total_frames, num_samples):
    if total_frames <= 0:
        return []

    if total_frames >= num_samples:
        step = total_frames / num_samples
        return [min(int(i * step), total_frames - 1) for i in range(num_samples)]

    return [
        min(idx, total_frames - 1)
        for idx in np.linspace(0, total_frames - 1, num_samples, dtype=int)
    ]


def discover_ucf101_videos(root_dir=DATASET_PATH, extensions=VIDEO_EXTENSIONS, max_videos_per_class=None):
    if not os.path.exists(root_dir):
        raise FileNotFoundError("Dataset not found at: " + root_dir)

    class_names = sorted([
        name for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    ])
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
    video_records = []

    for class_name in tqdm(class_names, desc="Discovering classes", unit="class", leave=False):
        class_dir = os.path.join(root_dir, class_name)
        class_videos = sorted([
            os.path.join(class_dir, file_name)
            for file_name in os.listdir(class_dir)
            if file_name.lower().endswith(extensions)
        ])

        if max_videos_per_class is not None:
            class_videos = class_videos[:max_videos_per_class]

        for video_path in class_videos:
            video_records.append({
                "video_path": video_path,
                "label": class_to_idx[class_name],
                "class_name": class_name,
            })

    return video_records, class_names, class_to_idx


def stratified_video_split(video_records, validation_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    labels = sorted(set(record["label"] for record in video_records))
    train_records = []
    validation_records = []

    for label in labels:
        class_records = [r for r in video_records if r["label"] == label]
        indices = np.arange(len(class_records))
        rng.shuffle(indices)

        validation_count = max(1, int(len(class_records) * validation_ratio))
        validation_ids = set(indices[:validation_count])

        for idx, record in enumerate(class_records):
            if idx in validation_ids:
                validation_records.append(record)
            else:
                train_records.append(record)

    return train_records, validation_records


def load_video_frames(video_path, num_frames, transform=FRAME_TRANSFORM):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video: " + video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Could not read frame count for: " + video_path)

    frame_indices = uniform_sample_indices(total_frames, num_frames)
    raw_frames = []
    transformed_frames = []

    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()

        if not success:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        raw_frames.append(frame)

        if transform is not None:
            transformed_frames.append(transform(frame))

    cap.release()

    video_tensor = torch.stack(transformed_frames, dim=0) if transformed_frames else None
    return video_tensor, raw_frames


def denormalize_tensor(tensor):
    mean = IMAGENET_MEAN.to(tensor.device)
    std  = IMAGENET_STD.to(tensor.device)
    return (tensor * std + mean).clamp(0, 1)


def normalize_tensor(tensor):
    mean = IMAGENET_MEAN.to(tensor.device)
    std  = IMAGENET_STD.to(tensor.device)
    return (tensor - mean) / std


class UCF101FrameDataset(Dataset):
    def __init__(self, video_records, num_frames_per_video=12, transform=FRAME_TRANSFORM, show_progress=True):
        self.video_records = video_records
        self.num_frames_per_video = num_frames_per_video
        self.transform = transform
        self.samples = []

        for record in tqdm(video_records, desc="Indexing videos", unit="video", leave=False, disable=not show_progress):
            frame_count = get_video_frame_count(record["video_path"])
            frame_indices = uniform_sample_indices(frame_count, num_frames_per_video)

            for frame_idx in frame_indices:
                self.samples.append({
                    "video_path": record["video_path"],
                    "frame_idx": frame_idx,
                    "label": record["label"],
                    "class_name": record["class_name"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cap = cv2.VideoCapture(sample["video_path"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, sample["frame_idx"])
        success, frame = cap.read()
        cap.release()

        if not success:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            frame = self.transform(frame)

        label = torch.tensor(sample["label"], dtype=torch.long)
        return frame, label, sample["class_name"]


def build_dataloaders(config):
    video_records, class_names, class_to_idx = discover_ucf101_videos(
        root_dir=config["dataset_path"],
        max_videos_per_class=config.get("max_videos_per_class"),
    )
    train_records, validation_records = stratified_video_split(
        video_records,
        validation_ratio=config.get("validation_ratio", 0.2),
    )

    train_dataset = UCF101FrameDataset(
        train_records,
        num_frames_per_video=config["num_frames_per_video"],
        transform=FRAME_TRANSFORM,
        show_progress=config.get("show_progress", True),
    )
    validation_dataset = UCF101FrameDataset(
        validation_records,
        num_frames_per_video=config["num_frames_per_video"],
        transform=FRAME_TRANSFORM,
        show_progress=config.get("show_progress", True),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 2),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config.get("num_workers", 2),
    )

    return train_loader, validation_loader, class_names, class_to_idx
