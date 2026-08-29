import os
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import cv2

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []


FRAME_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")


def discover_audio_files(audio_root_dir):
    if not os.path.exists(audio_root_dir):
        raise FileNotFoundError("Audio dataset not found at: " + audio_root_dir)

    class_names = sorted([
        d for d in os.listdir(audio_root_dir)
        if os.path.isdir(os.path.join(audio_root_dir, d))
        and d != "__MACOSX"
    ])
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    audio_records = []
    for class_name in class_names:
        class_dir = os.path.join(audio_root_dir, class_name)
        for fname in sorted(os.listdir(class_dir)):
            if fname.endswith(".npy"):
                audio_records.append({
                    "audio_path": os.path.join(class_dir, fname),
                    "class_name": class_name,
                    "label":      class_to_idx[class_name],
                    "file_stem":  os.path.splitext(fname)[0],
                })

    return audio_records, class_names, class_to_idx


def build_audio_lookup(audio_records):
    lookup = {}
    for record in audio_records:
        key = (record["class_name"], record["file_stem"])
        lookup[key] = record["audio_path"]
    return lookup


def discover_matched_av_records(video_root_dir, audio_root_dir,
                                audio_class_names, audio_class_to_idx,
                                extensions=VIDEO_EXTENSIONS,
                                max_videos_per_class=None):
    if not os.path.exists(video_root_dir):
        raise FileNotFoundError("Video dataset not found at: " + video_root_dir)

    audio_records, _, _ = discover_audio_files(audio_root_dir)
    audio_lookup        = build_audio_lookup(audio_records)
    audio_class_set     = set(audio_class_names)
    matched_records     = []
    unmatched_count     = 0

    for class_name in sorted(audio_class_set):
        class_video_dir = os.path.join(video_root_dir, class_name)

        if not os.path.isdir(class_video_dir):
            continue

        class_videos = sorted([
            f for f in os.listdir(class_video_dir)
            if f.lower().endswith(extensions)
        ])

        if max_videos_per_class is not None:
            class_videos = class_videos[:max_videos_per_class]

        for video_fname in class_videos:
            file_stem  = os.path.splitext(video_fname)[0]
            audio_path = audio_lookup.get((class_name, file_stem))

            if audio_path is None:
                unmatched_count += 1
                continue

            matched_records.append({
                "video_path": os.path.join(class_video_dir, video_fname),
                "audio_path": audio_path,
                "class_name": class_name,
                "label":      audio_class_to_idx[class_name],
                "file_stem":  file_stem,
            })

    print("Total matched audio-video pairs:", len(matched_records))
    print("Unmatched videos (no audio)    :", unmatched_count)

    return matched_records


def stratified_av_split(av_records, validation_ratio=0.2, seed=42):
    rng    = np.random.default_rng(seed)
    labels = sorted(set(r["label"] for r in av_records))
    train_records      = []
    validation_records = []

    for label in labels:
        class_records    = [r for r in av_records if r["label"] == label]
        indices          = np.arange(len(class_records))
        rng.shuffle(indices)
        validation_count = max(1, int(len(class_records) * validation_ratio))
        validation_ids   = set(indices[:validation_count])

        for idx, record in enumerate(class_records):
            if idx in validation_ids:
                validation_records.append(record)
            else:
                train_records.append(record)

    return train_records, validation_records


def load_mel_spectrogram(audio_path, target_shape=(128, 431)):
    mel = np.load(audio_path).astype(np.float32)

    if mel.shape[1] < target_shape[1]:
        pad_width = target_shape[1] - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mel = mel[:, :target_shape[1]]

    mel_min = mel.min()
    mel_max = mel.max()
    if mel_max - mel_min > 1e-8:
        mel = (mel - mel_min) / (mel_max - mel_min)
    else:
        mel = np.zeros_like(mel)

    return torch.from_numpy(mel).unsqueeze(0)


def load_video_frames_av(video_path, num_frames, transform=FRAME_TRANSFORM):
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        blank = np.zeros((224, 224, 3), dtype=np.uint8)
        return torch.stack([transform(blank)] * num_frames, dim=0)

    segment_size = total_frames / num_frames
    indices      = []
    for i in range(num_frames):
        start = int(i * segment_size)
        end   = min(int((i + 1) * segment_size), total_frames)
        mid   = min((start + end) // 2, total_frames - 1)
        indices.append(mid)

    transformed = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        transformed.append(transform(frame))

    cap.release()
    return torch.stack(transformed, dim=0)


class AVDataset(Dataset):
    def __init__(self, av_records, num_frames_per_video=12,
                 mel_target_shape=(128, 431),
                 video_transform=FRAME_TRANSFORM):
        self.records              = av_records
        self.num_frames_per_video = num_frames_per_video
        self.mel_target_shape     = mel_target_shape
        self.video_transform      = video_transform

        print("AVDataset initialized with", len(self.records), "samples")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]

        try:
            frames = load_video_frames_av(
                record["video_path"],
                self.num_frames_per_video,
                self.video_transform
            )
        except Exception:
            frames = torch.zeros(self.num_frames_per_video, 3, 224, 224)

        try:
            mel = load_mel_spectrogram(
                record["audio_path"], self.mel_target_shape
            )
        except Exception:
            mel = torch.zeros(1, self.mel_target_shape[0], self.mel_target_shape[1])

        label      = torch.tensor(record["label"], dtype=torch.long)
        class_name = record["class_name"]

        return frames, mel, label, class_name


def av_collate_fn(batch):
    frames_list      = []
    mel_list         = []
    labels_list      = []
    class_names_list = []

    for frames, mel, label, class_name in batch:
        frames_list.append(frames.mean(dim=0))
        mel_list.append(mel)
        labels_list.append(label)
        class_names_list.append(class_name)

    return (
        torch.stack(frames_list,  dim=0),
        torch.stack(mel_list,     dim=0),
        torch.stack(labels_list,  dim=0),
        class_names_list,
    )


def build_av_dataloaders(config, audio_class_names, audio_class_to_idx):
    av_records = discover_matched_av_records(
        video_root_dir       = config["video_dataset_path"],
        audio_root_dir       = config["audio_dataset_path"],
        audio_class_names    = audio_class_names,
        audio_class_to_idx   = audio_class_to_idx,
        max_videos_per_class = config.get("max_videos_per_class"),
    )

    train_records, validation_records = stratified_av_split(
        av_records,
        validation_ratio = config.get("validation_ratio", 0.2),
    )

    train_dataset = AVDataset(
        train_records,
        num_frames_per_video = config["num_frames_per_video"],
    )
    validation_dataset = AVDataset(
        validation_records,
        num_frames_per_video = config["num_frames_per_video"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size  = config["batch_size"],
        shuffle     = True,
        num_workers = config.get("num_workers", 2),
        collate_fn  = av_collate_fn,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size  = config["batch_size"],
        shuffle     = False,
        num_workers = config.get("num_workers", 2),
        collate_fn  = av_collate_fn,
    )

    return train_loader, validation_loader, audio_class_names, audio_class_to_idx