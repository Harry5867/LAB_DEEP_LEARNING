"""Đọc ảnh, kiểm tra trùng, biến đổi và gom batch."""
import hashlib
from io import BytesIO

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .config import DEVICE, NUM_WORKERS, SEED


def open_rgb(source):
    """Đọc ảnh từ PIL, đường dẫn, BytesIO hoặc dict HF; chỉnh hướng EXIF và đưa về RGB 3 kênh."""
    if isinstance(source, dict):
        source = BytesIO(source['bytes']) if source.get('bytes') else source['path']
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert('RGB'), source.mode
    with Image.open(source) as img:
        mode = img.mode
        return ImageOps.exif_transpose(img).convert('RGB'), mode


def iqr_bounds(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def image_hash(img_source):
    rgb, _ = open_rgb(img_source)
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def make_transform(data_cfg, training=False):
    size = data_cfg['input_size'][-1]  # 224
    interp = InterpolationMode(data_cfg['interpolation'])
    if training:
        # Chỉ tập train được cắt ngẫu nhiên, lật ngang và xoay nhẹ để chống học thuộc lòng
        ops = [
            T.RandomResizedCrop(size, scale=(0.8, 1.0), interpolation=interp),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
        ]
    else:
        # Validation, test và demo dùng phép biến đổi cố định để chấm điểm nhất quán
        ops = [
            T.Resize(int(size / data_cfg['crop_pct']), interpolation=interp),
            T.CenterCrop(size),
        ]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(data_cfg['mean'], data_cfg['std'])])


def unnormalize(tensor, mean, std):
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (tensor * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


class PetDataset(Dataset):
    def __init__(self, hf_split, indices, transform):
        self.hf_split = hf_split
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        item = self.hf_split[self.indices[i]]
        img, _ = open_rgb(item['image'])
        return self.transform(img), int(item['labels'])


def make_loader(hf_split, indices, data_cfg, batch_size, training=False):
    dataset = PetDataset(hf_split, indices, make_transform(data_cfg, training))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == 'cuda'),
        persistent_workers=(NUM_WORKERS > 0),
        generator=torch.Generator().manual_seed(SEED),
    )
