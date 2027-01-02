"""Thiết lập dùng chung. Chỉ notebook mới tạo thư mục kết quả."""
import os
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for parent in (ROOT, *ROOT.parents):
    cache = parent / 'runs' / 'hf-cache'
    if (cache / 'hub').is_dir():
        os.environ.setdefault('HF_HOME', str(cache))
        break

DATASET = 'Bingsu/Cat_and_Dog'
REVISION = '77396f1031920d1c116ec6d63ac397ff6aa492d3'  # khóa đúng phiên bản dataset để mọi lần chạy đọc cùng dữ liệu
SEED = 42
LABELS = ['mèo', 'chó']  # quy ước cố định: 0 = mèo, 1 = chó
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Ưu tiên đọc ảnh trong tiến trình chính trên Windows để chạy ổn định với Jupyter.
NUM_WORKERS = min(4, os.cpu_count() or 2) if os.name != 'nt' and DEVICE.type == 'cuda' else 0
USE_AMP = DEVICE.type == 'cuda'  # bật Mixed Precision FP16 trên Tensor Core của GPU
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = False  # tránh dò lại thuật toán khi kích thước batch thay đổi
else:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
PACKAGES = {p: version(p) for p in ['torch', 'torchvision', 'timm', 'datasets', 'tensorboard']}
gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'
