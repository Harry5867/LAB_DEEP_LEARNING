"""Kiến trúc, trọng số ImageNet và khôi phục mô hình đã học."""
import timm
import torch
from torch import nn

from .config import DEVICE


MODELS = {
    'resnet18': 'resnet18.tv_in1k',
    'vgg16': 'vgg16.tv_in1k',
    'densenet121': 'densenet121.tv_in1k',
}

class _mymodel(nn.Module):
    def __init__(self, arch, fine_tune=False, pretrained=True):
        super().__init__()
        self.net = timm.create_model(MODELS[arch], pretrained=pretrained)
        self.net.requires_grad_(False)  # khóa toàn bộ trọng số cũ
        self.net.reset_classifier(2)  # thay lớp cuối từ 1000 lớp -> 2 lớp (mèo, chó)
        self.head = self.net.get_classifier()
        self.head.requires_grad_(True)  # mở khóa riêng lớp phân loại mới

        if fine_tune and arch != 'resnet18':
            raise ValueError('Thí nghiệm fine-tune chỉ mở layer4 của resnet18.')
        self.fine_tune = fine_tune
        if fine_tune:
            self.net.layer4.requires_grad_(True)
        self.eval()  # bảo vệ thống kê BatchNorm ngay từ lần chạy thử đầu tiên

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()  # ép toàn bộ backbone đã khóa đứng yên ở eval()
        if mode:
            self.head.train()
            if self.fine_tune:
                self.net.layer4.train()
        return self

    def forward(self, x):
        return self.net(x)  # trả về logits thô [batch, 2]


def restore(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    info = ckpt['meta']
    restored = _mymodel(info['arch'], fine_tune=info['fine_tune'], pretrained=False).to(DEVICE)
    restored.load_state_dict(ckpt['state_dict'])
    restored.eval()
    return restored, info, ckpt['epoch']
