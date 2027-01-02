"""Huấn luyện, kiểm tra đóng băng, ghi TensorBoard và chọn checkpoint."""
import json
import random
from time import perf_counter

import pandas as pd
import torch
from timm.data import resolve_model_data_config
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from .config import (DATASET, DEVICE, LABELS, NUM_WORKERS, PACKAGES, REVISION,
                     SEED, USE_AMP, gpu_name)
from .data import make_loader
from .model import MODELS, _mymodel


criterion = nn.CrossEntropyLoss()

def latency_ms(model, data_cfg):
    """Đo độ trễ trung bình 5 lần dự đoán 1 ảnh sau 1 lần làm nóng GPU/CPU."""
    model.eval()
    dummy = torch.zeros(1, *data_cfg['input_size'], device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=USE_AMP):
        model(dummy)  # warmup
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        t0 = perf_counter()
        for _ in range(5):
            model(dummy)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
    return round((perf_counter() - t0) * 1000 / 5, 2)

def run_epoch(model, loader, optimizer=None, scaler=None, verify=False):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    verified = False

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            do_check = training and verify and not verified
            if do_check:
                assert x.ndim == 4 and x.shape[1:] == (3, 224, 224)
                assert y.dtype == torch.long and set(y.tolist()) <= {0, 1}
                head_param = next(model.head.parameters())
                frozen_param = next(p for p in model.parameters() if not p.requires_grad)
                head_before = head_param.detach().clone()
                frozen_before = frozen_param.detach().clone()

            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise ValueError('Loss không hữu hạn (NaN/Inf)!')
            assert logits.shape == (len(y), 2)

            if training:
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step_updated = (not USE_AMP) or (scaler.get_scale() >= scale_before)

            if do_check:
                # Kiểm chứng cứng: tham số đóng băng không có gradient, không đổi giá trị và BatchNorm khóa ở eval
                assert frozen_param.grad is None and torch.equal(frozen_before, frozen_param), 'Tham số đóng băng bị thay đổi!'
                assert all(
                    not m.training for m in model.modules()
                    if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters())
                ), 'Có lớp BatchNorm bị khóa nhưng vẫn ở chế độ train!'
                if step_updated:
                    assert not torch.equal(head_before, head_param), 'Lớp head mới không được cập nhật!'
                    verified = True

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)

    if training and verify:
        assert verified, 'Epoch 1 chưa xác nhận được bước cập nhật hợp lệ nào!'
    return total_loss / count, correct / count

def run_experiment(tag, arch, lr=0.001, batch_size=32, fine_tune=False, *,
                   train_data, train_ids, val_ids, run_dir, epochs, mode):
    """Huấn luyện một cấu hình và lưu epoch tốt nhất theo validation."""
    random.seed(SEED)
    torch.manual_seed(SEED)

    model = _mymodel(arch, fine_tune=fine_tune, pretrained=True).to(DEVICE)
    cfg = resolve_model_data_config(model.net)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    train_loader = make_loader(train_data, train_ids, cfg, batch_size, training=True)
    val_loader = make_loader(train_data, val_ids, cfg, batch_size, training=False)

    exp_dir = run_dir / tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / 'best.pt'

    lat_ms = latency_ms(model, cfg)
    meta = {
        'tag': tag, 'arch': arch, 'weights': MODELS[arch], 'fine_tune': fine_tune,
        'lr': lr, 'batch': batch_size, 'epochs': epochs, 'seed': SEED,
        'optimizer': 'Adam', 'loss': 'CrossEntropyLoss', 'mode': mode,
        'gpu': gpu_name, 'amp': USE_AMP, 'workers': NUM_WORKERS,
        'dataset': DATASET, 'revision': REVISION, 'labels': LABELS, 'cfg': cfg,
        'packages': PACKAGES, 'train_samples': len(train_ids), 'val_samples': len(val_ids),
        'total_params': sum(p.numel() for p in model.parameters()),
        'trainable_params': sum(p.numel() for p in trainable),
        'latency_ms': lat_ms,
    }
    (exp_dir / 'config.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_acc, best_loss, best_epoch = -1.0, float('inf'), 0
    t0 = perf_counter()

    with SummaryWriter(str(exp_dir)) as writer:
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, scaler, verify=(epoch == 1))
            va_loss, va_acc = run_epoch(model, val_loader)

            for k, v in [('epoch', epoch), ('train_loss', tr_loss), ('val_loss', va_loss),
                         ('train_acc', tr_acc), ('val_acc', va_acc)]:
                history[k].append(v)
            writer.add_scalar('Loss/train', tr_loss, epoch)
            writer.add_scalar('Loss/val', va_loss, epoch)
            writer.add_scalar('Accuracy/train', tr_acc, epoch)
            writer.add_scalar('Accuracy/val', va_acc, epoch)

            print(f'  [{tag}] ep {epoch}/{epochs} | tr_loss={tr_loss:.3f} acc={tr_acc:.2%} | va_loss={va_loss:.3f} acc={va_acc:.2%}')
            if (va_acc, -va_loss) > (best_acc, -best_loss):
                best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
                torch.save({'state_dict': model.state_dict(), 'meta': meta, 'epoch': epoch}, ckpt_path)

    seconds = round(perf_counter() - t0, 2)
    ckpt_mb = round(ckpt_path.stat().st_size / 1e6, 2)
    pd.DataFrame(history).to_csv(exp_dir / 'history.csv', index=False)
    print(f'=> [{tag}] BEST ep {best_epoch}: val_acc={best_acc:.2%}, val_loss={best_loss:.3f}, time={seconds}s, latency={lat_ms}ms, ckpt={ckpt_mb}MB\n')
    return {
        'tag': tag, 'arch': arch, 'lr': lr, 'batch': batch_size, 'fine_tune': fine_tune,
        'best_epoch': best_epoch, 'val_acc': best_acc, 'val_loss': best_loss,
        'seconds': seconds, 'latency_ms': lat_ms, 'ckpt_mb': ckpt_mb,
        'trainable_params': meta['trainable_params'], 'total_params': meta['total_params'],
        'ckpt_path': str(ckpt_path), 'history': history,
    }
