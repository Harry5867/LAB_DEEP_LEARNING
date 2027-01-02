"""Chấm test, thống kê theo nhóm và dự đoán một ảnh."""
from time import perf_counter

import numpy as np
import torch
from PIL import ImageStat

from .config import DEVICE, USE_AMP
from .data import make_loader, make_transform, open_rgb


def evaluate(best_model, meta, test_data, test_idx):
    """Duyệt tập test theo đúng thứ tự ID để nối kết quả với ảnh gốc."""
    best_model.eval()
    test_loader = make_loader(test_data, test_idx, meta['cfg'], batch_size=meta['batch'], training=False)
    cm = torch.zeros(2, 2, dtype=torch.long)  # hàng: nhãn thật, cột: nhãn dự đoán
    test_records = []

    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=USE_AMP):
        pos = 0
        for x, y in test_loader:
            probs = best_model(x.to(DEVICE, non_blocking=True)).float().softmax(dim=1).cpu()
            for actual, p in zip(y.tolist(), probs):
                guess = p.argmax().item()
                cm[actual, guess] += 1
                tid = test_idx[pos]
                rgb_t, _ = open_rgb(test_data[tid]['image'])
                w, h = rgb_t.size
                gray = ImageStat.Stat(rgb_t.convert('L'))
                test_records.append({
                    'id': tid, 'actual': actual, 'pred': guess, 'score': round(p[guess].item(), 4),
                    'w': w, 'h': h, 'brightness': gray.mean[0], 'contrast': gray.stddev[0], 'ratio': w / h,
                    'short_lt_224': min(w, h) < 224,
                    'aspect_gt_2': (max(w, h) / min(w, h)) > 2.0,
                })
                pos += 1

    return cm, test_records


def summarize_errors(data, column):
    counts = data.groupby(column, observed=False)['sai'].agg(['size','sum'])
    counts.columns = ['số ảnh','số sai']
    assert counts['số ảnh'].sum() == len(data) and counts['số sai'].sum() == data['sai'].sum()
    # Nhóm rỗng không có tỉ lệ lỗi, để trống thay vì ghi 0%.
    counts['lỗi (%)'] = 100 * counts['số sai'] / counts['số ảnh'].replace(0, np.nan)
    counts['lệch (điểm %)'] = counts['lỗi (%)'] - 100 * data.sai.mean()
    return counts.rename_axis('nhóm').reset_index().assign(tiêu_chí=column)


def predict_one(image_source, *, best_model, meta):
    demo_tf = make_transform(meta['cfg'], training=False)
    t0 = perf_counter()
    try:
        img, _ = open_rgb(image_source)
    except (OSError, ValueError, TypeError):
        return {'error': 'Ảnh không đọc được hoặc sai định dạng.'}

    x = demo_tf(img).unsqueeze(0).to(DEVICE)  # [1, 3, 224, 224]
    with torch.inference_mode(), torch.amp.autocast('cuda', enabled=USE_AMP):
        probs = best_model(x).float().softmax(dim=1)[0].cpu()
    pred = probs.argmax().item()
    return {
        'label': meta['labels'][pred],
        'score': round(probs[pred].item(), 4),
        'elapsed_ms': round((perf_counter() - t0) * 1000, 2),
    }
