"""Низкоуровневый прямой проход PyTorch TabFM 1.1.0. Обновления весов нет."""

import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from fetch import CACHE, SOURCE, WEIGHTS, digest


# Веса не включены в поставку. Программа не подключается к API.
def load_net(kind, dtype=torch.bfloat16):
    sys.path.insert(0, str(SOURCE))
    from tabfm.src.pytorch.model import TabFM
    import tabfm
    from pathlib import Path

    if not Path(tabfm.__file__).resolve().is_relative_to(SOURCE):
        raise ImportError("Ожидается указанная в fetch.py версия TabFM")
    if not torch.cuda.is_available():
        raise RuntimeError("Для повторения нужен PyTorch с CUDA и доступная видеокарта.")
    folder = CACHE / kind
    fp = folder / "model.safetensors"
    if digest(fp) != WEIGHTS[kind]:
        raise ValueError(f"Контрольная сумма {fp.name} не совпадает.")
    with torch.device("meta"):
        model = TabFM(**json.loads((folder / "config.json").read_text(encoding="utf-8")))
    model.load_state_dict(load_file(str(fp)), strict=True, assign=True)
    for module in model.modules():
        if hasattr(module, "col_chunk_size"):
            module.col_chunk_size = 256
        if hasattr(module, "ffn_chunk_size"):
            module.ffn_chunk_size = 65536
    return model.eval().requires_grad_(False).to(device="cuda", dtype=dtype)


@torch.inference_mode()
def forward(model, x, y, q, classes):
    """x [b,k,d], y [b,k], q [b,m,d]. В каждом пакете своя история."""
    xt = torch.as_tensor(np.concatenate([x, q], axis=1), device="cuda", dtype=torch.float32)
    b, k = y.shape
    yn = np.concatenate([y, np.full((b, q.shape[1]), -100)], axis=1)
    yt = torch.as_tensor(yn, device="cuda", dtype=torch.float32)
    lengths = torch.full((b,), k, dtype=torch.long, device="cuda")
    logits = model(xt, yt, lengths)[:, k:].float()
    pred = logits[:, :, :classes].softmax(-1) if classes else logits[:, :, 0]
    out = pred.cpu().numpy().astype(float)
    if not np.isfinite(out).all():
        raise FloatingPointError("Нечисловой выход модели")
    return out
