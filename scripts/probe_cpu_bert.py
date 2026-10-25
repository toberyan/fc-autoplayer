"""实测 CPU 上 421M 级编码器（BERT-large 规模）的推理延迟。

不下载权重：用同规模随机初始化模型测纯计算量，延迟与真实权重同量级。
目的：判断 Laya 在本机（无 CUDA、无 XPU）能否满足 FC 的决策频率。
"""
import time, torch
from transformers import BertConfig, BertModel

torch.set_num_threads(16)

# BERT-large: 24 层 / hidden 1024 / 335M 参数，与 Laya 的 ModernBERT-large(421M) 同量级
cfg = BertConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                 intermediate_size=4096, vocab_size=50368, max_position_embeddings=1024)
model = BertModel(cfg, add_pooling_layer=False).eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"PARAMS {n_params/1e6:.0f}M  threads={torch.get_num_threads()}", flush=True)

for seq in (512, 256, 128):
    ids = torch.randint(0, 1000, (1, seq))
    mask = torch.ones(1, seq, dtype=torch.long)
    with torch.no_grad():
        for _ in range(2):  # warmup
            model(input_ids=ids, attention_mask=mask)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            model(input_ids=ids, attention_mask=mask)
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print(f"SEQ {seq:4d}  median {ts[len(ts)//2]:7.1f} ms   min {ts[0]:7.1f} ms", flush=True)

# 多问题批处理不增加序列长度（Laya 一次前向答多问），但 decider head 有额外一层
print("NOTE Laya 的决策头再加 2 层 transformer + option scoring，约 +10~15%", flush=True)
