"""CPU 上 int8 动态量化能救回多少延迟（决定 Laya 能否进快环）。"""
import time, torch
from transformers import BertConfig, BertModel

torch.set_num_threads(16)
cfg = BertConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                 intermediate_size=4096, vocab_size=50368, max_position_embeddings=1024)
model = BertModel(cfg, add_pooling_layer=False).eval()

def bench(m, tag):
    for seq in (512, 256, 128):
        ids = torch.randint(0, 1000, (1, seq)); mask = torch.ones(1, seq, dtype=torch.long)
        with torch.no_grad():
            for _ in range(2):
                m(input_ids=ids, attention_mask=mask)
            ts = []
            for _ in range(4):
                t0 = time.perf_counter(); m(input_ids=ids, attention_mask=mask)
                ts.append((time.perf_counter()-t0)*1000)
        ts.sort()
        print(f"{tag} SEQ {seq:4d}  median {ts[len(ts)//2]:7.1f} ms", flush=True)

bench(model, "fp32")

try:
    qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8).eval()
    bench(qmodel, "int8")
except Exception as e:
    print("QUANT_ERR", type(e).__name__, str(e)[:150], flush=True)
