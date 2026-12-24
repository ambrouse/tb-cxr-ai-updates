"""Model gốc chấm tốt tới đâu ở nơi cũ và ở TP.HCM (mục 3.3 của bài).

python noi_cu.py --dac-trung nguon.npz hcm.npz --goc goc.pt --ra ket-qua/viec34-noi-cu.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chay, moe

p = argparse.ArgumentParser(); p.add_argument("--dac-trung", nargs="+", required=True); p.add_argument("--goc", required=True); p.add_argument("--ra", required=True); a = p.parse_args()
ds = [np.load(t) for t in a.dac_trung]; d = {k: np.concatenate([x[k] for x in ds]) for k in ("X", "y", "bo", "tap")}
g = torch.load(a.goc, weights_only=True); m = moe.MoE(d["X"].shape[1]); m.load_state_dict(g["model"]); ng = g["nguong"]
z = moe.diem(m, torch.from_numpy(d["X"])).numpy(); y = d["y"]; ra = {"nguong": ng}
for ten, k in {"nơi cũ, tập kiểm tra": d["tap"] == "nguon_kt", "nơi cũ, TBX11K val": (d["tap"] == "nguon_kt") & (d["bo"] == "tbx"), "nơi cũ, Montgomery": d["bo"] == "montgomery", "TP.HCM": d["tap"] == "hcm"}.items():
    ra[ten] = {"anh": int(k.sum()), "lao": int(y[k].sum()), "auc": chay.auc(z[k], y[k]), "do_nhay": float((z[k & (y == 1)] >= ng).mean()), "do_dac_hieu": float((z[k & (y == 0)] < ng).mean())}
ra["tập train nơi cũ"] = {b: {"anh": int(k.sum()), "lao": int(y[k].sum())} for b in ("tbx", "shenzhen") for k in [(d["tap"] == "nguon_train") & (d["bo"] == b)]}
Path(a.ra).write_text(json.dumps(ra, ensure_ascii=False, indent=1)); print(json.dumps(ra, ensure_ascii=False))
