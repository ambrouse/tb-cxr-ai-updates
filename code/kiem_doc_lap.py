"""Đếm lại từ điểm đã lưu, viết độc lập với chay.py: vòng lặp thường, nhãn lấy thẳng từ CSV, bootstrap bằng cách rút từng người.

python code/kiem_doc_lap.py [ket-qua/viec34 | ket-qua/viec34-lan-luot]     (đọc thêm <tệp>-lora.npz nếu có; thoát 1 nếu có chỗ sai)
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
goc = str(Path(__file__).resolve().parent.parent) + "/"
tep = sys.argv[1] if len(sys.argv) > 1 else "ket-qua/viec34"
d = dict(np.load(goc + tep + ".npz")); k = json.load(open(goc + tep + ".json"))
if os.path.exists(goc + tep + "-lora.npz"):
    e = np.load(goc + tep + "-lora.npz"); assert list(e["ma"]) == list(d["ma"]) and list(e["phan"]) == list(d["phan"]); d["diem_lora"] = e["diem"]
nhan = {r["pid"].strip(): int(r["xpert_result"]) for r in csv.DictReader(open(goc + "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", encoding="utf-8-sig"))}
ma, phan, zc, ng = [str(m) for m in d["ma"]], d["phan"], d["diem_cu"], float(d["nguong"]); n = len(ma)
assert len(set(ma)) == n == len(nhan) and set(phan) == set(range(5))
print("moi phan (nguoi, lao):", [(int((phan == f).sum()), sum(nhan[ma[i]] for i in range(n) if phan[i] == f)) for f in range(5)])
def top(z, ds, so): return set(sorted(ds, key=lambda i: (-z[i], i))[:so])
r = np.random.default_rng(99); sai = 0; ben = [i for i in range(n) if nhan[ma[i]] == 1]; rut = [r.choice(len(ben), len(ben)) for _ in range(4000)]
for muc in ("chinh", "phu"):
    cu = set(); so = {}
    for f in range(5):
        ds = [i for i in range(n) if phan[i] == f]
        b = {i for i in ds if zc[i] >= ng} if muc == "chinh" else top(zc, ds, round(len(ds) * 1568 / 2708)); so[f] = len(b); cu |= b
    o = k[muc]; assert o["model_goc"]["xet_nghiem"] == len(cu) and o["model_goc"]["bat"] == sum(nhan[ma[i]] for i in cu)
    L = {}
    for c in o["cach"]:
        Z = d["diem_" + c]; mat, them, xn = [], [], []; pm = np.zeros(len(ben)); pb = np.zeros(len(ben))
        for z in Z:
            moi = set()
            for f in range(5): moi |= top(z, [i for i in range(n) if phan[i] == f], so[f])
            mat.append(sum(1 for i in ben if i in cu and i not in moi)); them.append(sum(1 for i in ben if i not in cu and i in moi)); xn.append(len(moi))
            pm += [i in cu and i not in moi for i in ben]; pb += [i in moi for i in ben]
        v = o["cach"][c]; ok = abs(np.mean(mat) - v["mat"]) < 1e-9 and abs(np.mean(them) - v["them"]) < 1e-9 and set(xn) == {len(cu)}; sai += not ok
        L[c] = pm / len(Z); C = np.array([i in cu for i in ben], float); b = [100 * L[c][j].sum() / C[j].sum() for j in rut]
        print(muc, f"{c:13s}", "khop" if ok else "SAI", "tung seed mat", mat, "them", them, "| KTC tinh lai", np.percentile(b, [2.5, 97.5]).round(1), "file", np.round(v["mat_ktc"], 1))
    for c in [c for c in ("fd", "lwf", "ngau_nhien", "lora") if c in L]:
        e = [100 * (L["cua_ta"][j] - L[c][j]).sum() / C[j].sum() for j in rut]; print("   cua_ta -", c, np.percentile(e, [2.5, 97.5]).round(1), "file", np.round(o["so_sanh"][f"cua_ta - {c}"]["chenh_mat_ktc"], 1))
print("so cho sai:", sai); sys.exit(bool(sai))
