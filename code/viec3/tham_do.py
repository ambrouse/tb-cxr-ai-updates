"""Phân tích thăm dò, nghĩ ra SAU khi đã xem kết quả chính nên chỉ để mô tả, không để kết luận.

1. Hai cách chưng cất so với train lại toàn bộ (kế hoạch chỉ so cách của ta với từng cách).
2. Người bị mất có phải là người sát ngưỡng của model gốc không.
3. Điểm mới còn giống điểm của model gốc tới đâu, và AUC tính trong từng phần kiểm tra (nghĩ ra sau khi có kết quả LoRA).

python tham_do.py ket-qua/viec34     -> ket-qua/viec34-tham-do.json   (đọc thêm ket-qua/viec34-lora.npz nếu có)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chay


def tinh(kq, boot=chay.BOOT):
    y = kq["y"] == 1; n = int(y.sum()); W = np.random.default_rng(chay.HAT).multinomial(n, np.full(n, 1 / n), boot).astype(float); ra = {}
    kt = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    for muc, bc in kq["cu"].items():
        cu = bc[y].astype(float); P = {c: b[:, y].astype(float) for c, b in kq["moi"][muc].items()}; o = {"so_voi_toan_bo": {}, "theo_diem_cu": {}}
        mat = {c: (cu * (1 - p)).mean(0) for c, p in P.items()}; bat = {c: p.mean(0) for c, p in P.items()}
        for c in P:
            if c in ("lwf", "fd", "nhanh", "lora"):
                a, b = mat[c] - mat["toan_bo"], bat[c] - bat["toan_bo"]
                o["so_voi_toan_bo"][c] = {"chenh_mat": float(100 * a.sum() / cu.sum()), "chenh_mat_ktc": kt(100 * (W @ a) / (W @ cu)),
                                          "chenh_do_nhay": float(100 * b.mean()), "chenh_do_nhay_ktc": kt(100 * (W @ b) / n)}
        z = kq["diem_cu"][y]; k = cu == 1; giua = np.median(z[k])  # chia đôi người bệnh model gốc bắt được, theo điểm của model gốc
        for c in P:
            o["theo_diem_cu"][c] = {t: {"nguoi": int(g.sum()), "mat": float(mat[c][g].sum())} for t, g in (("nua_thap", k & (z < giua)), ("nua_cao", k & (z >= giua)))}
        ra[muc] = o
    return ra


def giong_diem_cu(kq):
    """Tương quan hạng (Spearman) với điểm model gốc, và AUC. Tính trong từng phần kiểm tra rồi lấy trung bình qua phần và seed:
    mỗi phần có một model riêng, thang điểm khác nhau, nên gộp điểm 5 phần lại thì AUC thấp hơn thật."""
    def hang(x):
        h = np.unique(x, return_inverse=True)[1]; c = np.bincount(h); return (np.cumsum(c) - (c - 1) / 2)[h]
    y, zc = kq["y"], kq["diem_cu"]; T = [kq["phan"] == f for f in np.unique(kq["phan"])]
    return {c: {"tuong_quan_hang": float(np.mean([np.corrcoef(hang(z[t]), hang(zc[t]))[0, 1] for z in Z for t in T])),
                "auc_trong_phan": float(np.mean([chay.auc(z[t], y[t]) for z in Z for t in T]))} for c, Z in ({"model_goc": zc[None]} | kq["diem"]).items()}


if __name__ == "__main__":
    d = np.load(sys.argv[1] + ".npz"); diem = {k[5:]: d[k] for k in d.files if k.startswith("diem_") and k != "diem_cu"}
    if (tep := Path(sys.argv[1] + "-lora.npz")).exists():
        l = np.load(tep); assert np.array_equal(l["ma"], d["ma"]) and np.array_equal(l["phan"], d["phan"]); diem["lora"] = l["diem"]
    kq = chay.danh_dau({"y": d["y"], "phan": d["phan"], "nguong": float(d["nguong"]), "diem_cu": d["diem_cu"], "diem": diem})
    ra = tinh(kq); giong = giong_diem_cu(kq); Path(sys.argv[1] + "-tham-do.json").write_text(json.dumps(ra | {"giong_diem_cu": giong}, ensure_ascii=False, indent=1))
    for muc, o in ra.items():
        print(muc)
        for c, v in o["so_voi_toan_bo"].items():
            print(f"  {c} - toan_bo: mat {v['chenh_mat']:.1f} {np.round(v['chenh_mat_ktc'], 1)} | nhay {v['chenh_do_nhay']:.1f} {np.round(v['chenh_do_nhay_ktc'], 1)}")
        for c, v in o["theo_diem_cu"].items():
            print(f"  {c}: nua diem thap mat {v['nua_thap']['mat']:.1f}/{v['nua_thap']['nguoi']}, nua diem cao mat {v['nua_cao']['mat']:.1f}/{v['nua_cao']['nguoi']}")
    for c, v in giong.items():
        print(f"{c}: tuong quan hang voi model goc {v['tuong_quan_hang']:.3f}, AUC trong tung phan {v['auc_trong_phan']:.3f}")
