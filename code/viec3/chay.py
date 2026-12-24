"""Việc 3 (mức nhiễu) và Việc 4 (so các cách cập nhật) trên file đặc trưng.

python chay.py --dac-trung nguon.npz hcm.npz --csv <CSV Dryad> --goc goc.pt --ra ket-qua/viec34
python chay.py ... --ra ket-qua/viec34-lan-luot --lan-luot      # phân tích phụ, theo hệ máy
python chay.py --ra ket-qua/viec34 --gop ket-qua/lora.npz       # thêm LoRA vào bảng
"""
import argparse, csv, json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import moe

HAT, SEEDS, SO_PHAN, SO_TRONG, BOOT = 20261222, (1, 2, 3, 4, 5), 5, 4, 10_000
TI_LE_PHU = 1568 / 2708
CACH = ("toan_bo", "lwf", "fd", "nhanh", "cua_ta")


def chia(nhom, so, seed):
    """Chia người thành `so` phần, cân theo nhom."""
    r = np.random.default_rng(seed); ra = np.empty(len(nhom), int); lech = 0
    for g in np.unique(nhom):
        j = r.permutation(np.flatnonzero(nhom == g)); ra[j] = (np.arange(len(j)) + lech) % so; lech += len(j)
    return ra


def bao_top(z, k):
    """Báo đúng k người điểm cao nhất; điểm bằng nhau thì theo thứ tự cố định."""
    b = np.zeros(len(z), bool); b[np.argsort(-np.asarray(z), kind="stable")[:k]] = True
    return b


def nguong_do_nhay(z, y, muc=0.9):
    """Ngưỡng cao nhất vẫn đạt độ nhạy >= muc."""
    s = np.sort(z[y == 1])[::-1]
    return float(s[int(np.ceil(muc * len(s))) - 1])


def dem(b_cu, b_moi, y):
    p = y == 1
    return int((~b_cu & b_moi & p).sum()), int((b_cu & ~b_moi & p).sum())


def chon_cau_hinh(cach, goc, X, y, nguong, nhom, seed=1):
    """Kiểm tra chéo bên trong tập học. Trả về (cấu hình, danh sách expert hoặc None, nhật ký)."""
    trong = chia(nhom, SO_TRONG, HAT + 1); yn = y.numpy(); nk = []

    def thu(lam):
        """lam(X_học, y_học) -> model. Cộng số được thêm và bị mất qua các phần trong."""
        them = mat = 0
        for f in range(SO_TRONG):
            h, k = torch.from_numpy(trong != f), torch.from_numpy(trong == f)
            zc = moe.diem(goc, X[k]).numpy(); bc = zc >= nguong
            t, l = dem(bc, bao_top(moe.diem(lam(X[h], y[h]), X[k]).numpy(), int(bc.sum())), yn[trong == f])
            them += t; mat += l
        return them, mat
    xep = {}
    if cach == "cua_ta":
        for lr in moe.LRS:
            tung = [thu(lambda a, b, e=e: moe.cn_expert(goc, a, b, lr, [e], seed)) for e in range(len(goc.cg))]
            xep[lr] = [] if max(t - l for t, l in tung) <= 0 else \
                sorted(range(len(tung)), key=lambda e: (-(tung[e][0] - tung[e][1]), tung[e][1], e))
            nk.append({"lr": lr, "tung_expert_them_mat": tung})
    for ch in moe.CAU_HINH[cach]:
        if cach == "cua_ta":
            chon = xep[ch["lr"]][:ch["m"]]
            t, l = thu(lambda a, b: moe.cn_expert(goc, a, b, ch["lr"], chon, seed)) if chon else (0, 0)
        else:
            chon, (t, l) = None, thu(lambda a, b: moe.HAM[cach](goc, a, b, ch, seed, nguong))
        nk.append({**ch, "chon": chon, "them": t, "mat": l})
    tot = min((x for x in nk if "them" in x), key=lambda x: (-(x["them"] - x["mat"]), x["mat"]))
    return {k: tot[k] for k in ("lr", "vong", "lam", "m") if k in tot}, tot["chon"], nk


def lay_goc(Xs, ys, Xk, yk, tep=None):
    """Model gốc và ngưỡng của nó. Có tệp thì đọc lại, để mọi cách (kể cả LoRA) xuất phát từ đúng một model."""
    if tep and Path(tep).exists():
        d = torch.load(tep, weights_only=True); m = moe.MoE(Xs.shape[1]); m.load_state_dict(d["model"])
        return m.eval().requires_grad_(False), d["nguong"]
    m = moe.model_goc(Xs, ys, 0); nguong = nguong_do_nhay(moe.diem(m, Xk).numpy(), yk.numpy())
    if tep:
        torch.save({"model": m.state_dict(), "nguong": nguong}, tep)
    return m, nguong


def mot_phan(f, goc, nguong, Xh, yh, nhom_h, phan, seeds, cach, buoc, luong=None):
    """Một phần kiểm tra: chọn cấu hình, cập nhật qua từng bước, chấm người của phần đó."""
    if luong:
        torch.set_num_threads(luong)
    hoc, k = phan != f, torch.from_numpy(phan == f); assert not (hoc & k.numpy()).any()
    so_bao = int((moe.diem(goc, Xh[torch.from_numpy(hoc)]).numpy() >= nguong).sum())
    ten = tuple(cach) + (("ngau_nhien",) if "cua_ta" in cach else ())
    Z = {c: np.full((len(seeds), int(k.sum())), np.nan) for c in ten}; nk = {c: [] for c in cach}
    for c in cach:
        for i, s in enumerate(seeds):
            m, mr, ng = goc, goc, nguong
            for b, t in enumerate(np.unique(buoc)):
                j = hoc & (buoc == t); Xt, yt = Xh[torch.from_numpy(j)], yh[torch.from_numpy(j)]
                if i == 0:  # chọn theo chuỗi của seed đầu, các seed sau dùng lại
                    ch, chon, chi_tiet = chon_cau_hinh(c, m, Xt, yt, ng, nhom_h[j], seed=s)
                    nk[c].append({"phan": int(f), "buoc": str(t), "cau_hinh": ch, "expert": chon, "chi_tiet": chi_tiet})
                ch, chon = nk[c][b]["cau_hinh"], nk[c][b]["expert"]
                if c == "cua_ta":
                    hat = [HAT, f, s] + ([b] if b else [])
                    mr = moe.cn_expert(mr, Xt, yt, ch["lr"], np.random.default_rng(hat).choice(len(goc.cg), len(chon), replace=False).tolist(), s)
                    m = moe.cn_expert(m, Xt, yt, ch["lr"], chon, s)
                else:
                    m = moe.HAM[c](m, Xt, yt, ch, s, ng)
                # bước sau: model hiện tại báo cùng số người như model gốc trên tập học (không dùng nhãn)
                ng = float(np.sort(moe.diem(m, Xh[torch.from_numpy(hoc)]).numpy())[::-1][max(so_bao, 1) - 1])
            Z[c][i] = moe.diem(m, Xh[k]).numpy()
            if c == "cua_ta":
                Z["ngau_nhien"][i] = moe.diem(mr, Xh[k]).numpy()
    return Z, nk


def chay(goc, nguong, Xs, ys, Xh, yh, nhom_h, seeds=SEEDS, cach=CACH, buoc=None, tien_trinh=1, luong=None):
    """-> dict gồm nhãn, điểm model gốc, điểm từng cách [seed, người], và ai được báo ở hai mức số xét nghiệm.

    buoc: mã bước của từng người. None = cả TP.HCM là một nơi (phân tích chính); hệ máy = cập nhật lần lượt (phân tích phụ).
    """
    n = len(yh); phan = chia(nhom_h, SO_PHAN, HAT); buoc = np.zeros(n, int) if buoc is None else np.asarray(buoc)
    viec = [(f, goc, nguong, Xh, yh, nhom_h, phan, seeds, cach, buoc, luong) for f in range(SO_PHAN)]
    if tien_trinh > 1:
        with ProcessPoolExecutor(tien_trinh, mp_context=multiprocessing.get_context("spawn")) as ex:
            kq = list(ex.map(mot_phan, *zip(*viec)))
    else:
        kq = [mot_phan(*v) for v in viec]
    Z = {"chi_doi_seed": np.stack([moe.diem(moe.model_goc(Xs, ys, s), Xh).numpy() for s in seeds])}  # mức nhiễu
    for c in kq[0][0]:
        Z[c] = np.full((len(seeds), n), np.nan)
        for f, (z, _) in enumerate(kq):
            Z[c][:, phan == f] = z[c]
    nk = {"nguong": nguong, "chon": {c: [x for _, k in kq for x in k[c]] for c in cach}}
    return danh_dau({"y": yh.numpy(), "phan": phan, "nguong": nguong, "diem_cu": moe.diem(goc, Xh).numpy(), "diem": Z, "nhat_ky": nk})


def danh_dau(kq):
    """Điểm -> ai được báo, cùng số người trong từng phần kiểm tra. Chỉ dùng điểm, không dùng nhãn."""
    zc, phan = kq["diem_cu"], kq["phan"]; cu = {"chinh": zc >= kq["nguong"], "phu": np.zeros(len(zc), bool)}; so = {}
    for f in range(SO_PHAN):
        t = phan == f; so[f] = {"chinh": int(cu["chinh"][t].sum()), "phu": round(TI_LE_PHU * int(t.sum()))}
        cu["phu"][t] = bao_top(zc[t], so[f]["phu"])
    moi = {muc: {} for muc in cu}
    for c, Z in kq["diem"].items():
        assert not np.isnan(Z).any(), c
        for muc in cu:
            b = np.zeros(Z.shape, bool)
            for f in range(SO_PHAN):
                t = phan == f
                for i in range(len(Z)):
                    b[i, t] = bao_top(Z[i, t], so[f][muc])
            moi[muc][c] = b
    return kq | {"cu": cu, "moi": moi}


def auc(d, y):
    h = np.unique(d, return_inverse=True)[1]; c = np.bincount(h); r = np.cumsum(c) - (c - 1) / 2; p = y == 1
    return float((r[h][p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))


def tong_ket(kq, boot=BOOT, moc="fd"):
    """Bootstrap ghép cặp theo người, trên người bệnh. Đơn vị: trên 100 (phần trăm)."""
    y = kq["y"] == 1; r = np.random.default_rng(HAT); np_ = int(y.sum())
    W = r.multinomial(np_, np.full(np_, 1 / np_), boot).astype(np.float64); ra = {}

    def kt(v):
        return [float(x) for x in np.percentile(v, [2.5, 97.5])]
    for muc, bc in kq["cu"].items():
        cu = bc[y].astype(float); o = {"model_goc": {"bat": int(cu.sum()), "xet_nghiem": int(bc.sum()),
              "do_nhay": 100 * cu.mean(), "do_dac_hieu": 100 * float((~bc[~y]).mean())}, "cach": {}, "so_sanh": {}}
        mau = W @ cu; L, S = {}, {}
        for c, b in kq["moi"][muc].items():
            bm = b[:, y].mean(0); l = (cu[None] * (1 - b[:, y])).mean(0); t = ((1 - cu)[None] * b[:, y]).mean(0)
            L[c] = (100 * l.sum() / cu.sum(), 100 * (W @ l) / mau); S[c] = (100 * bm.mean(), 100 * (W @ bm) / np_)
            o["cach"][c] = {"mat": float(l.sum()), "them": float(t.sum()), "mat_tren_100": float(L[c][0]), "mat_ktc": kt(L[c][1]),
                            "do_nhay": float(S[c][0]), "do_nhay_ktc": kt(S[c][1]), "do_dac_hieu": 100 * float((~b[:, ~y]).mean()),
                            "xet_nghiem": float(b.sum(1).mean()), "auc": float(np.mean([auc(z, kq["y"]) for z in kq["diem"][c]]))}

        def so(a, b):
            d = np.round(L[a][1] - L[b][1], 9); e = S[a][1] - S[b][1]  # làm tròn để chỗ bằng nhau ra đúng 0, không lệch theo loại máy
            return {"chenh_mat": float(L[a][0] - L[b][0]), "chenh_mat_ktc": kt(d), "p": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                    "chenh_do_nhay": float(S[a][0] - S[b][0]), "chenh_do_nhay_ktc": kt(e)}
        o["so_sanh"]["toan_bo - chi_doi_seed (Việc 3)"] = so("toan_bo", "chi_doi_seed")
        if "cua_ta" in L:
            for c in L:
                if c not in ("cua_ta", "chi_doi_seed"):
                    o["so_sanh"][f"cua_ta - {c}"] = so("cua_ta", c)
            phu = sorted((o["so_sanh"][f"cua_ta - {c}"]["p"], c) for c in L if c not in ("cua_ta", "chi_doi_seed", "ngau_nhien", moc))
            chay_ = 0.0
            for i, (p, c) in enumerate(phu):
                chay_ = max(chay_, min(1.0, p * (4 - i)))  # Holm cho 4 phép so phụ, kể cả LoRA chạy riêng
                o["so_sanh"][f"cua_ta - {c}"]["p_holm"] = chay_
            if moc in L:
                d = o["so_sanh"][f"cua_ta - {moc}"]
                o["duoc_viet_giam_ca_mat"] = bool(d["chenh_mat_ktc"][1] < 0 and d["chenh_do_nhay"] >= -2
                                                  and S["cua_ta"][0] > o["model_goc"]["do_nhay"])
        ra[muc] = o
    ra["auc_model_goc"] = auc(kq["diem_cu"], kq["y"])
    return ra


def nap(dac_trung, tep_csv):
    """Đọc đặc trưng, đối chiếu người và nhãn với CSV gốc."""
    ds = [np.load(t) for t in dac_trung]; d = {k: np.concatenate([x[k] for x in ds]) for k in ("X", "y", "ma", "tap")}
    X = torch.from_numpy(d["X"].astype(np.float32)); y = torch.from_numpy(d["y"].astype(np.int64)); tap = d["tap"].astype(str)
    with open(tep_csv, encoding="utf-8-sig", newline="") as f:
        hang = {r["pid"].strip(): r for r in csv.DictReader(f)}
    ma = d["ma"].astype(str)[tap == "hcm"]; yh = y[torch.from_numpy(tap == "hcm")]
    if sorted(ma) != sorted(hang) or any(int(hang[m]["xpert_result"]) != int(v) for m, v in zip(ma, yh)):
        sys.exit("DỪNG: người hoặc nhãn trong file đặc trưng không khớp CSV")
    may = np.array([hang[m]["rad_system"] for m in ma]); nhom = np.array([hang[m]["rad_system"] + "_" + hang[m]["xpert_result"] for m in ma])
    lay = {t: (X[torch.from_numpy(tap == t)], y[torch.from_numpy(tap == t)]) for t in ("nguon_train", "nguon_kt", "hcm")}
    return lay, ma, may, nhom


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dac-trung", nargs="+"); p.add_argument("--csv"); p.add_argument("--goc", help="tệp model gốc, tạo nếu chưa có")
    p.add_argument("--ra", required=True, help="đường dẫn không đuôi, vd ket-qua/viec34")
    p.add_argument("--lan-luot", action="store_true", help="phân tích phụ: cập nhật lần lượt theo hệ máy")
    p.add_argument("--gop", nargs="?", const="", help="chỉ tính lại bảng từ điểm đã lưu, không train; kèm tệp điểm LoRA thì gộp thêm LoRA")
    p.add_argument("--tien-trinh", type=int, default=5); p.add_argument("--luong", type=int, default=2); a = p.parse_args()
    ra = Path(a.ra)
    if a.gop is not None:
        d = np.load(ra.with_suffix(".npz")); diem = {k[5:]: d[k] for k in d.files if k.startswith("diem_") and k != "diem_cu"}
        nk = json.loads(ra.with_suffix(".json").read_text())["nhat_ky"]
        if a.gop:
            l = np.load(a.gop); diem["lora"] = l["diem"]; nk["chon"]["lora"] = json.loads(str(l["chon"]))
            if not np.array_equal(d["ma"], l["ma"]) or not np.array_equal(d["phan"], l["phan"]):
                sys.exit("DỪNG: điểm LoRA không cùng người hoặc không cùng cách chia")
        kq = danh_dau({"y": d["y"], "phan": d["phan"], "nguong": float(d["nguong"]), "diem_cu": d["diem_cu"], "diem": diem})
    else:
        torch.set_num_threads(a.tien_trinh * a.luong); lay, ma, may, nhom = nap(a.dac_trung, a.csv)
        goc, nguong = lay_goc(*lay["nguon_train"], *lay["nguon_kt"], a.goc)
        kq = chay(goc, nguong, *lay["nguon_train"], *lay["hcm"], nhom, buoc=may if a.lan_luot else None, tien_trinh=a.tien_trinh, luong=a.luong)
        nk = kq["nhat_ky"]
        np.savez_compressed(ra.with_suffix(".npz"), ma=ma, y=kq["y"], phan=kq["phan"], nguong=nguong, diem_cu=kq["diem_cu"],
                            **{"diem_" + k: v for k, v in kq["diem"].items()})
    tk = tong_ket(kq) | {"nhat_ky": nk}
    ra.with_suffix(".json").write_text(json.dumps(tk, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in tk.items() if k != "nhat_ky"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
