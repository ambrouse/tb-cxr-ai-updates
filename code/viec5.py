"""Bổ sung 3: đếm ca lao bị mất ở các cặp phiên bản khác có dữ liệu công khai.
Theo ke-hoach-bo-sung-3.md, khoá trước khi tải số liệu.

python3 -I code/viec5.py dhaka <thư mục có D6.csv D7.csv Q2.csv Q3.csv> <thư mục kết quả>
python3 -I code/viec5.py lima <file.csv> <cot-lima.json> <thư mục kết quả>
python3 -I code/viec5.py hcm <file.csv> code/cot.json <thư mục kết quả>      (chỉ thêm phép chia theo điểm bản cũ)
cot-lima.json chỉ khai tên cột và cách đọc giá trị, không chứa lựa chọn phân tích nào.
"""
import csv, json, sys
from collections import Counter
from math import ceil, log, log1p
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import viec2 as v

SEED, LAN, TI_LE_LAO = 20261224, 10_000, 0.19
SO_DONG, SO_BENH = 12_890, 4_308
BAN = {"CAD4TB 6": ("D6.csv", "CAD4TBv6"), "CAD4TB 7": ("D7.csv", "CAD4TBv7"),
       "qXR 2": ("Q2.csv", "qXRv2"), "qXR 3": ("Q3.csv", "qXRv3")}
# Bài gốc Dhaka: AUC; ngưỡng: (độ nhạy %, độ đặc hiệu %)
CONG_BO = {"CAD4TB 6": (.823, {62: (89.9, 61.4), 64: (88.3, 64.1), 69: (80.9, 70.6)}),
           "CAD4TB 7": (.903, {50: (89.9, 72.8), 58: (88.2, 76.0), 44: (91.5, 69.9)}),
           "qXR 2": (.872, {61: (90.3, 66.8), 67: (88.2, 70.2)}),
           "qXR 3": (.906, {60: (90.0, 74.2), 65: (88.4, 76.6), 51: (92.3, 70.0)})}
CAP = [("CAD4TB 6", 62, "CAD4TB 7", 50), ("qXR 2", 61, "qXR 3", 60)]
DOI_HANG = [("CAD4TB 6", 62, "qXR 2", 61), ("qXR 2", 61, "CAD4TB 6", 62),
            ("CAD4TB 7", 50, "qXR 3", 60), ("qXR 3", 60, "CAD4TB 7", 50)]
# Bài gốc Lima: (chuẩn, bản, ngưỡng): số người bệnh bắt được; và số người bệnh theo từng chuẩn
LIMA = {("cay", "cu", .5): 59, ("cay", "cu", .675): 59, ("cay", "moi", .5): 59, ("cay", "moi", .7): 59,
        ("xpert", "cu", .5): 64, ("xpert", "moi", .5): 64, ("xpert", "cu", .6): 62, ("xpert", "moi", .6): 62}
LIMA_N = {"cay": (387, 65), "xpert": (398, 69)}
LIMA_CAP = [("cay", .5, .5), ("cay", .675, .7), ("xpert", .5, .5), ("xpert", .6, .6)]
# ba cách so ngưỡng, đúng thứ tự trong kế hoạch; sau khi đổi điểm thì luôn so bằng ">="
KIEU = {"lon_hon_hoac_bang": lambda x: x, "lon_hon": lambda x: np.nextafter(x, -np.inf), "lam_tron": np.round}


def _cdf(k, n, p):
    """P(X <= k), tính trên log để n vài nghìn không tràn số."""
    i = np.arange(1, k + 1)
    j = np.arange(k + 1)
    return float(np.exp(np.r_[0.0, np.cumsum(np.log((n - i + 1) / i))] + j * log(p) + (n - j) * log1p(-p)).sum())


def clopper_pearson(k, n, a=0.05):
    def tim(dk):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if dk(m) else (lo, m)
        return lo
    return (0.0 if k == 0 else tim(lambda p: 1 - _cdf(k - 1, n, p) < a / 2),
            1.0 if k == n else tim(lambda p: _cdf(k, n, p) > a / 2))


def auc(x, benh):
    """Xác suất người bệnh có điểm cao hơn người không bệnh, bằng nhau tính một nửa."""
    s, b = np.sort(x[~benh]), x[benh]
    return float((np.searchsorted(s, b, "left") + np.searchsorted(s, b, "right")).sum() / (2 * len(s) * len(b)))


def dem(cu, moi, t_cu, t_moi):
    """cu, moi: điểm hai bản, chỉ trên người bệnh."""
    bc, bm = cu >= t_cu, moi >= t_moi
    n4, m = v.bon_nhom(bc, bm), int(bc.sum())
    return {**n4, "nguoi_benh": len(cu), "ban_cu_bat": m, "ban_moi_bat": int(bm.sum()), "nguong": [float(t_cu), float(t_moi)],
            "ti_le_mat": n4["bi_mat"] / m, "ktc95": clopper_pearson(n4["bi_mat"], m),
            "neu_doc_lap": m * int((~bm).sum()) / len(cu)}


def bootstrap(cu, moi, benh, t_cu, lan=LAN, seed=SEED):
    rng, n, ra, bc = np.random.default_rng(seed), len(cu), np.empty(lan), cu >= t_cu
    for i in range(lan):
        j = rng.integers(0, n, n)
        j = j[benh[j]]
        t = v.nguong_cung_bat(moi[j], int(bc[j].sum()))
        ra[i] = (bc[j] & (moi[j] < t)).sum() / bc[j].sum()
    return [float(x) for x in np.percentile(ra, [2.5, 97.5])]


def trong_so(benh, ti_le):
    """Mỗi người bệnh nặng 1; người không bệnh nặng sao cho người bệnh chiếm đúng ti_le. ti_le None: ai cũng nặng 1."""
    w = np.ones(len(benh))
    if ti_le:
        w[~benh] = benh.sum() * (1 - ti_le) / ti_le / (~benh).sum()
    return w


def cac_nguong(moi, w):
    """Mọi điểm có thể dùng làm ngưỡng, và tổng trọng số người được báo ở từng ngưỡng."""
    gt, vt = np.unique(moi, return_inverse=True)
    return gt, np.bincount(vt, w)[::-1].cumsum()[::-1]


def cung_xet_nghiem(cu, moi, benh, t_cu, ti_le):
    w = trong_so(benh, ti_le)
    toi_da = w[cu >= t_cu].sum()
    gt, bao = cac_nguong(moi, w)
    ok = bao <= toi_da * (1 + 1e-12)
    t = float(gt[ok][0]) if ok.any() else np.inf
    return {**dem(cu[benh], moi[benh], t_cu, t), "ti_le_bao_cu": float(toi_da / w.sum()),
            "ti_le_bao_moi": float(w[moi >= t].sum() / w.sum())}


def theo_diem_cu(cu, moi, t_cu, t_moi):
    """Một phần năm điểm bản cũ thấp nhất và phần còn lại, trong số người bệnh bản cũ bắt được."""
    bc, mat = cu >= t_cu, (cu >= t_cu) & (moi < t_moi)
    d = np.sort(cu[bc])
    moc = d[ceil(len(d) / 5) - 1]
    return {"moc": float(moc), **{ten: {"ban_cu_bat": int((bc & n).sum()), "bi_mat": int((mat & n).sum())}
                                  for ten, n in (("thap_nhat", cu <= moc), ("con_lai", cu > moc))}}


def duong(cu, moi, benh, t_cu, ti_le, toi_da=300):
    """Cho hình: [tỉ lệ người được bản mới báo, số bị mất, số được thêm] ở từng ngưỡng của bản mới."""
    w = trong_so(benh, ti_le)
    gt, bao = cac_nguong(moi, w)
    if len(gt) > toi_da:
        k = np.unique(np.linspace(0, len(gt) - 1, toi_da).round().astype(int))
        gt, bao = gt[k], bao[k]
    c, m = cu[benh] >= t_cu, moi[benh]
    return [[round(float(b / w.sum()), 5), int((c & (m < t)).sum()), int((~c & (m >= t)).sum())] for t, b in zip(gt, bao)]


def mot_cap(cu, moi, benh, t_cu, t_moi, ti_le, lan):
    c, m = cu[benh], moi[benh]
    giu = dem(c, m, t_cu, t_cu)
    w = trong_so(benh, ti_le)
    return {"so_chinh": dem(c, m, t_cu, t_moi), "bootstrap_95": bootstrap(cu, moi, benh, t_cu, lan),
            "cung_xet_nghiem": cung_xet_nghiem(cu, moi, benh, t_cu, ti_le),
            "giu_nguong_cu": giu | {"mcnemar_p": v.mcnemar(giu["bi_mat"], giu["duoc_them"]),
                                    "ti_le_bao_cu": float(w[cu >= t_cu].sum() / w.sum()), "ti_le_bao_moi": float(w[moi >= t_cu].sum() / w.sum())},
            "ti_le_bao_moi": float(w[moi >= t_moi].sum() / w.sum()),
            "theo_diem_cu": theo_diem_cu(c, m, t_cu, t_moi), "duong": duong(cu, moi, benh, t_cu, ti_le)}


def doc_dhaka(thu_muc, so_dong=SO_DONG):
    khoa, diem = {}, {}
    for ten, (tep, cot) in BAN.items():
        with open(Path(thu_muc) / tep, newline="", encoding="utf-8-sig") as f:
            d = list(csv.DictReader(f))
        if len(d) != so_dong:
            sys.exit(f"DỪNG: {tep} có {len(d)} dòng, bài gốc có {so_dong}.")
        khoa[ten] = [(r["TID_OMRS"], r["Xpert2Outcome_num"]) for r in d]
        if la := {x for _, x in khoa[ten]} - {"0", "1"}:
            sys.exit(f"DỪNG: kết quả Xpert lạ trong {tep}: {sorted(la)}")
        x = np.array([float(r[cot]) for r in d])  # thiếu điểm thì báo lỗi ngay ở đây
        diem[ten] = np.round(x * 100, 6) if x.max() <= 1 else x
    dau = khoa["CAD4TB 6"]
    cung_dong = all(k == dau for k in khoa.values())
    dem_ma = {ten: Counter(m for m, _ in k) for ten, k in khoa.items()}
    if cung_dong:
        mot_lan = np.array([dem_ma["CAD4TB 6"][m] == 1 for m, _ in dau])
        return "theo_dong", np.array([x == "1" for _, x in dau]), diem, mot_lan
    # không cùng thứ tự: chỉ ghép mã xuất hiện đúng một lần trong mọi file, và cùng kết quả Xpert
    tap = [set(k) for k in khoa.values()]
    chung = [k for k in dau if all(c[k[0]] == 1 for c in dem_ma.values()) and all(k in t for t in tap)]
    vt = {ten: {k: i for i, k in enumerate(kh)} for ten, kh in khoa.items()}
    diem_ghep = {ten: diem[ten][[vt[ten][k] for k in chung]] for ten in BAN}
    return "theo_ma_mot_lan", {ten: (np.array([x == "1" for _, x in khoa[ten]]), diem[ten]) for ten in BAN}, diem_ghep, np.array([x == "1" for _, x in chung])


def dung_lai(tung_ban, cong_bo=CONG_BO, so_benh=SO_BENH):
    """tung_ban: {bản: (benh, điểm)} trên mọi dòng. Cách so ngưỡng đầu tiên khớp hết độ nhạy đã công bố, và bảng đối chiếu."""
    nhat_ky = {}
    for kieu, doi in KIEU.items():
        ra, khop = {}, True
        for ten, (a, bang) in cong_bo.items():
            benh, x = tung_ban[ten]
            x = doi(x)
            khop &= int(benh.sum()) == so_benh
            ra[ten] = {"so_benh": int(benh.sum()), "auc": [a, round(auc(x, benh), 4)], "nguong": {}}
            for t, (nhay, dac) in bang.items():
                n, d = 100 * float((x[benh] >= t).mean()), 100 * float((x[~benh] < t).mean())
                ra[ten]["nguong"][str(t)] = {"do_nhay": [nhay, round(n, 3)], "do_dac_hieu": [dac, round(d, 3)]}
                khop &= abs(n - nhay) <= 0.0501
        nhat_ky[kieu] = ra
        if khop:
            return kieu, nhat_ky
    return None, nhat_ky


def dhaka(thu_muc, lan=LAN, cong_bo=CONG_BO, so_dong=SO_DONG, so_benh=SO_BENH, cap=CAP, doi_hang=DOI_HANG):
    ghep, a, diem, b = doc_dhaka(thu_muc, so_dong)
    tung_ban = {t: (a, diem[t]) for t in BAN} if ghep == "theo_dong" else a
    kieu, nhat_ky = dung_lai(tung_ban, cong_bo, so_benh)
    kq = {"ghep": ghep, "so_dong": so_dong, "dung_lai": nhat_ky, "cach_so_nguong": kieu}
    if kieu is None:
        return kq | {"DUNG": "Không dựng lại được độ nhạy đã công bố. Chưa so hai bản."}
    d = {t: KIEU[kieu](diem[t]) for t in BAN}
    tap = {"mot_lan": (a[b], {t: x[b] for t, x in d.items()}), "moi_dong": (a, d)} if ghep == "theo_dong" else {"mot_lan": (b, d)}
    kq["tap"] = {}
    for ten, (benh, z) in tap.items():
        kq["tap"][ten] = {"so_nguoi": len(benh), "nguoi_benh": int(benh.sum()),
                          "auc": {t: auc(z[t], benh) for t in BAN},
                          "cap": {f"{c} -> {m}": mot_cap(z[c], z[m], benh, tc, tm, TI_LE_LAO, lan) for c, tc, m, tm in cap},
                          "doi_hang": {f"{c} -> {m}": dem(z[c][benh], z[m][benh], tc, tm) for c, tc, m, tm in doi_hang}}
    return kq


def lima(tep, cot, lan=LAN, cong_bo=LIMA, so_n=LIMA_N, cap=LIMA_CAP):
    with open(tep, newline="", encoding=cot.get("encoding", "utf-8-sig")) as f:
        dong = [r for r in csv.DictReader(f, delimiter=cot.get("phan_cach", ",")) if all(r[c] in g for c, g in cot.get("loc", {}).items())]
    if "ma" in cot and len({r[cot["ma"]] for r in dong}) != len(dong):
        sys.exit("DỪNG: có người xuất hiện nhiều dòng.")
    so = lambda s: float(s) if s.strip() not in cot.get("thieu", ["", "."]) else np.nan
    diem = {b: np.array([so(r[cot[b]]) for r in dong]) for b in ("cu", "moi")}
    kq = {"so_dong": len(dong), "dung_lai": {}, "cap": {}}
    bo = {}
    for chuan in ("cay", "xpert"):
        x = [r[cot[chuan]].strip() for r in dong]
        if la := set(x) - set(cot["duong"]) - set(cot["am"]) - set(cot.get("thieu", ["", "."])):
            sys.exit(f"DỪNG: giá trị {chuan} chưa khai: {sorted(la)}")
        co = np.array([s in cot["duong"] or s in cot["am"] for s in x])
        bo[chuan] = (np.array([s in cot["duong"] for s in x])[co], diem["cu"][co], diem["moi"][co])
        kq["dung_lai"][chuan] = {"so_nguoi": [so_n[chuan][0], int(co.sum())], "nguoi_benh": [so_n[chuan][1], int(bo[chuan][0].sum())],
                                 "thieu_diem": [int(np.isnan(bo[chuan][i]).sum()) for i in (1, 2)]}
    khop = all(kq["dung_lai"][c]["nguoi_benh"][0] == kq["dung_lai"][c]["nguoi_benh"][1] for c in bo)
    for (chuan, ban, t), n in cong_bo.items():
        benh, c, m = bo[chuan]
        x = c if ban == "cu" else m
        thay = int((x[benh] >= t).sum())
        kq["dung_lai"][f"{chuan} {ban} {t}"] = {"bat": [n, thay], "khong_benh_khong_bao": int((x[~benh] < t).sum())}
        khop &= thay == n
    kq["khop"] = bool(khop)
    if not khop:
        return kq | {"DUNG": "Không dựng lại được số đã công bố. Chưa so hai bản."}
    for chuan, tc, tm in cap:
        benh, c, m = bo[chuan]
        giu = ~np.isnan(c) & ~np.isnan(m)
        kq["cap"][f"{chuan} {tc} -> {tm}"] = {"so_nguoi": int(giu.sum()), "bo_vi_thieu_diem": int((~giu).sum())} | mot_cap(c[giu], m[giu], benh[giu], tc, tm, None, lan)
    return kq


def main():
    viec, tep, ra = sys.argv[1], sys.argv[2], Path(sys.argv[-1])
    if viec == "dhaka":
        kq = dhaka(tep)
    elif viec == "lima":
        kq = lima(tep, json.loads(Path(sys.argv[3]).read_text()))
    else:
        cu, moi, benh, _, _ = v.doc(tep, json.loads(Path(sys.argv[3]).read_text()))
        kq = {"so_chinh": dem(cu[benh], moi[benh], v.T_CU, v.T_MOI), "theo_diem_cu": theo_diem_cu(cu[benh], moi[benh], v.T_CU, v.T_MOI)}
    ra.mkdir(parents=True, exist_ok=True)
    (ra / f"viec5-{viec}.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1))
    gon = json.loads(json.dumps(kq), object_hook=lambda d: {k: x for k, x in d.items() if k != "duong"})
    print(json.dumps(gon, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
