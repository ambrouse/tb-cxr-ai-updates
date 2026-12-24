"""Việc 2: đếm ca lao bị mất giữa hai phiên bản. Theo ke-hoach-phan-tich.md mục 2-4.

Chạy: python3 -I code/viec2.py <file.csv> <cot.json> <thư mục kết quả>
cot.json chỉ khai tên cột và cách đọc giá trị, không chứa lựa chọn phân tích nào.
"""
import csv, json, sys
from math import comb
from pathlib import Path
import numpy as np

T_CU, T_MOI, T_RO = 0.217, 0.480, 0.50
SEED, LAN = 20261222, 10_000
SO_XN = 1568  # số xét nghiệm của bản cũ theo bài gốc, đã khoá
# (bản, ngưỡng): bắt đúng, báo nhầm, bỏ sót, đúng là không bệnh
BANG4 = {("cu", T_CU): (253, 1315, 27, 1113),
         ("moi", T_CU): (270, 1868, 10, 560),
         ("moi", T_MOI): (253, 1380, 27, 1048)}


def _cdf(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k, n, a=0.05):
    def tim(dk):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if dk(m) else (lo, m)
        return lo
    duoi = 0.0 if k == 0 else tim(lambda p: 1 - _cdf(k - 1, n, p) < a / 2)
    tren = 1.0 if k == n else tim(lambda p: _cdf(k, n, p) > a / 2)
    return duoi, tren


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def bao(diem, nguong, kieu):
    if kieu == "lam_tron":
        return np.round(diem, 3) >= nguong
    return diem > nguong if kieu == "lon_hon" else diem >= nguong


def bang_cheo(b, benh):
    return tuple(int(x) for x in ((b & benh).sum(), (b & ~benh).sum(), (~b & benh).sum(), (~b & ~benh).sum()))


def bon_nhom(bc, bm):
    """bc, bm: bản cũ / bản mới có báo không, chỉ trên người bệnh."""
    return {"ca_hai_bao": int((bc & bm).sum()), "bi_mat": int((bc & ~bm).sum()),
            "duoc_them": int((~bc & bm).sum()), "ca_hai_sot": int((~bc & ~bm).sum())}


def nguong_cung_bat(moi_benh, so_bat):
    """Ngưỡng cao nhất mà bản mới vẫn bắt được ít nhất so_bat người bệnh."""
    return np.inf if so_bat == 0 else np.sort(moi_benh)[::-1][so_bat - 1]


def nguong_cung_xet_nghiem(moi, toi_da):
    """Điểm thấp nhất dùng làm ngưỡng mà bản mới báo không quá toi_da người."""
    gt, dem = np.unique(moi, return_counts=True)
    ok = gt[np.cumsum(dem[::-1])[::-1] <= toi_da]
    return float(ok[0]) if len(ok) else np.inf


def bootstrap(cu, moi, benh, kieu, lan=LAN, seed=SEED):
    rng = np.random.default_rng(seed)
    n, ra = len(cu), np.empty(lan)
    bc = bao(cu, T_CU, kieu)
    for i in range(lan):
        j = rng.integers(0, n, n)
        j = j[benh[j]]
        t = nguong_cung_bat(moi[j], int(bc[j].sum()))
        ra[i] = (bc[j] & (moi[j] < t)).sum() / bc[j].sum()
    return [float(x) for x in np.percentile(ra, [2.5, 97.5])]


def doc(duong_dan, cot):
    with open(duong_dan, newline="", encoding=cot.get("encoding", "utf-8-sig")) as f:
        dong = list(csv.DictReader(f))
    ma = [d[cot["ma"]].strip() for d in dong]
    if len(set(ma)) != len(ma):
        sys.exit("DỪNG: có người xuất hiện nhiều dòng (kế hoạch mục 2).")

    def so(s):
        try:
            return float(s) / cot.get("chia", 1)
        except ValueError:
            return np.nan
    cu = np.array([so(d[cot["diem_cu"]]) for d in dong])
    moi = np.array([so(d[cot["diem_moi"]]) for d in dong])
    x = [d[cot["xpert"]].strip() for d in dong]
    la = set(x) - set(cot["duong"]) - set(cot["am"]) - set(cot.get("thieu", [""]))
    if la:
        sys.exit(f"DỪNG: giá trị Xpert chưa khai: {sorted(la)}")
    co_xpert = np.array([v in cot["duong"] or v in cot["am"] for v in x])
    giu = co_xpert & ~np.isnan(cu) & ~np.isnan(moi)
    benh = np.array([v in cot["duong"] for v in x])
    nhom = {}
    for ten, khai in cot.get("nhom", {}).items():
        gt = []
        for d in dong:
            if "bat_ky" in khai:  # có ít nhất một trong các cột này bằng 1
                g = {d[c].strip() for c in khai["bat_ky"]}
                gt.append("có" if "1" in g else "không" if g == {"0"} else "không rõ")
                continue
            s = d[khai["cot"]].strip()
            if "tu_55" in khai:
                gt.append("không rõ" if np.isnan(so(s)) else ("từ 55" if float(s) >= 55 else "dưới 55"))
            else:
                gt.append(khai["gia_tri"].get(s, "không rõ") if "gia_tri" in khai else (s or "không rõ"))
        nhom[ten] = np.array(gt)[giu]
    thieu = {"tong_dong": len(dong), "thieu_xpert": int((~co_xpert).sum()),
             "thieu_diem_cu": int(np.isnan(cu).sum()), "thieu_diem_moi": int(np.isnan(moi).sum()),
             "dung_duoc": int(giu.sum())}
    return cu[giu], moi[giu], benh[giu], nhom, thieu


def chon_kieu(cu, moi, benh):
    """Kế hoạch mục 4 bước 1: đúng ba cách, theo thứ tự này."""
    nhat_ky = {}
    for kieu in ("lon_hon_hoac_bang", "lon_hon", "lam_tron"):
        ra = {k: bang_cheo(bao(cu if k[0] == "cu" else moi, k[1], kieu), benh) for k in BANG4}
        nhat_ky[kieu] = {f"{b}@{t}": v for (b, t), v in ra.items()}
        if ra == BANG4:
            return kieu, nhat_ky
    # Thay đổi 1 (ket-qua/thay-doi-ke-hoach.md): khớp tuyệt đối ở người bệnh, dùng ">="
    if all(nhat_ky["lon_hon_hoac_bang"][f"{b}@{t}"][::2] == g[::2] for (b, t), g in BANG4.items()):
        return "lon_hon_hoac_bang", nhat_ky
    return None, nhat_ky


def dem_mat(cu, moi, benh, kieu, t_moi=T_MOI):
    bc, bm = bao(cu[benh], T_CU, kieu), bao(moi[benh], t_moi, kieu)
    n4, mau = bon_nhom(bc, bm), int(bc.sum())
    r = {**n4, "ban_cu_bat": mau}
    if mau:
        r |= {"ti_le_mat": n4["bi_mat"] / mau, "ktc95": clopper_pearson(n4["bi_mat"], mau)}
    return r


def phan_tich(cu, moi, benh, nhom, lan=LAN):
    kieu, nhat_ky = chon_kieu(cu, moi, benh)
    kq = {"bang4": nhat_ky, "cach_so_nguong": kieu}
    if kieu is None:
        return kq | {"DUNG": "Không dựng lại được Bảng 4. Chưa đếm ca mất."}
    if kieu == "lam_tron":
        cu, moi = np.round(cu, 3), np.round(moi, 3)
    chinh = dem_mat(cu, moi, benh, kieu)
    m = chinh["bi_mat"]
    kq["so_chinh"] = chinh
    kq["quyet_dinh"] = "0-2: dừng" if m <= 2 else "3-6: chưa rõ, làm Việc 3" if m <= 6 else "từ 7: làm đủ bài"
    kq["bootstrap_95"] = bootstrap(cu, moi, benh, kieu, lan)
    so_xn = SO_XN
    t = nguong_cung_xet_nghiem(moi, so_xn)
    kq["cung_xet_nghiem"] = {"nguong": t, "ban_cu": so_xn, "ban_moi": int((moi >= t).sum()),
                             **dem_mat(cu, moi, benh, "lon_hon_hoac_bang" if kieu != "lon_hon" else kieu,
                                       t if kieu != "lon_hon" else np.nextafter(t, -np.inf))}
    giu = dem_mat(cu, moi, benh, kieu, T_CU)
    kq["giu_nguong_cu"] = giu | {"mcnemar_p": mcnemar(giu["bi_mat"], giu["duoc_them"])}
    kq["neu_doc_lap"] = 253 * 27 / 280
    c, mo = cu[benh], moi[benh]
    bc, bm = bao(c, T_CU, kieu), bao(mo, T_MOI, kieu)
    kq["theo_diem_cu"] = {ten: {"ban_cu_bat": int((bc & v).sum()), "bi_mat": int((bc & ~bm & v).sum())}
                          for ten, v in (("sat", c < T_RO), ("ro", c >= T_RO))}
    kq["tung_ca_mat"] = sorted([[float(a), float(b)] for a, b in zip(c[bc & ~bm], mo[bc & ~bm])], reverse=True)
    kq["theo_nhom"] = {ten: {g: dem_mat(cu[v == g], moi[v == g], benh[v == g], kieu) for g in sorted(set(v))}
                       for ten, v in nhom.items()}
    if "tien_su_lao" in nhom:
        v = nhom["tien_su_lao"] == "không"
        kq["chi_nguoi_chua_tung_mac_lao"] = dem_mat(cu[v], moi[v], benh[v], kieu)
    return kq


def main():
    tep, cot, ra = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    cu, moi, benh, nhom, thieu = doc(tep, cot)
    kq = {"du_lieu_thieu": thieu} | phan_tich(cu, moi, benh, nhom)
    ra.mkdir(parents=True, exist_ok=True)
    (ra / "viec2.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2))
    print(json.dumps(kq, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
