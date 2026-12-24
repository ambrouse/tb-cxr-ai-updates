"""Chạy thử viec5.py trên DỮ LIỆU GIẢ. Mọi con số được đếm lại bằng vòng lặp thường, không dùng hàm của viec5."""
import csv, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import viec2 as v, viec5 as m

r = np.random.default_rng(5)

# khoảng tin cậy: khớp viec2 khi n nhỏ; khi n lớn thì đúng định nghĩa
for k, n in ((0, 253), (11, 253), (253, 253), (1, 7)):
    assert np.allclose(m.clopper_pearson(k, n), v.clopper_pearson(k, n), atol=1e-9)
for k, n in ((200, 3200), (3000, 3900)):
    lo, hi = m.clopper_pearson(k, n)
    assert abs(1 - m._cdf(k - 1, n, lo) - .025) < 1e-6 and abs(m._cdf(k, n, hi) - .025) < 1e-6 and lo < k / n < hi

# AUC, ngưỡng cùng số xét nghiệm, một phần năm điểm thấp: so với cách dò từng người, có điểm trùng nhau
for _ in range(200):
    n = int(r.integers(20, 60)); benh = r.random(n) < .4; benh[:2] = True, False
    a, b = np.round(r.random(n) * 9), np.round(r.random(n) * 9); a[0] = 9
    assert abs(m.auc(a, benh) - np.mean([(x > y) + .5 * (x == y) for x in a[benh] for y in a[~benh]])) < 1e-12
    for tl in (None, .19):
        w = [1.0 if g or not tl else benh.sum() * (1 - tl) / tl / (~benh).sum() for g in benh]
        if tl:
            assert abs(sum(x for x, g in zip(w, benh) if g) / sum(w) - tl) < 1e-12
        gioi_han = sum(x for x, s in zip(w, a) if s >= 5)
        ok = [t for t in sorted(set(b)) if sum(x for x, s in zip(w, b) if s >= t) <= gioi_han + 1e-9]
        k = m.cung_xet_nghiem(a, b, benh, 5, tl)
        assert k["nguong"][1] == (ok[0] if ok else np.inf)
        assert k["bi_mat"] == sum(g and x >= 5 and not y >= k["nguong"][1] for g, x, y in zip(benh, a, b))
    bat = sorted(x for x, g in zip(a, benh) if g and x >= 5); moc = bat[-(-len(bat) // 5) - 1]
    k = m.theo_diem_cu(a[benh], b[benh], 5, 4)
    assert k["moc"] == moc and k["thap_nhat"]["ban_cu_bat"] == sum(x <= moc for x in bat)
    assert k["thap_nhat"]["bi_mat"] + k["con_lai"]["bi_mat"] == m.dem(a[benh], b[benh], 5, 4)["bi_mat"]
x = np.array([1., 2, 3])
assert list(m.KIEU["lon_hon"](x) >= 2) == [False, False, True]

# --- Dhaka giả: 900 dòng, có mã lặp, điểm qXR 3 nằm trong 0-1
N = 900
benh = np.arange(N) < 300
ma = [f"T{i:05d}" for i in range(N)]
for i, j in ((3, 4), (10, 11), (400, 401), (400, 402), (298, 299)):
    ma[j] = ma[i]
goc = r.normal(0, 1, N) + 1.6 * benh
diem = {t: np.clip(np.round(50 + 15 * (goc + r.normal(0, .7, N)), 0 if t in ("CAD4TB 6", "qXR 3") else 2), 0, 100) for t in m.BAN}
CB = {t: (.8, {n: (0, 0) for n in b}) for t, (_, b) in m.CONG_BO.items()}


def cong_bo(so_sanh):
    """Số 'đã công bố' tính bằng vòng lặp thường, làm tròn một chữ số như bài gốc."""
    ra = {}
    for t, (a, bang) in CB.items():
        ra[t] = (a, {n: tuple(round(100 * np.mean([so_sanh(x, n) == g for x, g in zip(diem[t], benh) if g == can]), 1) for can in (True, False)) for n in bang})
    return ra


def ghi(d, xao=None, doi=None):
    for t, (tep, cot) in m.BAN.items():
        thu_tu = r.permutation(N) if t == xao else range(N)
        with open(Path(d) / tep, "w", newline="") as f:
            w = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC); w.writerow(["TID_OMRS", "Xpert2Outcome_num", cot])
            for i in thu_tu:
                w.writerow([ma[i], int(benh[i]), float(diem[t][i]) / (100 if t == "qXR 3" else 1)])


def tay(cu, tc, moi, tm, chi_mot_lan):
    d = Counter(ma); k = Counter()
    for i in range(N):
        if benh[i] and (d[ma[i]] == 1 or not chi_mot_lan):
            k[diem[cu][i] >= tc, diem[moi][i] >= tm] += 1
    return k


th = dict(so_dong=N, so_benh=300, lan=30)
with tempfile.TemporaryDirectory() as d:
    ghi(d)
    k = m.dhaka(d, cong_bo=cong_bo(lambda x, n: x >= n), **th)
    assert k["ghep"] == "theo_dong" and k["cach_so_nguong"] == "lon_hon_hoac_bang" and "DUNG" not in k
    for tap, mot in (("mot_lan", True), ("moi_dong", False)):
        for ten, ds in (("cap", m.CAP), ("doi_hang", m.DOI_HANG)):
            for cu, tc, moi, tm in ds:
                o = k["tap"][tap][ten][f"{cu} -> {moi}"]; o = o["so_chinh"] if ten == "cap" else o; t = tay(cu, tc, moi, tm, mot)
                assert (o["ca_hai_bao"], o["bi_mat"], o["duoc_them"], o["ca_hai_sot"]) == (t[True, True], t[True, False], t[False, True], t[False, False])
                assert abs(o["ti_le_mat"] - t[True, False] / (t[True, True] + t[True, False])) < 1e-12
    o = k["tap"]["mot_lan"]; assert o["so_nguoi"] == N - 9 and o["nguoi_benh"] == 300 - 6
    p = o["cap"]["CAD4TB 6 -> CAD4TB 7"]
    assert p["cung_xet_nghiem"]["ti_le_bao_moi"] <= p["cung_xet_nghiem"]["ti_le_bao_cu"] + 1e-12
    assert p["giu_nguong_cu"]["nguong"] == [62, 62] and 0 <= p["bootstrap_95"][0] <= p["bootstrap_95"][1] <= 1
    assert all(a[0] >= b[0] and a[1] <= b[1] and a[2] >= b[2] for a, b in zip(p["duong"], p["duong"][1:]))
    # xáo thứ tự một file: chỉ được ghép mã có một dòng, số đếm phải y như cũ
    ghi(d, xao="qXR 3")
    k2 = m.dhaka(d, cong_bo=cong_bo(lambda x, n: x >= n), **th)
    assert k2["ghep"] == "theo_ma_mot_lan" and list(k2["tap"]) == ["mot_lan"]
    for c in o["cap"]:
        assert k2["tap"]["mot_lan"]["cap"][c]["so_chinh"] == o["cap"][c]["so_chinh"]
    # bài gốc dùng ">" thì phải tự nhận ra
    ghi(d)
    k3 = m.dhaka(d, cong_bo=cong_bo(lambda x, n: x > n), **th)
    assert k3["cach_so_nguong"] == "lon_hon"
    t = sum(benh[i] and Counter(ma)[ma[i]] == 1 and diem["qXR 2"][i] > 61 and not diem["qXR 3"][i] > 60 for i in range(N))
    assert k3["tap"]["mot_lan"]["cap"]["qXR 2 -> qXR 3"]["so_chinh"]["bi_mat"] == t
    # độ nhạy công bố lệch thì dừng, không so hai bản
    xau = cong_bo(lambda x, n: x >= n); xau["qXR 2"][1][61] = (xau["qXR 2"][1][61][0] + .7, 0)
    k4 = m.dhaka(d, cong_bo=xau, **th); assert "DUNG" in k4 and "tap" not in k4
    k5 = m.dhaka(d, cong_bo=cong_bo(lambda x, n: x >= n), **{**th, "so_benh": 299}); assert "DUNG" in k5

    # --- Lima giả
    n = 120; cay = np.r_[np.ones(40, int), np.zeros(80, int)]; xp = np.where(r.random(n) < .1, 1 - cay, cay)
    cu, moi = np.round(np.clip(.35 + .3 * cay + r.normal(0, .2, n), 0, 1), 3), np.round(np.clip(.35 + .3 * cay + r.normal(0, .2, n), 0, 1), 3)
    with open(Path(d) / "lima.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["id", "nhom", "q3", "q4", "c", "x"])
        for i in range(n):
            w.writerow([i, "T", cu[i], moi[i], cay[i] if i % 17 else "", xp[i] if i % 13 else "."])
        w.writerow([999, "S", .9, .1, 1, 1])
    cot = dict(ma="id", cu="q3", moi="q4", cay="c", xpert="x", duong=["1"], am=["0"], thieu=["", "."], phan_cach="\t", loc={"nhom": ["T"]})
    co = {"cay": [i for i in range(n) if i % 17], "xpert": [i for i in range(n) if i % 13]}; nh = {"cay": cay, "xpert": xp}
    cb = {(c, b, t): sum(nh[c][i] == 1 and (cu if b == "cu" else moi)[i] >= t for i in co[c]) for c, b, t in m.LIMA}
    so_n = {c: (len(co[c]), sum(nh[c][i] for i in co[c])) for c in co}
    k = m.lima(Path(d) / "lima.csv", cot, lan=30, cong_bo=cb, so_n=so_n); assert k["khop"] and k["so_dong"] == n
    for c, tc, tm in m.LIMA_CAP:
        o = k["cap"][f"{c} {tc} -> {tm}"]["so_chinh"]
        assert o["bi_mat"] == sum(nh[c][i] == 1 and cu[i] >= tc and moi[i] < tm for i in co[c]) and o["duoc_them"] == sum(nh[c][i] == 1 and cu[i] < tc and moi[i] >= tm for i in co[c])
    cb[("cay", "cu", .5)] += 1; assert "DUNG" in m.lima(Path(d) / "lima.csv", cot, lan=5, cong_bo=cb, so_n=so_n)
    # chạy như thật từ dòng lệnh: số dòng không phải 12.890 thì phải dừng
    p = subprocess.run([sys.executable, "-I", str(Path(m.__file__)), "dhaka", d, d], capture_output=True, text=True)
    assert p.returncode == 1 and "DỪNG" in p.stderr
print("Dữ liệu giả của Bổ sung 3: mọi phép thử đều đạt")
