"""Chạy thử viec2.py trên DỮ LIỆU GIẢ dựng cho khớp Bảng 4 với số ca mất biết trước."""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import viec2 as v


def gia(mat, seed=0):
    """280 bệnh + 2428 không bệnh, khớp Bảng 4, đúng `mat` ca mất ở 0,480."""
    r = np.random.default_rng(seed)
    U = lambda a, b, n: r.uniform(a, b, n)
    # bệnh: cũ báo 253 (mat bị mất), cũ sót 27 (mat được thêm); mới dưới 0,217 đúng 10 người
    cu = np.r_[U(.22, 1, 253), U(0, .21, 27)]
    duoi = np.r_[U(0, .21, 10), U(.22, .47, 17)]
    r.shuffle(duoi)
    moi = np.r_[duoi[:mat], U(.49, 1, 253 - mat), U(.49, 1, mat), duoi[mat:]]
    k_cu = np.r_[U(.22, 1, 1315), U(0, .21, 1113)]
    k_moi = np.r_[U(.49, 1, 1380), U(.22, .47, 488), U(0, .21, 560)]
    r.shuffle(k_moi)
    benh = np.r_[np.ones(280, bool), np.zeros(2428, bool)]
    return np.r_[cu, k_cu], np.r_[moi, k_moi], benh


for m, qd in ((0, "0-2"), (2, "0-2"), (3, "3-6"), (6, "3-6"), (7, "từ 7"), (27, "từ 7")):
    cu, moi, benh = gia(m, m)
    k = v.phan_tich(cu, moi, benh, {}, lan=50)
    assert k["so_chinh"]["bi_mat"] == k["so_chinh"]["duoc_them"] == m and k["quyet_dinh"].startswith(qd)
    assert sum(x["bi_mat"] for x in k["theo_diem_cu"].values()) == m == len(k["tung_ca_mat"])
    assert k["cung_xet_nghiem"]["ban_moi"] <= 1568

# khoảng tin cậy khớp số đã khoá trong kế hoạch
for n, lo, hi in ((2, .10, 2.83), (3, .25, 3.43), (7, 1.12, 5.62), (15, 3.36, 9.59)):
    a, b = v.clopper_pearson(n, 253)
    assert abs(a * 100 - lo) < .006 and abs(b * 100 - hi) < .006
assert v.mcnemar(5, 5) == 1 and abs(v.mcnemar(0, 6) - 2 / 64) < 1e-12

# hai hàm chọn ngưỡng, so với cách dò từng giá trị, có điểm trùng nhau
r = np.random.default_rng(1)
for _ in range(300):
    x = np.round(r.random(40), 1); k = int(r.integers(1, 40))
    assert v.nguong_cung_bat(x, k) == max(t for t in x if (x >= t).sum() >= k)
    ok = [t for t in x if (x >= t).sum() <= k]
    assert v.nguong_cung_xet_nghiem(x, k) == (min(ok) if ok else np.inf)

# Bảng 4 sai một người thì phải dừng, không được đếm
cu, moi, benh = gia(9); cu[0] = 0.1
k = v.phan_tich(cu, moi, benh, {}, lan=5)
assert "DUNG" in k and "so_chinh" not in k

# Thay đổi 1: lệch ở người không bệnh thì đi tiếp, số ca mất không đổi
cu, moi, benh = gia(9); cu[-1] = 0.3
k = v.phan_tich(cu, moi, benh, {}, lan=5)
assert k["cach_so_nguong"] == "lon_hon_hoac_bang" and k["so_chinh"]["bi_mat"] == 9

# hai bản giống hệt nhau: bootstrap phải ra 0
assert v.bootstrap(cu, cu, benh, "lon_hon_hoac_bang", 50) == [0, 0]

# chạy trọn từ file CSV giả
cu, moi, benh = gia(9)
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    with open(d / "gia.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("id a b x tuoi ls".split())
        for i in range(2708):
            w.writerow([i, cu[i], moi[i], "Pos" if benh[i] else "Neg", 40 + i % 40, "Yes" if i % 3 == 0 else "No"])
    cot = dict(ma="id", diem_cu="a", diem_moi="b", xpert="x", duong=["Pos"], am=["Neg"],
               nhom=dict(tuoi=dict(cot="tuoi", tu_55=True),
                         tien_su_lao=dict(cot="ls", gia_tri=dict(Yes="có", No="không"))))
    (d / "cot.json").write_text(json.dumps(cot))
    p = subprocess.run([sys.executable, "-I", str(Path(__file__).parent / "viec2.py"), str(d / "gia.csv"),
                        str(d / "cot.json"), str(d / "ra")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    k = json.loads((d / "ra/viec2.json").read_text())
    assert k["so_chinh"]["bi_mat"] == 9 and k["du_lieu_thieu"]["dung_duoc"] == 2708
    for g in k["theo_nhom"].values():
        assert sum(x["bi_mat"] for x in g.values()) == 9
    assert 0 <= k["chi_nguoi_chua_tung_mac_lao"]["bi_mat"] <= 9
    lo, hi = k["bootstrap_95"]; assert lo <= 9 / 253 <= hi
print("Dữ liệu giả: mọi phép thử đều đạt")
