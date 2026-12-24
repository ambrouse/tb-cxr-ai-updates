"""Bảng 1, Bảng S2 (theo nhóm) cho bộ dữ liệu TP.HCM và Hình 1 (người tham gia ở cả hai nơi). Bảng 2, Hình 2 và Hình 3 nằm ở bang_hinh5.py.

Chạy: python -I code/bang_hinh.py   (cần numpy, matplotlib; đọc du-lieu/, ghi vào ket-qua/)
Mọi con số lấy từ CSV công khai, trừ sơ đồ Hình 1 lấy từ bài gốc (doi 10.1371/journal.pdig.0000813).
"""
import csv, json, sys
from pathlib import Path
import numpy as np
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC / "code"))
import viec2 as v, viec5 as w
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RA = GOC / "ket-qua"
cot = json.loads((GOC / "code/cot.json").read_text())
cu, moi, benh, nhom, _ = v.doc(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", cot)
dong = list(csv.DictReader(open(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", encoding="utf-8-sig")))
kq = json.loads((RA / "viec2.json").read_text())
MUC, PHU, TRUC, LUOI = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "text.color": MUC, "axes.labelcolor": PHU, "axes.edgecolor": TRUC,
                     "xtick.color": PHU, "ytick.color": PHU, "axes.linewidth": .8, "svg.fonttype": "none",
                     "pdf.fonttype": 42})


# ---------- Bảng 1: đối chiếu từng ô với bài gốc ----------
def cot_(ten):
    return np.array([d[ten].strip() for d in dong])


w4ss = np.any([cot_(c) == "1" for c in ("c", "f", "wl", "ns")], axis=0)
hang = [("All participants", np.ones(len(dong), bool), (2708, 280)),
        ("Sex, code 1*", cot_("sex") == "1", (1814, 228)), ("Sex, code 0*", cot_("sex") == "0", (894, 52)),
        ("Age 18-54 years", cot_("age_group") == "1", (544, 85)), ("Age 55 years or older", cot_("age_group") == "2", (2164, 195)),
        ("Cough", cot_("c") == "1", (1090, 134)), ("Fever", cot_("f") == "1", (94, 17)),
        ("Weight loss", cot_("wl") == "1", (193, 35)), ("Night sweats", cot_("ns") == "1", (74, 8)),
        ("Any of the four symptoms", w4ss, (1192, 147)), ("Contact with a person with TB", cot_("contact") == "1", (194, 30)),
        ("Past history of TB", cot_("past_tb") == "1", (952, 102)), ("Diabetes", cot_("dm") == "1", (266, 34)),
        ("X-ray system: JPI Healthcare", cot_("rad_system") == "1", (408, 44)),
        ("X-ray system: DRTECH", cot_("rad_system") == "2", (1332, 151)),
        ("X-ray system: Konica Minolta", cot_("rad_system") == "3", (968, 85))]
lech, md = [], ["| Characteristic | All (n = 2,708) | Xpert Ultra positive (n = 280) | Xpert Ultra negative (n = 2,428) |", "|---|---|---|---|"]
for ten, m, goc in hang:
    n, p = int(m.sum()), int((m & benh).sum())
    if (n, p) != goc:
        lech.append(f"{ten}: CSV {n}/{p}, bài gốc {goc[0]}/{goc[1]}")
    md.append(f"| {ten} | {n:,} ({n/2708:.1%}) | {p} ({p/280:.1%}) | {n-p:,} ({(n-p)/2428:.1%}) |")
(RA / "bang1.md").write_text("\n".join(md) + "\n\n*The public file codes sex as 0/1 without labels, to limit indirect identifiers.\n")
print("Bảng 1, ô lệch so với bài gốc:", lech or "không có")


# ---------- Bảng S2: bảng chéo hai phiên bản, tách theo nhóm ----------
def dong2(ten, r):
    lo, hi = r["ktc95"]
    return (f"| {ten} | {sum(r[k] for k in ('ca_hai_bao','bi_mat','duoc_them','ca_hai_sot'))} | {r['ban_cu_bat']} | {r['ca_hai_bao']} | "
            f"{r['bi_mat']} | {r['duoc_them']} | {r['ca_hai_sot']} | {r['ti_le_mat']:.1%} ({lo:.1%}-{hi:.1%}) |")


ten_en = {"gioi": ("Sex*", {"mã 0": "code 0", "mã 1": "code 1"}), "tuoi": ("Age", {"dưới 55": "18-54 years", "từ 55": "55 years or older"}),
          "tien_su_lao": ("Past history of TB", {"có": "yes", "không": "no"}), "trieu_chung": ("Any of the four symptoms", {"có": "yes", "không": "no"}),
          "he_may": ("X-ray system", {"JPI": "JPI Healthcare", "DRTECH": "DRTECH", "Konica Minolta": "Konica Minolta"})}
md = ["| Group | TB, n | Detected by older version | Detected by both | Lost | Gained | Missed by both | Lost / detected by older version (95% CI) |", "|---|---|---|---|---|---|---|---|",
      dong2("**All**", kq["so_chinh"])]
for k, (ten, gt) in ten_en.items():
    md += [dong2(f"{ten}: {gt[g]}", r) for g, r in kq["theo_nhom"][k].items()]
(RA / "bang-s2.md").write_text("\n".join(md) + "\n\nThresholds 0.217 and 0.480. Subgroup results are descriptive only. *Coded 0/1 without labels in the public file.\n")


def luu(fig, ten):
    for duoi in ("png", "pdf"):
        fig.savefig(RA / f"{ten}.{duoi}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- Hình 1: sơ đồ người tham gia ở hai nơi ----------
_, b_dk, _, mot = w.doc_dhaka(GOC / "du-lieu/dhaka")
D = {"hang": len(b_dk), "hang_lao": int(b_dk.sum()), "lap": int((~mot).sum()), "lap_lao": int(b_dk[~mot].sum()), "nguoi": int(mot.sum()), "lao": int(b_dk[mot].sum())}
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.6, 9.2), gridspec_kw=dict(height_ratios=[108, 68], hspace=.03))
for a, cao in ((ax, 108), (ax2, 68)):
    a.set(xlim=(-1, 105), ylim=(0, cao)); a.axis("off")


def hop(a, x, y, rong, cao, chu, dam=False):
    a.add_patch(plt.Rectangle((x, y), rong, cao, fc="white", ec=PHU, lw=.9))
    a.text(x + rong / 2, y + cao / 2, chu, ha="center", va="center", fontsize=8.5, linespacing=1.35, weight="bold" if dam else "normal")


def mui(a, x1, y1, x2, y2):
    a.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=PHU, lw=.9, shrinkA=0, shrinkB=0))


def tach(a, y1, y2, y3):
    a.plot([27, 27], [y1, y2], color=PHU, lw=.9); a.plot([23.5, 76.5], [y2, y2], color=PHU, lw=.9); mui(a, 23.5, y2, 23.5, y3); mui(a, 76.5, y2, 76.5, y3)


ax.text(0, 103, "A. Ho Chi Minh City", weight="bold", fontsize=9.5); ax2.text(0, 63, "B. Dhaka", weight="bold", fontsize=9.5)
hop(ax, 6, 89, 42, 10, "Screened by chest X-ray\nn = 30,135"); hop(ax, 6, 67, 42, 10, "Tested with Xpert Ultra\nn = 3,231")
hop(ax, 6, 45, 42, 10, "Valid Xpert Ultra result\nn = 3,160 (305 positive)"); hop(ax, 6, 23, 42, 10, "Public dataset, analysed here\nn = 2,708")
hop(ax, 58, 77, 46, 12, "Not tested (testing was offered mainly\nwhen the radiologist suspected TB)\nn = 26,904"); hop(ax, 58, 56, 46, 10, "Test failed, not repeated\nn = 71")
hop(ax, 58, 33, 46, 12, "Not included: incomplete demographic\ndata, age under 18 or no X-ray file\nn = 452 (25 positive)*")
hop(ax, 0, 1, 47, 12, "Xpert Ultra positive: n = 280\nprimary analysis", True); hop(ax, 53, 1, 47, 12, "Xpert Ultra negative: n = 2,428\nused for number of tests")
for y1, y2 in ((89, 77), (67, 55), (45, 33)):
    mui(ax, 27, y1, 27, y2)
for y in (83, 61, 39):
    mui(ax, 27, y, 58, y)
tach(ax, 23, 18, 13)
hop(ax2, 4, 46, 46, 13, f"Published sample, two Xpert-negative\nfilms for each positive one\nn = {D['hang']:,} ({D['hang_lao']:,} positive)")
hop(ax2, 58, 34, 46, 13, f"Identifier appears in more than one row\nn = {D['lap']:,} rows ({D['lap_lao']:,} positive),\nused only in a sensitivity analysis")
hop(ax2, 4, 23, 46, 10, f"One row per identifier, analysed here\nn = {D['nguoi']:,}"); mui(ax2, 27, 46, 27, 33); mui(ax2, 27, 40.5, 58, 40.5)
hop(ax2, 0, 1, 47, 12, f"Xpert positive: n = {D['lao']:,}\nmain analysis", True); hop(ax2, 53, 1, 47, 12, f"Xpert negative: n = {D['nguoi'] - D['lao']:,}\nused for number of tests"); tach(ax2, 23, 18, 13)
luu(fig, "hinh1-so-do")

# ---------- kiểm tra chéo ----------
def auc(d, y):
    h = np.unique(d, return_inverse=True)[1]; dem = np.bincount(h); hang_tb = np.cumsum(dem) - (dem - 1) / 2
    return (hang_tb[h][y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


print("AUC cũ/mới:", round(auc(cu, benh), 3), round(auc(moi, benh), 3), "(bài gốc 0,76 và 0,78)")
