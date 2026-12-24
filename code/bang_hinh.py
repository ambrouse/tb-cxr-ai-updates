"""Bảng 1, Bảng 2 và Hình 1-3 cho phần phần mềm thật (Việc 2).

Chạy: python -I code/bang_hinh.py   (cần numpy, matplotlib; đọc du-lieu/, ghi vào ket-qua/)
Mọi con số lấy từ CSV công khai, trừ sơ đồ Hình 1 lấy từ bài gốc (doi 10.1371/journal.pdig.0000813).
"""
import csv, json, sys
from pathlib import Path
import numpy as np
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC / "code"))
import viec2 as v
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RA = GOC / "ket-qua"
cot = json.loads((GOC / "code/cot.json").read_text())
cu, moi, benh, nhom, _ = v.doc(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", cot)
dong = list(csv.DictReader(open(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", encoding="utf-8-sig")))
kq = json.loads((RA / "viec2.json").read_text())
KIEU = "lon_hon_hoac_bang"
MUC, PHU, TRUC, LUOI = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
MAT, THEM, NEN = "#f47230", "#257de0", "#b0b0b0"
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


# ---------- Bảng 2: bảng chéo hai phiên bản, tách theo nhóm ----------
def dong2(ten, r):
    lo, hi = r["ktc95"]
    return (f"| {ten} | {sum(r[k] for k in ('ca_hai_bao','bi_mat','duoc_them','ca_hai_sot'))} | {r['ban_cu_bat']} | {r['ca_hai_bao']} | "
            f"{r['bi_mat']} | {r['duoc_them']} | {r['ca_hai_sot']} | {r['ti_le_mat']:.1%} ({lo:.1%}-{hi:.1%}) |")


ten_en = {"gioi": ("Sex*", {"mã 0": "code 0", "mã 1": "code 1"}), "tuoi": ("Age", {"dưới 55": "18-54 years", "từ 55": "55 years or older"}),
          "tien_su_lao": ("Past history of TB", {"có": "yes", "không": "no"}), "trieu_chung": ("Any of the four symptoms", {"có": "yes", "không": "no"}),
          "he_may": ("X-ray system", {"JPI": "JPI Healthcare", "DRTECH": "DRTECH", "Konica Minolta": "Konica Minolta"})}
md = ["| Group | TB, n | Detected by older version | Detected by both | Lost | Gained | Missed by both | Lost / detected by older version (95% CI) |", "|---|---|---|---|---|---|---|---|",
      dong2("**All, recalibrated threshold (primary)**", kq["so_chinh"]),
      dong2("All, same number of tests", kq["cung_xet_nghiem"]), dong2("All, threshold not changed", kq["giu_nguong_cu"])]
for k, (ten, gt) in ten_en.items():
    md += [dong2(f"{ten}: {gt[g]}", r) for g, r in kq["theo_nhom"][k].items()]
(RA / "bang2.md").write_text("\n".join(md) + "\n\nGroup rows use the recalibrated threshold and are descriptive only. *Coded 0/1 without labels in the public file.\n")


def luu(fig, ten):
    for duoi in ("png", "pdf"):
        fig.savefig(RA / f"{ten}.{duoi}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- Hình 1: sơ đồ người tham gia ----------
fig, ax = plt.subplots(figsize=(6.6, 5.6)); ax.set(xlim=(-1, 105), ylim=(0, 100)); ax.axis("off")


def hop(x, y, w, h, chu, dam=False):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=PHU, lw=.9))
    ax.text(x + w / 2, y + h / 2, chu, ha="center", va="center", fontsize=8.5, linespacing=1.35, weight="bold" if dam else "normal")


def mui(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=PHU, lw=.9, shrinkA=0, shrinkB=0))


hop(6, 89, 42, 10, "Screened by chest X-ray\nn = 30,135"); hop(6, 67, 42, 10, "Tested with Xpert Ultra\nn = 3,231")
hop(6, 45, 42, 10, "Valid Xpert Ultra result\nn = 3,160 (305 positive)"); hop(6, 23, 42, 10, "Public dataset, analysed here\nn = 2,708")
hop(58, 77, 46, 12, "Not tested (testing was offered mainly\nwhen the radiologist suspected TB)\nn = 26,904"); hop(58, 56, 46, 10, "Test failed, not repeated\nn = 71")
hop(58, 33, 46, 12, "Not included: incomplete demographic\ndata, age under 18 or no X-ray file\nn = 452 (25 positive)*")
hop(0, 1, 47, 12, "Xpert Ultra positive: n = 280\nprimary analysis", True); hop(53, 1, 47, 12, "Xpert Ultra negative: n = 2,428\nused for number of tests")
for a, b in ((89, 77), (67, 55), (45, 33)):
    mui(27, a, 27, b)
for y in (83, 61, 39):
    mui(27, y, 58, y)
ax.plot([27, 27], [23, 18], color=PHU, lw=.9); ax.plot([23.5, 76.5], [18, 18], color=PHU, lw=.9)
mui(23.5, 18, 23.5, 13); mui(76.5, 18, 76.5, 13)
luu(fig, "hinh1-so-do")

# ---------- Hình 2: điểm cũ và mới của 280 người bệnh ----------
c, m = cu[benh], moi[benh]
bc, bm = v.bao(c, v.T_CU, KIEU), v.bao(m, v.T_MOI, KIEU)
fig, ax = plt.subplots(figsize=(5.4, 5.2))
ax.grid(color=LUOI, lw=.6); ax.set_axisbelow(True)
giong = bc == bm
ax.scatter(c[giong], m[giong], s=24, c=NEN, ec="white", lw=.6, zorder=2, label=f"Same result in both versions (n = {giong.sum()})")
ax.scatter(c[bc & ~bm], m[bc & ~bm], s=58, c=MAT, marker="v", ec="white", lw=1, zorder=4, label=f"Lost after the update (n = {(bc & ~bm).sum()})")
ax.scatter(c[~bc & bm], m[~bc & bm], s=58, c=THEM, marker="^", ec="white", lw=1, zorder=4, label=f"Gained after the update (n = {(~bc & bm).sum()})")
ax.axvline(v.T_CU, color=PHU, lw=1.1, ls=(0, (6, 4)), zorder=3); ax.axhline(v.T_MOI, color=PHU, lw=1.1, ls=(0, (6, 4)), zorder=3)
ax.set(xlim=(0, 1.01), ylim=(0, 1.01), xlabel="Abnormality score, older version (3.1.0.0)", ylabel="Abnormality score, newer version (3.9.0.1)")
hopn = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=.9)
ax.text(v.T_CU + .012, .02, "threshold 0.217", color=PHU, fontsize=8, bbox=hopn, zorder=5)
ax.text(.99, v.T_MOI - .018, "threshold 0.480", color=PHU, fontsize=8, ha="right", va="top", bbox=hopn, zorder=5)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=8.5, handletextpad=.4, labelspacing=.35)
luu(fig, "hinh2-diem-hai-ban")

# ---------- Hình 3: số ca mất / được thêm khi đổi ngưỡng bản mới ----------
ng = np.unique(moi)
xn = np.array([(moi >= t).sum() for t in ng]); mat = np.array([(bc & (m < t)).sum() for t in ng]); them = np.array([(~bc & (m >= t)).sum() for t in ng])
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.grid(axis="y", color=LUOI, lw=.6); ax.set_axisbelow(True)
ax.plot(xn, mat, color=MAT, lw=2, drawstyle="steps-post", zorder=4); ax.plot(xn, them, color=THEM, lw=2, drawstyle="steps-post", zorder=4)
ax.set(xlim=(1200, 2400), ylim=(0, 50), xlabel="People sent for a sputum test by the newer version", ylabel="People with TB")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
diem = [(kq["cung_xet_nghiem"]["ban_moi"], kq["cung_xet_nghiem"]["bi_mat"], "Same number of tests\nas older version", "right"),
        (int((moi >= v.T_MOI).sum()), kq["so_chinh"]["bi_mat"], "Recalibrated\n(threshold 0.480)", "left"),
        (int((moi >= v.T_CU).sum()), kq["giu_nguong_cu"]["bi_mat"], "Threshold not changed\n(0.217)", "right")]
for x, y, chu, ben in diem:
    ax.axvline(x, color=PHU, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ax.text(x + (8 if ben == "left" else -8), 49.5, f"{chu}\n{x:,} tests", ha=ben, va="top", fontsize=8, color=PHU, bbox=hopn, zorder=5)
    ax.scatter([x], [y], s=46, c=MAT, ec="white", lw=1.2, zorder=6)
    ax.text(x - 10, y + (1.2 if y == 1 else -1.1), f"{y} lost", ha="right", va="bottom" if y == 1 else "top", fontsize=8.5, zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
ax.spines[["top", "right"]].set_visible(False)
ax.legend([plt.Line2D([], [], color=MAT, lw=2), plt.Line2D([], [], color=THEM, lw=2)],
          ["Lost: detected by older version, missed by newer", "Gained: missed by older version, detected by newer"],
          loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=8.5, ncols=1, labelspacing=.3)
luu(fig, "hinh3-theo-so-xet-nghiem")


# ---------- kiểm tra chéo ----------
def auc(d, y):
    h = np.unique(d, return_inverse=True)[1]; dem = np.bincount(h); hang_tb = np.cumsum(dem) - (dem - 1) / 2
    return (hang_tb[h][y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


print("AUC cũ/mới:", round(auc(cu, benh), 3), round(auc(moi, benh), 3), "(bài gốc 0,76 và 0,78)")
print("Trung vị người bệnh cũ/mới:", np.median(c), np.median(m))
print("Hình 3 khớp JSON:", all(int(mat[xn == x][0]) == y for x, y, *_ in diem if (xn == x).any()), [int((xn == x).sum()) for x, *_ in diem])
