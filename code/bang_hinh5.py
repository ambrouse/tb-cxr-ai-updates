"""Bảng 2, Hình 2 và Hình 3: mọi lần cập nhật phần mềm thật (TP.HCM và Dhaka).

python -I code/bang_hinh5.py   (cần numpy, matplotlib; đọc du-lieu/, ket-qua/viec2.json, ket-qua/viec5-dhaka.json; ghi vào ket-qua/)
Số trong bảng lấy từ file kết quả; phần vẽ tính lại từ số liệu thô và phải khớp với file kết quả thì mới ghi ra.
"""
import json, re, sys
from pathlib import Path
import numpy as np
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC / "code"))
import viec2 as v, viec5 as w
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RA = GOC / "ket-qua"
MUC, PHU, TRUC, LUOI = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
MAT, THEM, NEN = "#f47230", "#257de0", "#b0b0b0"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8.5, "text.color": MUC, "axes.labelcolor": PHU, "axes.edgecolor": TRUC,
                     "xtick.color": PHU, "ytick.color": PHU, "axes.linewidth": .8, "pdf.fonttype": 42})
LOAI = {"nhay": "Approximately 90% sensitivity", "xn": "Same number of Xpert tests", "giu": "Unchanged threshold"}
BAN = lambda t: re.sub(r" (?=\d)", " v", t)  # "CAD4TB 6" -> "CAD4TB v6"

# ---------- gom số: mỗi lần cập nhật một mục ----------
k2, kd = json.loads((RA / "viec2.json").read_text()), json.loads((RA / "viec5-dhaka.json").read_text())
cu, moi, benh, _, _ = v.doc(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", json.loads((GOC / "code/cot.json").read_text()))
t_xn = k2["cung_xet_nghiem"]["nguong"]
MUC_CN = [dict(ten="INSIGHT CXR 3.1.0.0 to 3.9.0.1", noi="Ho Chi Minh City", cu=cu, moi=moi, benh=benh, ti_le=None, le=3,
               r={"nhay": k2["so_chinh"] | {"nguong": [v.T_CU, v.T_MOI]}, "xn": k2["cung_xet_nghiem"] | {"nguong": [v.T_CU, t_xn]},
                  "giu": k2["giu_nguong_cu"] | {"nguong": [v.T_CU, v.T_CU]}})]
ghep, b_dk, diem, mot = w.doc_dhaka(GOC / "du-lieu/dhaka")
assert ghep == "theo_dong" and kd["cach_so_nguong"] == "lon_hon_hoac_bang"
dk = kd["tap"]["mot_lan"]
for c, tc, m, tm in w.CAP:
    o = dk["cap"][f"{c} -> {m}"]
    MUC_CN.append(dict(ten=f"{c} to {m.split()[-1]}", noi="Dhaka", cu=diem[c][mot], moi=diem[m][mot], benh=b_dk[mot], ti_le=w.TI_LE_LAO, le=0,
                       r={"nhay": o["so_chinh"], "xn": o["cung_xet_nghiem"], "giu": o["giu_nguong_cu"]}))
for x in MUC_CN:  # tính lại từ số liệu thô, phải khớp file kết quả
    tr = w.trong_so(x["benh"], x["ti_le"])
    for ten, r in x["r"].items():
        a, b = r["nguong"]; bc, bm = x["cu"] >= a, x["moi"] >= b; g = x["benh"]
        assert (int((bc & bm & g).sum()), int((bc & ~bm & g).sum()), int((~bc & bm & g).sum()), int((~bc & ~bm & g).sum())) == tuple(r[q] for q in ("ca_hai_bao", "bi_mat", "duoc_them", "ca_hai_sot")), (x["ten"], ten)
        r["bao"] = [100 * float(tr[bc].sum() / tr.sum()), 100 * float(tr[bm].sum() / tr.sum())]

# ---------- chọn lại ngưỡng bản mới: cao nhất mà vẫn bắt ít nhất bằng bản cũ (cùng quy tắc với bootstrap) ----------
bang_nhau = {}
for x in MUC_CN:
    c, m = x["cu"][x["benh"]] >= x["r"]["nhay"]["nguong"][0], x["moi"][x["benh"]]; t = float(np.sort(m)[::-1][int(c.sum()) - 1]); n = m >= t
    bang_nhau[x["ten"]] = {"nguong": t, "ban_cu_bat": int(c.sum()), "ban_moi_bat": int(n.sum()), "bi_mat": int((c & ~n).sum()), "duoc_them": int((~c & n).sum()), "ti_le_mat": float((c & ~n).sum() / c.sum())}
(RA / "viec5-do-nhay-bang.json").write_text(json.dumps(bang_nhau, ensure_ascii=False, indent=1) + "\n")

# ---------- Bảng 2 ----------
so = lambda t, le: f"{t:g}" if le == 0 and abs(t - round(t, 1)) < 1e-9 else f"{t:.{le or 1}f}"
md = ["| Threshold of the newer version | Threshold abnormality score, older/newer | Classified as positive, %, older/newer | Detected by older version, n (%) | Detected by newer version, n (%) | Detected by both versions, n | Detected by older version only, n | Detected by newer version only, n | Missed by both versions, n | Proportion missed by newer version*, % (95% CI) |",
      "|---|---|---|---|---|---|---|---|---|---|"]


def dong(ten, r, le):
    lo, hi = r["ktc95"]; a = r["ca_hai_bao"] + r["bi_mat"]; b = r["ca_hai_bao"] + r["duoc_them"]; n = a + r["duoc_them"] + r["ca_hai_sot"]
    return (f"| {ten} | {so(r['nguong'][0], le)}/{so(r['nguong'][1], le)} | {r['bao'][0]:.1f}/{r['bao'][1]:.1f} | {a:,} ({100 * a / n:.1f}) | {b:,} ({100 * b / n:.1f}) | {r['ca_hai_bao']:,} | "
            f"{r['bi_mat']} | {r['duoc_them']} | {r['ca_hai_sot']} | {100 * r['bi_mat'] / a:.1f} ({100 * lo:.1f}–{100 * hi:.1f}) |")


nhom = lambda ten, noi, n: f"| **{ten}, {noi} (n = {n:,})** |" + " |" * 9  # dòng tên nhóm, chiếm cả hàng


for x in MUC_CN:
    a_, b_ = x["ten"].rsplit(" to ", 1); md.append(nhom(f"{BAN(a_)} and v{b_}", x["noi"], int(x["benh"].sum())))
    md += [dong(LOAI[ten] + ("†" if x["ti_le"] is None and ten == "nhay" else ""), r, x["le"]) for ten, r in x["r"].items()]
bao = {t: dk["cap"][k]["giu_nguong_cu"]["ti_le_bao_cu"] for t, k in (("CAD4TB 6", "CAD4TB 6 -> CAD4TB 7"), ("qXR 2", "qXR 2 -> qXR 3"))} | \
      {t: dk["cap"][k]["ti_le_bao_moi"] for t, k in (("CAD4TB 7", "CAD4TB 6 -> CAD4TB 7"), ("qXR 3", "qXR 2 -> qXR 3"))}
for i, (c, tc, m, tm) in enumerate(w.DOI_HANG):
    r = dk["doi_hang"][f"{c} -> {m}"] | {"bao": [100 * bao[c], 100 * bao[m]]}
    md += [nhom("Switch between products at approximately 90% sensitivity", "Dhaka", int(b_dk[mot].sum()))] if i == 0 else []
    md.append(dong(f"{BAN(c)} to {BAN(m)}", r, 0))
mc = [("p < 0.001" if (p := x["r"]["giu"]["mcnemar_p"]) < .001 else f"p = {p:.2f}") for x in MUC_CN]
(RA / "bang2.md").write_text("\n".join(md) + "\n\nCI: confidence interval; n: number of people with TB; TB: tuberculosis. The thresholds for approximately 90% sensitivity are those of the original studies [1,3]. "
                             "In Dhaka, the percentage classified as positive was weighted to a TB prevalence of 19%. For switches between products, the first product is shown as the older version and the second as the newer version. "
                             f"Exact McNemar test at the unchanged threshold: {mc[0]} for INSIGHT CXR, {mc[1]} for CAD4TB and {mc[2]} for qXR. "
                             "*Detected by older version only divided by detected by older version. †Registered primary outcome.\n")


def nhan(a, i, ten, phu):
    a.annotate(f"({'ABC'[i]}) {ten}", (0, 1), (0, 15), xycoords="axes fraction", textcoords="offset points", fontsize=8.5, weight="bold", color=MUC, va="bottom")
    a.annotate(phu, (0, 1), (0, 4), xycoords="axes fraction", textcoords="offset points", fontsize=8, color=PHU, va="bottom")


def luu(fig, ten):
    for duoi in ("png", "pdf"):
        fig.savefig(RA / f"{ten}.{duoi}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- Hình 2: điểm cũ và mới của người bệnh ----------
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), layout="constrained")
for i, (a, x) in enumerate(zip(ax, MUC_CN)):
    r = x["r"]["nhay"]; tc, tm = r["nguong"]; c, m = x["cu"][x["benh"]], x["moi"][x["benh"]]; bc, bm = c >= tc, m >= tm; toi = 1 if x["ti_le"] is None else 100; it = len(c) < 1000
    a.grid(color=LUOI, lw=.5); a.set_axisbelow(True)
    a.scatter(c[bc == bm], m[bc == bm], s=9 if it else 3.5, c=NEN, ec="white" if it else "none", lw=.3, alpha=1 if it else .45, zorder=2, rasterized=not it)
    for dk_, mau, dau in ((bc & ~bm, MAT, "v"), (~bc & bm, THEM, "^")):
        a.scatter(c[dk_], m[dk_], s=22 if it else 11, c=mau, marker=dau, ec="white", lw=.4 if it else .25, zorder=4)
    a.axvline(tc, color=PHU, lw=.9, ls=(0, (5, 3)), zorder=3); a.axhline(tm, color=PHU, lw=.9, ls=(0, (5, 3)), zorder=3)
    a_, b_ = x["ten"].rsplit(" to ", 1); a.set(xlim=(0, toi * 1.01), ylim=(0, toi * 1.01), xlabel=f"Abnormality score, v{a_.split()[-1]}", ylabel=f"Abnormality score, v{b_}", aspect="equal"); a.set_xticks(np.linspace(0, toi, 6)); a.set_yticks(np.linspace(0, toi, 6))
    nhan(a, i, a_.rsplit(" ", 1)[0], f"{x['noi']} (n = {len(c):,})")
    a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7.5)
diem_ = lambda mau, dau, co: plt.Line2D([], [], color=mau, marker=dau, ls="", ms=co, mec="white", mew=.4)
fig.legend([diem_(NEN, "o", 5), diem_(MAT, "v", 6.5), diem_(THEM, "^", 6.5), plt.Line2D([], [], color=PHU, lw=.9, ls=(0, (5, 3)))],
           ["Same result with both versions", "Detected by older version only", "Detected by newer version only", "Threshold"], loc="outside upper center", ncols=4, frameon=False, fontsize=8.5, handletextpad=.4, columnspacing=1.6)
luu(fig, "hinh2-diem-hai-ban")

# ---------- Hình 3: mất và thêm khi đổi ngưỡng bản mới ----------
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.05), sharey=True, layout="constrained")
DAU = {"nhay": ("o", 5.5), "xn": ("s", 5.2), "giu": ("D", 5)}
CHU = [{"nhay": (13, -7, "left"), "xn": (-6, -9, "right"), "giu": (0, 6, "center")},
       {"nhay": (1, 10, "left"), "xn": (4, 6, "left"), "giu": (6, 2, "left")},
       {"nhay": (12, -8, "left"), "xn": (6, 3, "left"), "giu": (-8, -2, "right")}]
for i, (a, x) in enumerate(zip(ax, MUC_CN)):
    tc = x["r"]["nhay"]["nguong"][0]; c, m = x["cu"][x["benh"]] >= tc, x["moi"][x["benh"]]
    gt, tong = w.cac_nguong(x["moi"], tr_ := w.trong_so(x["benh"], x["ti_le"])); phan = 100 * tong / tr_.sum()
    mat = 100 * np.searchsorted(np.sort(m[c]), gt, "left") / c.sum(); them = 100 * ((~c).sum() - np.searchsorted(np.sort(m[~c]), gt, "left")) / c.sum()
    a.grid(axis="y", color=LUOI, lw=.5); a.set_axisbelow(True)
    a.plot(phan, mat, color=MAT, lw=1.7, zorder=3); a.plot(phan, them, color=THEM, lw=1.7, zorder=3)
    for ten, r in x["r"].items():
        n = r["ca_hai_bao"] + r["bi_mat"]; dx, dy, canh = CHU[i][ten]
        for y, mau in ((100 * r["duoc_them"] / n, THEM), (100 * r["bi_mat"] / n, MAT)):
            a.plot([r["bao"][1]], [y], marker=DAU[ten][0], ms=DAU[ten][1], color=mau, mec="white", mew=.8, ls="", zorder=5)
        a.annotate(f"{100 * r['bi_mat'] / n:.1f}", (r["bao"][1], 100 * r["bi_mat"] / n), (dx, dy), textcoords="offset points", ha=canh, fontsize=7.5, zorder=6)
    a.set(xlim=(25, 90), ylim=(0, 16), xlabel="People classified as positive\nby newer version (%)")
    nhan(a, i, x["ten"].rsplit(" to ", 1)[0].rsplit(" ", 1)[0], x["noi"])
    a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7.5)
ax[0].set_ylabel("Relative to number of people with TB\ndetected by older version (%)")
xam = lambda k: plt.Line2D([], [], color=PHU, marker=DAU[k][0], ls="", ms=DAU[k][1], mec="white", mew=.5)
fig.legend([plt.Line2D([], [], color=MAT, lw=1.8), plt.Line2D([], [], color=THEM, lw=1.8), *(xam(k) for k in LOAI)], ["Detected by older version only", "Detected by newer version only", *LOAI.values()],
           loc="outside upper center", ncols=3, frameon=False, fontsize=8.5, handletextpad=.5, columnspacing=1.6)
luu(fig, "hinh3-theo-so-xet-nghiem")
print("Bảng 2, Hình 2, Hình 3: đã ghi, số vẽ khớp file kết quả ở", sum(len(x["r"]) for x in MUC_CN), "chỗ")
