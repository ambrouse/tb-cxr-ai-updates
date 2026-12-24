"""Bảng 3 và Hình 4: so các cách cập nhật trên model mở (Việc 3-4).

Chạy: python -I code/bang_hinh4.py [ket-qua/viec34.json] [thư mục ra]   (cần matplotlib; mọi số lấy từ file json)
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOC = Path(__file__).resolve().parent.parent
KQ = Path(sys.argv[1]) if len(sys.argv) > 1 else GOC / "ket-qua/viec34.json"
RA = Path(sys.argv[2]) if len(sys.argv) > 2 else GOC / "ket-qua"
MUC, PHU, TRUC, LUOI, CHINH, NHAT = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#257de0", "#dfe9f6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "text.color": MUC, "axes.labelcolor": PHU, "axes.edgecolor": TRUC, "xtick.color": PHU, "ytick.color": MUC,
                     "axes.linewidth": .8, "svg.fonttype": "none", "pdf.fonttype": 42})
TEN = {"chi_doi_seed": "Retraining with a new\nrandom seed alone", "toan_bo": "Full retraining", "lora": "LoRA", "lwf": "Learning without Forgetting",
       "fd": "Focal Distillation", "nhanh": "Separate branch", "cua_ta": "Selected experts\n(proposed method)", "ngau_nhien": "Randomly selected\nexperts (control)"}
kq = json.loads(KQ.read_text())


def ktc(v, so=1):
    noi = " to " if min(v) < 0 else "–"; return f"{v[0]:.{so}f}{noi}{v[1]:.{so}f}".replace("-", "−")  # có số âm thì viết "to"


def bang(o, n_nguoi=2708):
    g, c = o["model_goc"], o["cach"]
    md = [f"| Original model | – | – | – | {g['do_nhay']:.1f} | {g['do_dac_hieu']:.1f} | {kq['auc_model_goc']:.3f} | – | – |"]
    for k, ten in TEN.items():
        if k not in c:
            continue
        v, s = c[k], o["so_sanh"].get(f"cua_ta - {k}")
        p = "–" if s is None else (lambda x, sao: ("<0.001" if x < .001 else ">0.999" if x > .999 else f"{x:.3f}") + sao)(s.get("p_holm", s["p"]), "†" if "p_holm" in s else "")
        md.append(f"| {ten.replace(chr(10), ' ')} | {v['mat']:.1f} | {v['them']:.1f} | {v['mat_tren_100']:.1f} ({ktc(v['mat_ktc'])}) | {v['do_nhay']:.1f} ({ktc(v['do_nhay_ktc'])}) | "
                  f"{v['do_dac_hieu']:.1f} | {v['auc']:.3f} | {'–' if s is None else '{:.1f} ({})'.format(s['chenh_mat'], ktc(s['chenh_mat_ktc'])).replace('-', '−')} | {p} |")
    return [f"| **{g['xet_nghiem']:,} of {n_nguoi:,} people ({100 * g['xet_nghiem'] / n_nguoi:.1f}%) classified as positive, {{}}** |" + " |" * 8, *md]


A, B = bang(kq["chinh"]), bang(kq["phu"])
A[0], B[0] = A[0].format("as with the original model at its own threshold (primary analysis)"), B[0].format("as with the older INSIGHT CXR version (secondary analysis)")
chu = ("| Method | Detected by original model only, n | Detected by updated model only, n | Proportion missed by updated model*, % (95% CI) | Sensitivity, % (95% CI) | Specificity, % | AUC | Difference in proportion missed, proposed method minus comparator, percentage points (95% CI) | p value |\n|---|---|---|---|---|---|---|---|---|\n"
       + "\n".join(A + B)
       + "\n\nAUC: area under the receiver operating characteristic curve; CI: confidence interval; LoRA: low-rank adaptation. Values are means over five random seeds. *Detected by original model only divided by detected by original model. †Holm-adjusted for the four secondary comparisons. AUCs were calculated from the pooled scores of all test folds, which underestimates the AUC of some methods, mainly LoRA; AUCs within folds are shown in Table S11.\n")
(RA / "bang3.md").write_text(chu)

o = kq["chinh"]; ten = [k for k in TEN if k in o["cach"]]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 0.44 * len(ten) + 1.3), sharey=True, gridspec_kw=dict(wspace=.08))
y = list(range(len(ten)))[::-1]; nhieu = o["cach"]["chi_doi_seed"]
a.axvspan(*nhieu["mat_ktc"], color=NHAT, lw=0, zorder=0)
b.axvline(o["model_goc"]["do_nhay"], color=PHU, lw=1.1, ls=(0, (6, 4)), zorder=1)
b.text(o["model_goc"]["do_nhay"], len(ten) - .35, "Original model", color=PHU, fontsize=8, ha="center", va="bottom")
a.text(sum(nhieu["mat_ktc"]) / 2, len(ten) - .35, "Random seed alone", color=PHU, fontsize=8, ha="center", va="bottom")
for ax, so, k in ((a, "mat_tren_100", "mat_ktc"), (b, "do_nhay", "do_nhay_ktc")):
    ax.grid(axis="x", color=LUOI, lw=.6); ax.set_axisbelow(True); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
    for yy, c in zip(y, ten):
        v = o["cach"][c]; ta = c == "cua_ta"
        ax.plot(v[k], [yy, yy], color=CHINH, lw=2.6 if ta else 1.6, solid_capstyle="butt", zorder=3)
        ax.scatter([v[so]], [yy], s=62 if ta else 40, c=CHINH, ec="white", lw=1, zorder=4)
a.set(yticks=y, ylim=(-.6, len(ten) - .4), xlabel="Proportion missed by updated model (%)"); a.set_xlim(left=0)
a.set_yticklabels([TEN[k] for k in ten]); a.get_yticklabels()[ten.index("cua_ta")].set_weight("bold")
b.set_xlabel("Sensitivity (%)")
for ax_, chu_ in ((a, "(A)"), (b, "(B)")): ax_.annotate(chu_, (0, 1), (0, 14), xycoords="axes fraction", textcoords="offset points", weight="bold", fontsize=9, va="bottom")
for duoi in ("png", "pdf"):
    fig.savefig(RA / f"hinh4-cach-cap-nhat.{duoi}", dpi=300, bbox_inches="tight", facecolor="white")
print("Đã ghi bang3.md và hinh4-cach-cap-nhat")
