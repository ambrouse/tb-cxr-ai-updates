"""Thăm dò, thêm sau khi đã biết mọi kết quả: trong lúc chuyển phiên bản, chạy song song hai bản và coi là dương tính nếu MỘT TRONG HAI bản dương tính.

So với (1) bản cũ một mình và (2) bản mới một mình khi hạ ngưỡng cho tới cùng số xét nghiệm. Ngưỡng của hai bản là ngưỡng công bố cho độ nhạy khoảng 90%.
python -I code/viec6.py        (đọc du-lieu/, ghi ket-qua/viec6-song-song.json)
"""
import json, sys
from pathlib import Path
import numpy as np
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC / "code"))
import viec2 as v, viec5 as w


def song_song(cu, moi, benh, tc, tm, ti_le=None):
    tr = w.trong_so(benh, ti_le); c, m = cu >= tc, moi >= tm; h = c | m; phan = lambda q: float(tr[q].sum() / tr.sum())
    gt = np.unique(moi); bao = np.array([phan(moi >= t) for t in gt]); t = float(gt[bao <= phan(h) + 1e-12].min()); n = moi >= t  # ngưỡng thấp nhất mà bản mới không báo nhiều hơn cách song song
    d = lambda q: {"bat": int((q & benh).sum()), "do_nhay": float((q & benh).sum() / benh.sum()), "duong_tinh": phan(q), "sot_nguoi_cu": int((c & ~q & benh).sum())}
    return {"nguoi_benh": int(benh.sum()), "ban_cu": d(c), "ban_moi": d(m), "mot_trong_hai": d(h), "ban_moi_cung_so_xet_nghiem": d(n) | {"nguong": t},
            "xet_nghiem_them_so_voi_ban_cu": phan(h) / phan(c) - 1, "xet_nghiem_them_so_voi_ban_moi": phan(h) / phan(m) - 1}


if __name__ == "__main__":
    # thử tay: 4 người bệnh, 4 người không; bản cũ bắt 1,2; bản mới bắt 2,3
    b = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool); x = np.array([.9, .8, .1, .1, .9, .1, .1, .1]); y = np.array([.1, .8, .9, .2, .1, .9, .1, .1]); k = song_song(x, y, b, .5, .5)
    assert (k["ban_cu"]["bat"], k["ban_moi"]["bat"], k["mot_trong_hai"]["bat"], k["mot_trong_hai"]["duong_tinh"], k["ban_moi"]["sot_nguoi_cu"]) == (2, 2, 3, 5 / 8, 1)
    cu, moi, benh, _, _ = v.doc(GOC / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", json.loads((GOC / "code/cot.json").read_text())); ra = {"INSIGHT CXR 3.1.0.0 -> 3.9.0.1": song_song(cu, moi, benh, v.T_CU, v.T_MOI)}
    _, b_dk, diem, mot = w.doc_dhaka(GOC / "du-lieu/dhaka")
    for c, tc, m, tm in w.CAP: ra[f"{c} -> {m}"] = song_song(diem[c][mot], diem[m][mot], b_dk[mot], tc, tm, w.TI_LE_LAO)
    (GOC / "ket-qua/viec6-song-song.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1) + "\n")
    for t, k in ra.items():
        print(t); [print(f"   {n:28s} bắt {k[n]['bat']:5d} ({100 * k[n]['do_nhay']:.1f}%), dương tính {100 * k[n]['duong_tinh']:.1f}%, sót người bản cũ bắt được: {k[n]['sot_nguoi_cu']}") for n in ("ban_cu", "ban_moi", "mot_trong_hai", "ban_moi_cung_so_xet_nghiem")]
        print(f"   xét nghiệm thêm: {100 * k['xet_nghiem_them_so_voi_ban_cu']:.1f}% so với bản cũ, {100 * k['xet_nghiem_them_so_voi_ban_moi']:.1f}% so với bản mới; ngưỡng bản mới cùng số xét nghiệm {k['ban_moi_cung_so_xet_nghiem']['nguong']:g}")
