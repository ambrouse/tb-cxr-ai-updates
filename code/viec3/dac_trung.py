"""Trích đặc trưng RAD-DINO (đứng yên) cho mọi bộ. Chạy trên máy có GPU và internet.

python dac_trung.py --nlm <thư mục> --chi-tai                                  # chỉ tải ảnh NLM, không cần GPU
python dac_trung.py --ra nguon.npz --nlm <thư mục> --tbx <thư mục TBX11K>
python dac_trung.py --ra hcm.npz --hcm <thư mục PNG> --csv <CSV Dryad>
"""
import argparse, csv, io, json, re, sys, urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anh import cho_nguoi, doc_anh

MODEL, BAN = "microsoft/rad-dino", "110cbc18d5133582e320b43d53bf5c44e410c936"
TB, LECH, CANH = 0.5307, 0.2583, 518
NLM = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
BO_NLM = {"shenzhen": ("Shenzhen-Hospital-CXR-Set/CXR_png/", r"CHNCXR_\d+_[01]\.png", 662, 336),
          "montgomery": ("Montgomery-County-CXR-Set/MontgomerySet/CXR_png/", r"MCUCXR_\d+_[01]\.png", 138, 58)}
# khoẻ, bệnh khác, lao hoạt động, chỉ lao cũ: theo bảng chia chính thức của TBX11K
DEM_TBX = {"train": (3000, 3000, 496, 104), "val": (800, 800, 164, 36)}
# ảnh này không có khung nào trong bản phát hành. Bảng chính thức có 104 ảnh chỉ lao cũ, file chỉ có 103; các loại khác khớp hết
THIEU_KHUNG = {"tb1199.png"}


def tai(url):
    for lan in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if lan == 3:
                raise


def nlm(bo, goc, gioi_han=None):
    """Ảnh chưa có trong thư mục goc thì tải về; rồi trả (mã, nhãn, đường dẫn)."""
    duong, mau, tong, lao = BO_NLM[bo]; goc = Path(goc) / bo; goc.mkdir(parents=True, exist_ok=True)
    ten = sorted(set(re.findall(mau, tai(NLM + duong + "index.html").decode())))
    if (len(ten), sum(t.endswith("_1.png") for t in ten)) != (tong, lao):
        sys.exit(f"DỪNG: {bo} có {len(ten)} ảnh, khác bản công bố")

    def mot(t):
        if not (goc / t).exists():
            b = tai(NLM + duong + t); Image.open(io.BytesIO(b)).verify()  # hỏng hoặc thiếu thì báo lỗi, không lưu
            (goc / (t + ".tam")).write_bytes(b); (goc / (t + ".tam")).replace(goc / t)
        return t[:-4], int(t[-5]), goc / t
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(mot, ten[:gioi_han]))


def tbx(goc, tap, dem=None):
    """Nhãn: lao hoạt động = 1; khoẻ, bệnh khác, chỉ lao cũ = 0."""
    goc = Path(goc)
    ds = [d.strip() for d in (goc / f"lists/TBX11K_{tap}.txt").read_text().splitlines() if d.strip()]
    js = json.loads((goc / f"annotations/json/TBX11K_{tap}.json").read_text())
    loai = {c["id"]: c["name"].lower() for c in js["categories"]}
    ten = {i["id"]: Path(i["file_name"]).name for i in js["images"]}
    nhan = {}
    for x in js["annotations"]:
        nhan.setdefault(ten[x["image_id"]], set()).add(loai[x["category_id"]])
    ra, so = [], [0, 0, 0, 0]
    for d in ds:
        n = nhan.get(Path(d).name, set())
        k = 0 if d.startswith("health") else 1 if d.startswith("sick") else 2 if any("active" in v for v in n) else 3
        if k == 3 and not any("obsolete" in v or "latent" in v for v in n) and Path(d).name not in THIEU_KHUNG:
            sys.exit(f"DỪNG: không rõ nhãn lao của {d}")
        so[k] += 1; ra.append((Path(d).stem, int(k == 2), goc / "imgs" / d))
    if tuple(so) != (dem or DEM_TBX[tap]):
        sys.exit(f"DỪNG: TBX11K {tap} đếm được {so}, khác bảng chính thức")
    yield from ra


def hcm(goc, tep_csv):
    with open(tep_csv, encoding="utf-8-sig", newline="") as f:
        for d in csv.DictReader(f):
            yield d["pid"].strip(), int(d["xpert_result"]), Path(goc) / f"{d['pid'].strip()}.png"


def thanh_tensor(a512):
    a = np.asarray(Image.fromarray(a512).resize((CANH, CANH), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    return torch.from_numpy((a - TB) / LECH).expand(3, -1, -1)


def trich(muc, may, lo=8, luong=8, da_xu_ly=False):
    """muc: list (mã, nhãn, đường dẫn) -> ma trận n x 1536. da_xu_ly: ảnh đã qua chuan_hoa lúc chuyển từ DICOM."""
    from transformers import AutoModel
    m = AutoModel.from_pretrained(MODEL, revision=BAN).eval().to(may)

    def nap(x):
        return thanh_tensor(doc_anh(x[2], da_xu_ly))
    ra = []
    with ThreadPoolExecutor(luong) as ex, torch.inference_mode():
        cho = deque(); bat_dau = list(range(0, len(muc), lo)); ke = iter(bat_dau)
        for i in bat_dau:
            while len(cho) < 6 and (j := next(ke, None)) is not None:  # nạp trước vài lô
                cho.append([ex.submit(nap, v) for v in muc[j:j + lo]])
            x = torch.stack([v.result() for v in cho.popleft()]).to(may)
            cho_nguoi(); h = m(x).last_hidden_state
            ra.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
            print(f"{min(i + lo, len(muc))}/{len(muc)}", end="\r", flush=True)
    return np.concatenate(ra)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ra"); p.add_argument("--nlm"); p.add_argument("--chi-tai", action="store_true")
    p.add_argument("--tbx"); p.add_argument("--hcm"); p.add_argument("--csv")
    a = p.parse_args(); may = "cuda" if torch.cuda.is_available() else "cpu"
    phan = []
    if a.nlm:
        phan += [("shenzhen", "nguon_train", nlm("shenzhen", a.nlm)), ("montgomery", "nguon_kt", nlm("montgomery", a.nlm))]
    if a.tbx:
        phan += [("tbx", "nguon_train", list(tbx(a.tbx, "train"))), ("tbx", "nguon_kt", list(tbx(a.tbx, "val")))]
    if a.hcm:
        phan += [("hcm", "hcm", list(hcm(a.hcm, a.csv)))]
    if a.chi_tai:
        return print("Đã có đủ ảnh NLM:", [(b, len(m)) for b, _, m in phan])
    X, y, ma, bo, tap = [], [], [], [], []
    for b, t, muc in phan:
        print(b, t, len(muc)); X.append(trich(muc, may, da_xu_ly=b == "hcm"))
        y += [m[1] for m in muc]; ma += [m[0] for m in muc]; bo += [b] * len(muc); tap += [t] * len(muc)
    np.savez_compressed(a.ra, X=np.concatenate(X), y=np.array(y), ma=np.array(ma), bo=np.array(bo), tap=np.array(tap))
    print("Đã ghi", a.ra)


if __name__ == "__main__":
    main()
