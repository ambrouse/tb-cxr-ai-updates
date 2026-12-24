"""Một hàm xử lý ảnh duy nhất cho mọi bộ dữ liệu (phụ lục, mục 2), và phần tự nghỉ khi máy nóng."""
import glob, io, os, time
from pathlib import Path
import numpy as np
from PIL import Image

CO = 512
_CHO = {"luc": 0.0, "co": False}


def chuan_hoa(a, am_ban=False):
    """Mảng xám 2 chiều bất kỳ -> uint8 512x512."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"cần ảnh xám 2 chiều, nhận {a.shape}")
    lo, hi = np.percentile(a, [0.5, 99.5])
    if not hi > lo:
        raise ValueError("ảnh một màu")
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    if am_ban:
        a = 1 - a
    im = Image.fromarray(np.round(a * 255).astype(np.uint8))
    w, h = im.size
    if min(w, h) != CO:
        s = CO / min(w, h)
        im = im.resize((max(CO, round(w * s)), max(CO, round(h * s))), Image.Resampling.BICUBIC)
    w, h = im.size
    x, y = (w - CO) // 2, (h - CO) // 2
    return np.asarray(im.crop((x, y, x + CO, y + CO)))


def doc_png(nguon):
    im = Image.open(io.BytesIO(nguon) if isinstance(nguon, bytes) else nguon)
    if im.mode in ("RGB", "RGBA", "P", "LA"):
        im = im.convert("RGB").convert("L")
    return np.asarray(im)


def doc_anh(duong, da_xu_ly):
    """Ảnh 512x512 đã qua chuan_hoa đúng một lần. da_xu_ly: PNG do tai_dryad.py ghi ra, đã qua rồi nên chỉ đọc."""
    if not da_xu_ly:
        return chuan_hoa(doc_png(duong))
    a = np.asarray(Image.open(duong))
    if a.shape != (CO, CO) or a.dtype != np.uint8:
        raise ValueError(f"{duong} chưa qua chuan_hoa: {a.shape} {a.dtype}")
    return a


def doc_dicom(nguon):
    """-> (mảng, có phải âm bản không, thông tin kỹ thuật để kiểm tra; không giữ thông tin người)."""
    import pydicom
    from pydicom.pixels import apply_voi_lut
    ds = pydicom.dcmread(io.BytesIO(nguon) if isinstance(nguon, bytes) else nguon)
    a = ds.pixel_array
    if "VOILUTFunction" in ds and not str(ds.VOILUTFunction or "").strip():
        del ds.VOILUTFunction  # để trống thì theo chuẩn DICOM là LINEAR
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., :3].mean(-1)
    elif a.ndim == 3:
        if a.shape[0] != 1:
            raise ValueError(f"DICOM có {a.shape[0]} khung hình")
        a = a[0]
    else:
        a = apply_voi_lut(a, ds)
    pi = str(ds.get("PhotometricInterpretation", ""))
    tt = {"photometric": pi, "rows": int(ds.Rows), "cols": int(ds.Columns), "bits": int(ds.get("BitsStored", 0)),
          "co_cua_so": "WindowCenter" in ds or "VOILUTSequence" in ds, "hang_may": str(ds.get("Manufacturer", ""))}
    return a, pi == "MONOCHROME1", tt


def nhiet():
    """Nhiệt độ cao nhất của máy (độ C); máy không có cảm biến thì 0."""
    t = [int(open(f).read()) / 1000 for f in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    return max(t, default=0)


def co_nguoi_cho():
    """Có việc khác đang chờ máy không. Biến môi trường NHUONG_KHI: các mẫu đường dẫn, có tệp khác rỗng nghĩa là có."""
    if time.time() - _CHO["luc"] > 1:
        _CHO.update(luc=time.time(), co=False)
        for f in (f for m in os.environ.get("NHUONG_KHI", "").split(":") if m for f in glob.glob(os.path.expanduser(m))):
            try:
                _CHO["co"] |= os.path.getsize(f) > 0
            except OSError:
                pass  # tệp vừa bị xoá: người đó xong rồi
    return _CHO["co"]


MUC, TRAN = (68., 64.), 75.  # chạm mức đầu thì nghỉ, dưới mức sau mới chạy lại; tệp chỉnh mức không được vượt trần


def muc_nhiet():
    """Tệp trong biến môi trường MUC_NHIET (ví dụ "66 62") đổi được mức lúc đang chạy; không có hoặc sai thì dùng MUC."""
    try:
        nong, nguoi = map(float, Path(os.environ["MUC_NHIET"]).expanduser().read_text().split())
        if 40 <= nguoi < nong <= TRAN:
            return nong, nguoi
    except (KeyError, OSError, ValueError):
        pass
    return MUC


def cho_nguoi(thoi=None):
    """Máy dùng chung: nóng quá thì nghỉ một chút. Có người chờ thì giữ mát hơn 2 độ. False = hàm thoi bảo đừng chờ nữa."""
    nong, nguoi = muc_nhiet(); bot = 2 * co_nguoi_cho()
    if nhiet() >= nong - bot:
        while nhiet() >= nguoi - bot:
            if thoi and thoi():
                return False
            time.sleep(.1)
    return True
