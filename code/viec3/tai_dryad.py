"""Tải ảnh TP.HCM từ Dryad từng gói, thu nhỏ về PNG 512x512 rồi xoá gói gốc.

Cách 1 (tự tải):  python tai_dryad.py --khoa ~/.config/dryad.env
    dryad.env có hai dòng DRYAD_ID=... và DRYAD_SECRET=... (Dryad > My account > API account)
Cách 2 (tải tay): python tai_dryad.py --thu-muc ~/Downloads   (không xoá file của bạn)
Chạy lại được: gói nào xong rồi thì bỏ qua.
"""
import argparse, csv, hashlib, re, shutil, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anh import chuan_hoa, doc_dicom

GOC = Path(__file__).resolve().parents[2]
API = "https://datadryad.org"
PHIEN_BAN = "/api/v2/versions/352118/files?per_page=50"


def danh_sach(rq):
    r = rq.get(API + PHIEN_BAN, timeout=60); r.raise_for_status()
    f = [x for x in r.json()["_embedded"]["stash:files"] if x["path"].endswith(".zip")]
    if len(f) != 11:
        sys.exit(f"DỪNG: cần 11 gói ảnh, thấy {len(f)}")
    return sorted(f, key=lambda x: x["path"])


def lay_token(rq, tep):
    kv = dict(d.strip().split("=", 1) for d in Path(tep).expanduser().read_text().splitlines() if "=" in d)
    r = rq.post(API + "/oauth/token", timeout=60, data={"grant_type": "client_credentials",
                "client_id": kv["DRYAD_ID"].strip(), "client_secret": kv["DRYAD_SECRET"].strip()})
    if r.status_code != 200:
        sys.exit(f"DỪNG: Dryad không nhận khoá API (mã {r.status_code})")
    return r.json()["access_token"]


def ma_sha(tep):
    h = hashlib.sha256()
    with open(tep, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def xu_ly_goi(tep, ra, pid_hop_le):
    """Đọc từng file trong gói (không giải nén ra đĩa) -> PNG. Trả về thông tin kỹ thuật từng ảnh."""
    ket = []
    with zipfile.ZipFile(tep) as z:
        for m in z.infolist():
            ten = Path(m.filename).name
            if m.is_dir() or ten.startswith(".") or "__MACOSX" in m.filename:
                continue
            so = [s for s in re.findall(r"\d+", ten) if s in pid_hop_le]
            if len(so) != 1:
                sys.exit(f"DỪNG: không khớp được mã người cho file {ten}")
            a, am, tt = doc_dicom(z.read(m))
            Image.fromarray(chuan_hoa(a, am)).save(ra / f"{so[0]}.png")
            ket.append({"pid": so[0], **tt})
    return ket


def kiem_va_xu_ly(tep, ma, ra, pid):
    if ma_sha(tep) != ma:
        sys.exit(f"DỪNG: {tep.name} bị hỏng (sai mã kiểm tra)")
    return xu_ly_goi(tep, ra, pid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--khoa"); p.add_argument("--thu-muc"); p.add_argument("--luong", type=int, default=2, help="số gói xử lý cùng lúc")
    p.add_argument("--goc", default=GOC, help="thư mục có du-lieu/")
    a = p.parse_args()
    if bool(a.khoa) == bool(a.thu_muc):
        p.error("chọn đúng một: --khoa hoặc --thu-muc")
    G = Path(a.goc); ra, tam = G / "du-lieu/anh-hcm", G / "du-lieu/tam"
    ra.mkdir(parents=True, exist_ok=True); tam.mkdir(exist_ok=True)
    with open(G / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", encoding="utf-8-sig", newline="") as f:
        pid = {d["pid"].strip() for d in csv.DictReader(f)}
    nk = G / "du-lieu/anh-hcm-thong-tin.csv"
    xong = set()
    if nk.exists():
        with open(nk, newline="") as f:
            xong = {d["goi"] for d in csv.DictReader(f)}
    import requests
    rq = requests.Session(); viec = [x for x in danh_sach(rq) if x["path"] not in xong]

    def ghi(ten, ket):
        moi = not nk.exists()
        with open(nk, "a", newline="") as f:
            w = csv.DictWriter(f, ["goi", "pid", "photometric", "rows", "cols", "bits", "co_cua_so", "hang_may"])
            if moi:
                w.writeheader()
            w.writerows({"goi": ten, **k} for k in ket)
        print(f"{ten}: {len(ket)} ảnh", flush=True)
    if a.thu_muc:
        goc = Path(a.thu_muc).expanduser(); co = [x for x in viec if (goc / x["path"]).exists()]
        with ProcessPoolExecutor(a.luong) as ex:
            for x, ket in zip(co, ex.map(kiem_va_xu_ly, [goc / x["path"] for x in co], [x["digest"] for x in co], [ra] * len(co), [pid] * len(co))):
                ghi(x["path"], ket)
        print(f"Còn thiếu {len(viec) - len(co)} gói")
    else:
        for x in viec:
            if shutil.disk_usage(tam).free < x["size"] + 4e9:
                sys.exit("DỪNG: đĩa còn quá ít chỗ")
            tep = tam / x["path"]
            # requests tự bỏ khoá khi Dryad chuyển hướng sang kho lưu trữ khác
            dau = {"Authorization": "Bearer " + lay_token(rq, a.khoa)}
            with rq.get(API + x["_links"]["stash:download"]["href"], headers=dau, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tep, "wb") as f:
                    shutil.copyfileobj(r.raw, f, 1 << 22)
            ghi(x["path"], kiem_va_xu_ly(tep, x["digest"], ra, pid))
            tep.unlink()  # chỉ xoá file do chính script này tải về
    co = {f.stem for f in ra.glob("*.png")}
    print(f"Có {len(co & pid)}/{len(pid)} người; thiếu {len(pid - co)}")
    # ảnh có đúng là của người đó không: hãng máy ghi trong DICOM phải khớp hệ máy trong CSV
    with open(G / "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv", encoding="utf-8-sig", newline="") as f:
        he = {d["pid"].strip(): {"1": "jpi", "2": "drtech", "3": "konica"}[d["rad_system"].strip()] for d in csv.DictReader(f)}
    with open(nk, newline="") as f:
        dong = list(csv.DictReader(f))
    sai = [d["pid"] for d in dong if he[d["pid"]] not in d["hang_may"].lower()]
    print(f"Hãng máy trong DICOM khớp CSV: {len(dong) - len(sai)}/{len(dong)}; không khớp hoặc không ghi: {sai[:10]}")


if __name__ == "__main__":
    main()
