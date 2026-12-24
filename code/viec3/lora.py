"""Cập nhật bằng LoRA (thay-doi-ke-hoach.md, bổ sung 2). Phải chạy qua cả RAD-DINO nên cần GPU.

python lora.py --anh <thư mục PNG> --dac-trung nguon.npz hcm.npz --csv <CSV> --goc goc.pt --ra lora --phut 30
Mỗi lần gọi chạy tối đa --phut phút rồi lưu chỗ đang dở và thoát, để nhả GPU cho người khác. Thấy người xếp hàng thì nhả ngay
(biến môi trường NHUONG_GPU: tệp khác rỗng nghĩa là có người chờ GPU).
Mã thoát: 0 = xong hết (đã ghi <ra>.npz), 75 = còn việc, gọi lại.
"""
import argparse, copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chay, dac_trung, moe
from anh import cho_nguoi, doc_anh, nhiet

CAU_HINH = [dict(lr=l, hang=h) for l in (1e-4, 3e-4) for h in (4, 8, 16)]
VONG, LO, NHO = 20, 32, 8  # mỗi lô 32 tính thành 4 phần nhỏ rồi cộng gradient, để kịp nghỉ khi máy nóng


CHO_LAU = 300  # nghỉ chừng này giây mà máy vẫn nóng (phòng tắt máy lạnh) thì lưu rồi nhả GPU
NHUONG_TU = math.inf  # từ lúc này trở đi thì nhường; main đặt 3 phút sau khi vào, để khúc nào cũng tiến được một ít


def phai_nhuong():
    t = os.environ.get("NHUONG_GPU")
    try:
        return bool(t) and time.time() > NHUONG_TU and os.path.getsize(os.path.expanduser(t)) > 0
    except OSError:
        return False


class QuaNong(Exception):
    """Nghỉ mãi máy vẫn nóng, hoặc đang nghỉ thì có người cần GPU."""


def nghi():
    het = time.time() + CHO_LAU
    if not cho_nguoi(lambda: time.time() > het or phai_nhuong()):
        raise QuaNong


class LopLoRA(nn.Module):
    def __init__(self, goc, hang):
        super().__init__()
        self.goc = goc
        self.A = nn.Parameter(torch.empty(goc.in_features, hang)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(hang, goc.out_features))

    def forward(self, x):
        return self.goc(x) + x @ self.A @ self.B


class RadLoRA(nn.Module):
    """RAD-DINO + phần chấm điểm của model gốc, cả hai đứng yên; chỉ LoRA được học."""
    def __init__(self, nen, dau, hang, seed):
        super().__init__()
        self.nen, self.dau = nen.eval().requires_grad_(False), copy.deepcopy(dau).eval().requires_grad_(False)
        torch.manual_seed(seed)
        lop = [(m, t) for m in self.nen.modules() for t in ("q_proj", "v_proj") if isinstance(getattr(m, t, None), nn.Linear)]
        if len(lop) != 2 * self.nen.config.num_hidden_layers:
            raise RuntimeError(f"tìm thấy {len(lop)} lớp q, v")
        for m, t in lop:
            setattr(m, t, LopLoRA(getattr(m, t), hang))

    def forward(self, a):
        """a: ảnh uint8 [n, cạnh, cạnh] -> (điểm, trọng số expert)."""
        x = ((a.float() / 255 - dac_trung.TB) / dac_trung.LECH)[:, None].expand(-1, 3, -1, -1)
        h = self.nen(x).last_hidden_state
        return self.dau(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float())


@torch.no_grad()
def cham(m, A, lo=8):
    """Chấm ở 32-bit, nên LoRA chưa học cho đúng điểm của model gốc."""
    ra = []
    for a in A.split(lo):
        nghi(); ra.append(m(a)[0].float().cpu())
    return torch.cat(ra).numpy()


def hoc(m, A, y, lr, seed, tam, het_gio=math.inf, lo=LO, vong=VONG, bien_dich=False):
    """Train tại chỗ, chạy tiếp từ tệp tam nếu có. True = học xong; False = phải nghỉ. Cách nào cũng đã lưu vào tam."""
    may = A.device.type; P = {k: p for k, p in m.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(P.values(), lr, weight_decay=moe.WD); buoc, n, moi = 0, len(A), len(A) // lo
    if Path(tam).exists():
        d = torch.load(tam, map_location=A.device, weights_only=True); buoc = d["buoc"]; opt.load_state_dict(d["opt"])
        with torch.no_grad():
            for k, p in P.items():
                p.copy_(d["p"][k])

    def luu():
        torch.save({"buoc": buoc, "opt": opt.state_dict(), "p": {k: p.detach() for k, p in P.items()}}, str(tam) + ".moi")
        Path(str(tam) + ".moi").replace(tam)
    y = y.float(); pw = (y == 0).sum() / (y == 1).sum(); f = torch.compile(m) if bien_dich else m
    while buoc < vong * moi:
        if time.time() > het_gio or phai_nhuong():
            luu(); return False
        e, b = divmod(buoc, moi)
        i = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + e))[b * lo:(b + 1) * lo].to(A.device)
        opt.zero_grad(); phan_nho = i.split(min(NHO, lo))
        for q in phan_nho:
            try:
                nghi()
            except QuaNong:  # bỏ bước đang tính dở (chưa cập nhật gì), lần sau tính lại đúng bước này
                luu(); return False
            with torch.autocast(may, dtype=torch.bfloat16, enabled=may == "cuda"):
                z, g = f(A[q])
            mat = F.binary_cross_entropy_with_logits(z.float(), y[q], pos_weight=pw) + moe.PHAT_DEU * (g.shape[1] * (g.float().mean(0) ** 2).sum() - 1)
            (mat * len(q) / lo).backward()
        opt.step(); buoc += 1
    luu(); return True


def danh_sach_viec(phan, nhom, seeds):
    """Chọn cấu hình trước (một lần chia trong), rồi train đủ seed. -> (tên, học ai, chấm ai, thông tin)."""
    for f in range(chay.SO_PHAN):
        h = np.flatnonzero(phan != f); trong = chay.chia(nhom[h], chay.SO_TRONG, chay.HAT + 1)
        for c in range(len(CAU_HINH)):
            yield f"chon-{f}-{c}", h[trong != 0], h[trong == 0], {"f": f, "ch": c, "seed": seeds[0]}
        for s in seeds:
            yield f"cham-{f}-{s}", h, np.flatnonzero(phan == f), {"f": f, "ch": None, "seed": s}


def chon(ra, f, phan, nhom, seeds, zc, nguong, y):
    """Cùng luật với chay.chon_cau_hinh."""
    nk = []
    for ten, _, k, tt in danh_sach_viec(phan, nhom, seeds):
        if tt["f"] == f and tt["ch"] is not None:
            bc = zc[k] >= nguong; t, l = chay.dem(bc, chay.bao_top(np.load(ra / f"{ten}.npz")["diem"], int(bc.sum())), y[k])
            nk.append({**CAU_HINH[tt["ch"]], "them": t, "mat": l})
    return min(nk, key=lambda x: (-(x["them"] - x["mat"]), x["mat"])), nk


def chay_het(tao_nen, dau, nguong, A, y, zc, phan, nhom, ra, het_gio=math.inf, seeds=chay.SEEDS, bien_dich=False, **kw):
    """-> True nếu xong hết. Việc nào có tệp kết quả rồi thì bỏ qua."""
    ra = Path(ra); ra.mkdir(exist_ok=True); yn = y.cpu().numpy()
    for ten, h, k, tt in danh_sach_viec(phan, nhom, seeds):
        if (ra / f"{ten}.npz").exists():
            continue
        if time.time() > het_gio or phai_nhuong():
            return False
        ch = CAU_HINH[tt["ch"]] if tt["ch"] is not None else chon(ra, tt["f"], phan, nhom, seeds, zc, nguong, yn)[0]
        m = RadLoRA(tao_nen(), dau, ch["hang"], tt["seed"]).to(A.device); hd = torch.from_numpy(h).to(A.device)
        t0 = time.time()
        if not hoc(m, A[hd], y[hd], ch["lr"], tt["seed"], ra / f"{ten}.dang-do", het_gio, bien_dich=bien_dich, **kw):
            print(ten, "tạm dừng", flush=True); return False
        try:
            diem = cham(m, A[torch.from_numpy(k).to(A.device)])
        except QuaNong:
            print(ten, "học xong, chưa chấm, tạm dừng", flush=True); return False
        np.savez(ra / f"{ten}.npz", diem=diem, **{"ch_" + q: v for q, v in ch.items()})
        (ra / f"{ten}.dang-do").unlink(missing_ok=True)
        print(time.strftime("%T"), ten, ch, f"{time.time() - t0:.0f} s, {nhiet():.0f} độ", flush=True)
    return True


def gop(ra, ma, phan, nhom, seeds, zc, nguong, y):
    D = np.full((len(seeds), len(y)), np.nan); nk = []
    for f in range(chay.SO_PHAN):
        tot, chi_tiet = chon(ra, f, phan, nhom, seeds, zc, nguong, y); nk.append({"phan": f, "cau_hinh": tot, "chi_tiet": chi_tiet})
        for i, s in enumerate(seeds):
            D[i, phan == f] = np.load(ra / f"cham-{f}-{s}.npz")["diem"]
    assert not np.isnan(D).any()
    np.savez_compressed(ra.with_suffix(".npz"), ma=ma, phan=phan, diem=D, chon=json.dumps(nk, ensure_ascii=False))


def main():
    global NHUONG_TU
    p = argparse.ArgumentParser()
    p.add_argument("--anh", required=True); p.add_argument("--dac-trung", nargs="+", required=True); p.add_argument("--csv", required=True)
    p.add_argument("--goc", required=True); p.add_argument("--ra", required=True); p.add_argument("--phut", type=float, default=30)
    a = p.parse_args(); het = time.time() + 60 * a.phut; may = "cuda"; NHUONG_TU = time.time() + 180
    from transformers import AutoModel
    lay, ma, _, nhom = chay.nap(a.dac_trung, a.csv); Xh, yh = lay["hcm"]
    if not Path(a.goc).exists():
        sys.exit("DỪNG: chưa có model gốc, chạy chay.py trước")
    dau, nguong = chay.lay_goc(*lay["nguon_train"], *lay["nguon_kt"], a.goc); zc = moe.diem(dau, Xh).numpy()
    phan = chay.chia(nhom, chay.SO_PHAN, chay.HAT); C = dac_trung.CANH

    def doc(m):
        return np.asarray(Image.fromarray(doc_anh(Path(a.anh) / f"{m}.png", True)).resize((C, C), Image.Resampling.BICUBIC))
    with ThreadPoolExecutor(8) as ex:
        A = torch.from_numpy(np.stack(list(ex.map(doc, ma)))).to(may)
    nen = lambda: AutoModel.from_pretrained(dac_trung.MODEL, revision=dac_trung.BAN).to(may)
    ra = Path(a.ra)
    if not (ra / "kiem-tra.txt").exists():  # LoRA chưa học phải cho đúng điểm model gốc
        ra.mkdir(exist_ok=True); k = np.arange(0, len(ma), 40)
        lech = np.abs(cham(RadLoRA(nen(), dau, 8, 1).to(may), A[torch.from_numpy(k).to(may)]) - zc[k]).max()
        if lech > .02:
            sys.exit(f"DỪNG: LoRA chưa học đã lệch model gốc {lech:.4f}")
        (ra / "kiem-tra.txt").write_text(f"LoRA chưa học, {len(k)} người: lệch lớn nhất so với điểm model gốc {lech:.6f}\n")
    if not chay_het(nen, dau, nguong, A, yh.to(may), zc, phan, nhom, ra, het, bien_dich=True):
        sys.exit(75)
    gop(ra, ma, phan, nhom, chay.SEEDS, zc, nguong, yh.numpy()); print("XONG LoRA")


if __name__ == "__main__":
    main()
