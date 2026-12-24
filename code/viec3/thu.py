"""Phép thử cho Việc 3-4, chỉ dùng dữ liệu giả (trừ nhóm raddino <thư mục> lấy vài ảnh NLM công khai).

python thu.py anh | nhiet | moe | chay | p | tham_do | lan_luot | ro_ri | lora | raddino     (mỗi nhóm chạy độc lập, có thể chạy song song)
"""
import csv, io, json, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))


def gia_lap(n, moi, seed, ngau_nhien=False):
    """Nơi cũ: bệnh lộ ra ở nhóm số 0-3. Nơi mới: lộ ở 0-1 và 4-6, còn 2-3 thành dấu hiệu gây nhiễu (sẹo cũ)."""
    import torch
    r = np.random.default_rng(seed); X = r.normal(size=(n, 24)).astype(np.float32)
    y = (r.random(n) < (.12 if moi else .3)).astype(int); s = 1.1 * y[:, None]
    if moi:
        X[:, 0:2] += s; X[:, 4:7] += s; X[:, 2:4] += 1.0 * (r.random((n, 1)) < .35); X[:, 8:] += .4
    else:
        X[:, 0:4] += s
    if ngau_nhien:
        y = r.permutation(y)
    return torch.from_numpy(X), torch.from_numpy(y)


def thu_anh():
    from PIL import Image
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    import anh, dac_trung, tai_dryad
    r = np.random.default_rng(0)
    # ảnh cao hơn rộng, nền tối, một đốm sáng lệch góc trên trái
    a = r.normal(300, 5, (900, 700)).round(); a[200:300, 150:250] += 2000
    c = anh.chuan_hoa(a); assert c.shape == (512, 512) and c.dtype == np.uint8 and c.min() == 0 and c.max() == 255
    # ảnh TP.HCM đã chuẩn hoá lúc chuyển từ DICOM: đường trích đặc trưng và đường LoRA phải đọc ra đúng ảnh đó, không chuẩn hoá lần nữa
    v = r.normal(1500, 100, (900, 700)); v[:60] = 4000; v[840:] = 0  # chỗ sáng nhất và tối nhất nằm ngoài phần cắt giữa
    with tempfile.TemporaryDirectory() as t:
        c1 = anh.chuan_hoa(v); Image.fromarray(c1).save(Path(t) / "x.png")
        assert (anh.doc_anh(Path(t) / "x.png", True) == c1).all()
        assert (anh.doc_anh(Path(t) / "x.png", False) != c1).any(), "ca thử không đủ nhạy để thấy lỗi chuẩn hoá hai lần"
        x = dac_trung.thanh_tensor(anh.doc_anh(Path(t) / "x.png", True)); lo = np.asarray(Image.fromarray(c1).resize((518, 518), Image.Resampling.BICUBIC))
        assert np.abs(x[0].numpy() - (lo / 255 - dac_trung.TB) / dac_trung.LECH).max() < 1e-5
        Image.fromarray(np.zeros((512, 600), np.uint8)).save(Path(t) / "sai.png")
        try:
            anh.doc_anh(Path(t) / "sai.png", True); raise AssertionError("phải báo lỗi khi ảnh chưa qua xử lý")
        except ValueError:
            pass
    yy, xx = np.argwhere(c > 200).mean(0); s = 512 / 700
    assert abs(xx - 200 * s) < 3 and abs(yy - (250 * s - (900 * s - 512) / 2)) < 3, (xx, yy)
    # âm bản phải ra đúng ảnh dương; đổi thang đo không làm đổi ảnh
    assert np.abs(anh.chuan_hoa(4095 - a, am_ban=True).astype(int) - c).max() <= 1
    assert np.abs(anh.chuan_hoa(a * 7 + 11).astype(int) - c).max() <= 1
    v = r.integers(0, 256, (512, 512)).astype(np.uint8); v[:20] = 0; v[-20:] = 255
    assert np.abs(anh.chuan_hoa(v).astype(int) - v).max() <= 2  # cỡ 512 thì gần như giữ nguyên

    def dicom(m, pi, them=()):
        meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian; meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.MediaStorageSOPClassUID = pydicom.uid.DigitalXRayImageStorageForPresentation
        d = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128); m = m.clip(0, 4095).astype(np.uint16)
        d.Rows, d.Columns = m.shape; d.BitsAllocated, d.BitsStored, d.HighBit = 16, 12, 11; d.PixelRepresentation = 0
        d.SamplesPerPixel = 1; d.PhotometricInterpretation = pi; d.PixelData = m.tobytes(); d.PatientName = "X"
        for k, v in them:
            setattr(d, k, v)
        b = io.BytesIO(); d.save_as(b, enforce_file_format=True); return b.getvalue()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        with zipfile.ZipFile(t / "g.zip", "w") as z:
            z.writestr("goi/1003034.dcm", dicom(a, "MONOCHROME2")); z.writestr("goi/2732725.dcm", dicom(4095 - a, "MONOCHROME1"))
        k = tai_dryad.xu_ly_goi(t / "g.zip", t, {"1003034", "2732725"})
        p1, p2 = (np.asarray(Image.open(t / f"{p}.png")).astype(int) for p in ("1003034", "2732725"))
        assert len(k) == 2 and np.array_equal(p1, p2) and np.array_equal(p1, c)
        assert not any("X" in str(v) and "PatientName" in str(q) for d in k for q, v in d.items())
        # ô VOI LUT Function để trống phải ra đúng như ghi LINEAR (gặp ở dữ liệu thật)
        cs = [("WindowCenter", 1000), ("WindowWidth", 1800)]
        x1, x2 = (anh.chuan_hoa(anh.doc_dicom(dicom(a, "MONOCHROME2", cs + [("VOILUTFunction", v)]))[0]) for v in ("", "LINEAR")); assert np.array_equal(x1, x2)
        with zipfile.ZipFile(t / "la.zip", "w") as z:
            z.writestr("9.dcm", dicom(a, "MONOCHROME2"))
        try:
            tai_dryad.xu_ly_goi(t / "la.zip", t, {"1003034"}); raise AssertionError("phải dừng khi không khớp mã người")
        except SystemExit:
            pass
        # TBX11K giả: lao hoạt động = 1; lao cũ, khoẻ, bệnh khác = 0
        (t / "lists").mkdir(); (t / "annotations/json").mkdir(parents=True)
        ds = ["health/h1.png", "sick/s1.png", "tb/t1.png", "tb/t2.png", "tb/t3.png"]
        (t / "lists/TBX11K_val.txt").write_text("\n".join(ds))
        (t / "annotations/json/TBX11K_val.json").write_text(json.dumps({
            "categories": [{"id": 1, "name": "ActiveTuberculosis"}, {"id": 2, "name": "ObsoletePulmonaryTuberculosis"}],
            "images": [{"id": i, "file_name": d} for i, d in enumerate(ds)],
            "annotations": [{"image_id": 2, "category_id": 1}, {"image_id": 3, "category_id": 2},
                            {"image_id": 4, "category_id": 1}, {"image_id": 4, "category_id": 2}]}))
        assert [x[1] for x in dac_trung.tbx(t, "val", (1, 1, 2, 1))] == [0, 0, 1, 0, 1]
        (t / "lists/TBX11K_val.txt").write_text("\n".join(ds + ["tb/tb1199.png"]))  # ảnh thiếu khung đã biết: tính là lao cũ
        assert [x[1] for x in dac_trung.tbx(t, "val", (1, 1, 2, 2))][-1] == 0
        (t / "lists/TBX11K_val.txt").write_text("\n".join(ds + ["tb/la.png"]))
        try:
            list(dac_trung.tbx(t, "val", (1, 1, 2, 2))); raise AssertionError("phải dừng khi ảnh lao khác thiếu khung")
        except SystemExit:
            pass
        (t / "lists/TBX11K_val.txt").write_text("\n".join(ds))
        try:
            list(dac_trung.tbx(t, "val")); raise AssertionError("phải dừng khi đếm lệch bảng chính thức")
        except SystemExit:
            pass


def thu_moe():
    import torch, copy
    import moe, chay
    torch.set_num_threads(2)
    Xs, ys = gia_lap(1500, False, 1); Xh, yh = gia_lap(900, True, 2)
    g = moe.model_goc(Xs, ys, 0); g2 = moe.model_goc(Xs, ys, 0); g3 = moe.model_goc(Xs, ys, 1)
    assert torch.equal(moe.diem(g, Xh), moe.diem(g2, Xh)) and not torch.equal(moe.diem(g, Xh), moe.diem(g3, Xh))
    truoc = copy.deepcopy(g.state_dict()); ng = chay.nguong_do_nhay(moe.diem(g, Xs).numpy(), ys.numpy())
    assert (moe.diem(g, Xs).numpy()[ys.numpy() == 1] >= ng).mean() >= .9
    # cập nhật expert 1 và 4: chỉ hai khối đó đổi
    m = moe.cn_expert(g, Xh, yh, 1e-3, [1, 4], 1)
    doi = {k.split(".")[1] if k.startswith("cg") else k for k, v in m.state_dict().items() if not torch.equal(v, truoc[k])}
    assert doi == {"1", "4"}, doi
    assert all(torch.equal(v, truoc[k]) for k, v in moe.cn_expert(g, Xh, yh, 1e-3, [], 1).state_dict().items())
    # nhánh mới lúc chưa học thì y hệt model gốc; học xong nhánh cũ không đổi
    torch.manual_seed(0); assert torch.allclose(moe.diem(moe.ThemNhanh(g, Xh), Xh), moe.diem(g, Xh))
    b = moe.cn_nhanh(g, Xh, yh, dict(lr=1e-3, vong=10), 1)
    assert all(torch.equal(v, truoc[k]) for k, v in b.goc.state_dict().items()) and not torch.allclose(moe.diem(b, Xh), moe.diem(g, Xh))
    # thêm nhánh cho nơi thứ ba: nhánh thứ hai không đổi, ai gần nơi gốc nhất thì vẫn đúng điểm gốc, mỗi người chỉ một nhánh
    X3, y3 = gia_lap(600, True, 5); X3 = X3 - 1.5; b2 = moe.cn_nhanh(b, X3, y3, dict(lr=1e-3, vong=10), 1); T = torch.cat([Xs, Xh, X3])
    assert len(b2.nhanh) == 2 and b2.tam.shape[0] == 3 and all(torch.equal(v, b.nhanh.state_dict()[k]) for k, v in b2.nhanh.state_dict().items() if k[0] == "0")
    kc = torch.stack([((b2.chuan(T) - t) ** 2).sum(1) for t in b2.tam], 1).argmin(1); assert len(kc.unique()) == 3
    with torch.no_grad():
        tay = torch.stack([moe.diem(g, T)] + [moe.diem(g, T) + n(b2.chuan(T)).squeeze(1) for n in b2.nhanh], 1)[torch.arange(len(T)), kc]
    assert torch.allclose(moe.diem(b2, T), tay, atol=1e-5)
    # chưng cất rất mạnh thì gần model gốc hơn hẳn train lại thường; công thức FD tính tay
    xa = lambda a: (moe.diem(a, Xh) - moe.diem(g, Xh)).abs().mean().item()
    tb = xa(moe.cn_toan_bo(g, Xh, yh, dict(lr=1e-3, vong=20), 1))
    assert xa(moe.cn_fd(g, Xh, yh, dict(lr=1e-3, lam=100.), 1, ng)) < .4 * tb and xa(moe.cn_lwf(g, Xh, yh, dict(lr=1e-3, lam=100.), 1)) < .6 * tb
    assert all(torch.equal(v, truoc[k]) for k, v in g.state_dict().items()), "model gốc bị sửa"
    # các hàm chấm
    z = np.array([.1, .9, .9, .5]); assert chay.bao_top(z, 1).tolist() == [False, True, False, False] and chay.bao_top(z, 0).sum() == 0
    p = chay.chia(np.array(["a"] * 50 + ["b"] * 7), 5, 0); assert max(np.bincount(p)) - min(np.bincount(p)) <= 1
    assert abs(chay.auc(np.array([1, 2, 2, 3.]), np.array([0, 0, 1, 1])) - .875) < 1e-12


def _nho():
    """Thu nhỏ thí nghiệm cho phép thử, không đụng tới thiết lập thật."""
    import torch, moe, chay
    torch.set_num_threads(3); chay.SO_PHAN, chay.SO_TRONG = 3, 2; moe.LRS = (1e-3,)
    moe.CAU_HINH = {k: [c for c in v if c["lr"] == 1e-3][:2] for k, v in moe.CAU_HINH.items()}
    return chay


def thu_chay():
    chay = _nho(); import torch
    A = (*gia_lap(1200, False, 1), *gia_lap(500, False, 3)); Xh, yh = gia_lap(1500, True, 2)
    nhom = np.array([f"{i % 3}_{v}" for i, v in enumerate(yh.tolist())])
    g = chay.lay_goc(*A); kq = chay.chay(*g, *A[:2], Xh, yh, nhom, seeds=(1, 2))
    for muc in ("chinh", "phu"):
        k = kq["cu"][muc].sum()
        assert all((b.sum(1) == k).all() for b in kq["moi"][muc].values()), "không cùng số xét nghiệm"
    t = chay.tong_ket(kq, boot=2000); o = t["chinh"]; y = kq["y"] == 1; cu = kq["cu"]["chinh"]
    for c, v in o["cach"].items():  # tính lại bằng vòng lặp
        l = np.mean([sum(1 for i in np.flatnonzero(y) if cu[i] and not b[i]) for b in kq["moi"]["chinh"][c]])
        assert abs(l - v["mat"]) < 1e-9 and v["mat_ktc"][0] <= v["mat_tren_100"] <= v["mat_ktc"][1]
        assert abs((o["model_goc"]["bat"] - v["mat"] + v["them"]) / y.sum() * 100 - v["do_nhay"]) < 1e-9
    assert o["cach"]["toan_bo"]["do_nhay"] > o["model_goc"]["do_nhay"], "nơi mới khác hẳn mà cập nhật không giúp gì"
    kq2 = chay.chay(*g, *A[:2], Xh, yh, nhom, seeds=(1, 2), cach=("fd", "cua_ta"))
    assert np.array_equal(kq["diem"]["cua_ta"], kq2["diem"]["cua_ta"]), "chạy lại không ra y hệt"
    # so hai cách y hệt nhau thì chênh lệch phải bằng 0 và p = 1
    kq["moi"]["chinh"]["fd"] = kq["moi"]["chinh"]["cua_ta"]; s = chay.tong_ket(kq, boot=500)["chinh"]["so_sanh"]["cua_ta - fd"]
    assert s["chenh_mat"] == 0 and s["p"] == 1
    print({c: (round(v["mat"], 1), round(v["them"], 1), round(v["auc"], 2)) for c, v in o["cach"].items()}, "gốc", o["model_goc"]["bat"], round(t["auc_model_goc"], 2))


def thu_p():
    """p phải đúng như tính bằng số nguyên, kể cả khi hai cách mất đúng bằng nhau trong một lần bootstrap."""
    import chay
    r = np.random.default_rng(5); n, b = 600, 120; y = (np.arange(n) < b).astype(int); cu = r.random(n) < .7
    ti = {"cua_ta": .93, "fd": .93, "lwf": .95, "toan_bo": .92, "nhanh": .94, "ngau_nhien": .93, "chi_doi_seed": .95, "lora": .93}
    M = {c: r.random((5, n)) < np.where(cu, p, .4) for c, p in ti.items()}
    s = chay.tong_ket({"y": y, "cu": {"chinh": cu}, "moi": {"chinh": M}, "diem": {c: r.random((5, n)) for c in M}, "diem_cu": r.random(n)}, boot=4000)["chinh"]["so_sanh"]
    W = np.random.default_rng(chay.HAT).multinomial(b, np.full(b, 1 / b), 4000); mat = {c: (cu[:b] & ~m[:, :b]).sum(0) for c, m in M.items()}; hoa = 0
    for ten, v in s.items():
        a, c = ten.split(" (")[0].split(" - "); e = W @ (mat[a] - mat[c]); hoa += int((e == 0).sum())
        assert abs(v["p"] - min(1, 2 * min((e <= 0).mean(), (e >= 0).mean()))) < 1e-12, ten
    assert len(s) == 7 and hoa > 100; p = sorted(s[f"cua_ta - {c}"]["p"] for c in ("lwf", "toan_bo", "nhanh", "lora")); dung, m = [], 0
    for i, q in enumerate(p):
        m = max(m, min(1, q * (4 - i))); dung.append(m)
    assert np.allclose(sorted(s[f"cua_ta - {c}"]["p_holm"] for c in ("lwf", "toan_bo", "nhanh", "lora")), dung)
    print(f"{len(s)} phép so, {hoa} lần hoà đúng bằng 0, p và Holm đều khớp")


def thu_tham_do():
    """Tương quan hạng và AUC trong từng phần không đổi khi mỗi phần có thang điểm riêng; AUC gộp thì đổi. So với cách tính viết riêng."""
    import chay, tham_do
    r = np.random.default_rng(3); n = 1000; phan = np.arange(n) % 5; y = (r.random(n) < .2).astype(int); zc = r.normal(size=n) + y
    lam_tron = np.round(zc + r.normal(size=n), 1)  # có nhiều điểm bằng nhau
    Z = {"y_het": np.stack([zc, zc]), "doi_thang": np.stack([zc * (1 + phan) - 9 * phan] * 2), "nguoc": -zc[None], "tron": lam_tron[None], "la": r.normal(size=(2, n))}
    g = tham_do.giong_diem_cu({"y": y, "phan": phan, "diem_cu": zc, "diem": Z}); q = lambda c: (g[c]["tuong_quan_hang"], g[c]["auc_trong_phan"])
    assert g["model_goc"] == g["y_het"] and np.allclose(q("doi_thang"), q("y_het"), atol=1e-12) and abs(q("y_het")[0] - 1) < 1e-12
    assert chay.auc(Z["doi_thang"][0], y) < q("doi_thang")[1] - .05, "ví dụ phải cho thấy AUC gộp thấp hơn"
    assert abs(q("nguoc")[0] + 1) < 1e-12 and abs(q("nguoc")[1] + q("y_het")[1] - 1) < 1e-12 and abs(q("la")[0]) < .1
    a, h = [], lambda x: np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])
    for f in range(5):
        z, w, b = lam_tron[phan == f], zc[phan == f], y[phan == f] == 1; d = z[b][:, None] - z[~b]
        a.append((np.corrcoef(h(z), h(w))[0, 1], ((d > 0) + (d == 0) / 2).mean()))
    assert np.allclose(q("tron"), np.mean(a, 0), atol=1e-12); print({c: np.round(q(c), 3).tolist() for c in g})


def thu_ro_ri():
    """Nhãn nơi mới xáo ngẫu nhiên: AUC phải quanh 0,5. Cao hơn hẳn nghĩa là đã nhìn trộm phần kiểm tra."""
    chay = _nho(); ra = []
    for s in range(3):
        Xh, yh = gia_lap(1200, True, 10 + s, ngau_nhien=True)
        nhom = np.array([f"{i % 3}_{v}" for i, v in enumerate(yh.tolist())])
        N = gia_lap(900, False, 1); kq = chay.chay(*chay.lay_goc(*N, *gia_lap(400, False, 3)), *N, Xh, yh, nhom, seeds=(1,))
        ra.append([chay.auc(z[0], kq["y"]) for c, z in sorted(kq["diem"].items())])
    tb = np.mean(ra, 0); print("AUC khi nhãn ngẫu nhiên:", np.round(tb, 3)); assert np.abs(tb - .5).max() < .06


def thu_lan_luot():
    """Cập nhật nối tiếp theo hệ máy; đọc lại model gốc; nhiều tiến trình; gộp LoRA."""
    import torch, moe, chay
    A = (*gia_lap(900, False, 1), *gia_lap(400, False, 3)); Xh, yh = gia_lap(1000, True, 2)
    may = np.array(["1", "2", "3"])[np.random.default_rng(0).integers(0, 3, 1000)]; nhom = np.array([f"{a}_{b}" for a, b in zip(may, yh.tolist())])
    with tempfile.TemporaryDirectory() as t:
        g = chay.lay_goc(*A, Path(t) / "g.pt"); g2 = chay.lay_goc(*A, Path(t) / "g.pt")
        assert g[1] == g2[1] and torch.equal(moe.diem(g[0], Xh), moe.diem(g2[0], Xh)), "đọc lại model gốc phải y hệt"
    # thiết lập thật (tiến trình con không thấy bản thu nhỏ): 1 và 2 tiến trình phải ra y hệt
    a = dict(seeds=(1,), cach=("toan_bo",), luong=1); torch.set_num_threads(1)
    k1 = chay.chay(*g, *A[:2], Xh, yh, nhom, **a); k2 = chay.chay(*g, *A[:2], Xh, yh, nhom, tien_trinh=3, **a)
    assert np.array_equal(k1["diem"]["toan_bo"], k2["diem"]["toan_bo"]), "số tiến trình làm đổi kết quả"
    _nho(); torch.set_num_threads(3)
    kq = chay.chay(*g, *A[:2], Xh, yh, nhom, seeds=(1, 2), cach=("toan_bo", "nhanh", "cua_ta"), buoc=may); nk = kq["nhat_ky"]["chon"]
    assert all([(x["phan"], x["buoc"]) for x in nk[c]] == [(f, b) for f in range(3) for b in "123"] for c in nk)
    f = 1; h = kq["phan"] != f; m = g[0]  # làm lại bằng tay chuỗi của phần 1, seed 2
    for b in "123":
        j = torch.from_numpy(h & (may == b)); ch = next(x["cau_hinh"] for x in nk["toan_bo"] if (x["phan"], x["buoc"]) == (f, b))
        m = moe.cn_toan_bo(m, Xh[j], yh[j], ch, 2)
    assert np.array_equal(moe.diem(m, Xh[torch.from_numpy(~h)]).numpy(), kq["diem"]["toan_bo"][1, ~h]), "chuỗi cập nhật sai"
    t = chay.tong_ket(kq, boot=300); print({c: (round(v["mat"], 1), round(v["them"], 1)) for c, v in t["chinh"]["cach"].items()})
    # gộp: thêm một cách từ điểm đã lưu không làm đổi các cách cũ
    q = chay.danh_dau({k: v for k, v in kq.items() if k not in ("cu", "moi")} | {"diem": kq["diem"] | {"lora": kq["diem"]["toan_bo"]}})
    assert np.array_equal(q["moi"]["chinh"]["cua_ta"], kq["moi"]["chinh"]["cua_ta"]) and np.array_equal(q["moi"]["phu"]["lora"], kq["moi"]["phu"]["toan_bo"])


def thu_lora():
    """LoRA trên một DINOv2 tí hon khởi tạo ngẫu nhiên, ảnh giả 28x28."""
    import copy, itertools, os, time, torch, anh, lora, moe, chay
    anh.nhiet = lambda: 0.  # không để máy thử đang nóng hay mát làm đổi phép thử
    from transformers import Dinov2Config, Dinov2Model
    torch.set_num_threads(3); r = np.random.default_rng(0)
    torch.manual_seed(0); N = Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)).eval()
    nen = lambda: copy.deepcopy(N)

    def bo(n, sang):  # nơi cũ: người bệnh có đốm sáng; nơi mới: người bệnh có đốm tối, nên model gốc đoán sai
        y = (r.random(n) < .3).astype(int); A = r.integers(60, 120, (n, 28, 28)); A[y == 1, 9:18, 9:18] += sang
        return torch.from_numpy(A.astype(np.uint8)), torch.from_numpy(y)

    @torch.no_grad()
    def dt(A):
        h = N(((A.float() / 255 - lora.dac_trung.TB) / lora.dac_trung.LECH)[:, None].expand(-1, 3, -1, -1)).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
    As, ys = bo(800, 60); A, y = bo(300, -40); X = dt(A); dau, ng = chay.lay_goc(dt(As), ys, dt(As), ys); zc = moe.diem(dau, X).numpy()
    m = lora.RadLoRA(nen(), dau, 4, 1); assert np.abs(lora.cham(m, A) - zc).max() < 1e-4, "LoRA chưa học phải y hệt model gốc"
    truoc = {k: v.clone() for k, v in m.state_dict().items()}; kw = dict(lr=3e-3, seed=1, lo=16, vong=12)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); assert lora.hoc(m, A, y, tam=t / "a", **kw)
        doi = {k.split(".")[-1] for k, v in m.state_dict().items() if not torch.equal(v, truoc[k])}; assert doi == {"A", "B"}, doi
        z1 = lora.cham(m, A); a0, a1 = chay.auc(zc, y.numpy()), chay.auc(z1, y.numpy()); assert a1 > a0 + .1, (a0, a1)
        m2 = lora.RadLoRA(nen(), dau, 4, 1); lan = 0  # học ngắt quãng phải ra y hệt học một mạch
        while not lora.hoc(m2, A, y, tam=t / "b", het_gio=time.time() + .15, **kw):
            m2 = lora.RadLoRA(nen(), dau, 4, 1); lan += 1
        assert lan >= 2 and np.array_equal(lora.cham(m2, A), z1), lan
        # có người xếp hàng chờ GPU thì lưu và nhả ngay; hết người chờ thì học tiếp, vẫn ra y hệt
        hang = t / "hang.cho"; hang.write_text("x"); os.environ["NHUONG_GPU"] = str(hang); m3 = lora.RadLoRA(nen(), dau, 4, 1)
        lora.NHUONG_TU = time.time() + .1; assert not lora.hoc(m3, A, y, tam=t / "c", **kw) and (t / "c").exists(); hang.write_text("")
        m3 = lora.RadLoRA(nen(), dau, 4, 1); assert lora.hoc(m3, A, y, tam=t / "c", **kw) and np.array_equal(lora.cham(m3, A), z1)
        # máy nóng mãi không nguội, đúng lúc đang tính dở nửa bước 4: bỏ nửa bước, lưu 3 bước; mát lại thì ra y hệt
        dem = itertools.count(); lora.CHO_LAU = 0; anh.nhiet = lambda: 99. if next(dem) >= 7 else 0.; m4 = lora.RadLoRA(nen(), dau, 4, 1)
        assert not lora.hoc(m4, A, y, tam=t / "d", **kw) and torch.load(t / "d", weights_only=True)["buoc"] == 3
        anh.nhiet = lambda: 0.; m4 = lora.RadLoRA(nen(), dau, 4, 1); assert lora.hoc(m4, A, y, tam=t / "d", **kw) and np.array_equal(lora.cham(m4, A), z1)
        # cả quy trình thu nhỏ: đủ việc, không ai được chấm bởi model đã học từ họ
        chay.SO_PHAN = 3; lora.CAU_HINH = lora.CAU_HINH[:2]; yn = y.numpy(); nhom = yn.astype(str); phan = chay.chia(nhom, 3, chay.HAT)
        viec = list(lora.danh_sach_viec(phan, nhom, (1, 2))); assert len(viec) == 3 * (2 + 2)
        for ten, h, k, tt in viec:
            assert not set(h) & set(k) and not (phan[h] == tt["f"]).any() and (ten[:4] == "chon") == (phan[k] != tt["f"]).all()
        a = (nen, dau, ng, A, y, zc, phan, nhom, t / "ra"); goi = 0
        while not lora.chay_het(*a, het_gio=time.time() + 1.5, seeds=(1, 2), lo=16, vong=4):
            goi += 1
        lora.gop(t / "ra", np.arange(300).astype(str), phan, nhom, (1, 2), zc, ng, yn); d = np.load(t / "ra.npz")
        assert d["diem"].shape == (2, 300) and len(json.loads(str(d["chon"]))) == 3 and not list((t / "ra").glob("*.dang-do"))
        # cả quy trình trong phòng nóng: thỉnh thoảng máy nóng liền một lúc, có lúc đúng khi học xong mà chưa chấm. Kết quả phải y hệt
        con = 0; rn = np.random.default_rng(3); nong = cham_do = 0

        def gia():
            nonlocal con
            con = con - 1 if con else 6 * (rn.random() < .02); return 99. if con else 0.
        anh.nhiet = gia; b = (*a[:-1], t / "ra2")
        while not lora.chay_het(*b, seeds=(1, 2), lo=16, vong=4):
            nong += 1; dd = list((t / "ra2").glob("*.dang-do")); assert len(dd) <= 1
            if dd:
                n_hoc = {ten: len(h) for ten, h, _, _ in viec}[dd[0].stem]; cham_do += torch.load(dd[0], weights_only=True)["buoc"] == 4 * (n_hoc // 16)
        lora.gop(t / "ra2", np.arange(300).astype(str), phan, nhom, (1, 2), zc, ng, yn); d2 = np.load(t / "ra2.npz")
        assert np.array_equal(d["diem"], d2["diem"]) and str(d["chon"]) == str(d2["chon"]) and nong >= 5 and cham_do >= 1, (nong, cham_do)
        print(f"AUC gốc {a0:.2f} -> LoRA {a1:.2f}; học ngắt {lan} lần vẫn y hệt; cả quy trình gọi {goi + 1} lần; phòng nóng ngắt {nong} lần ({cham_do} lần lúc chờ chấm) vẫn y hệt")


def thu_nhiet():
    """Tự hãm khi máy nóng: nghỉ và chạy lại đúng mức, đổi mức lúc đang chạy, bỏ cuộc khi máy không nguội."""
    import os, subprocess, time, anh
    nghi = []; time.sleep = nghi.append

    def thu(*do, thoi=None):  # máy giả: mỗi lần hỏi trả một số; hỏi thừa hay thiếu đều là sai
        it = iter(do); anh.nhiet = lambda: next(it); nghi.clear(); r = anh.cho_nguoi(thoi); assert not list(it), do
        return r, len(nghi)
    os.environ.pop("MUC_NHIET", None); os.environ.pop("NHUONG_KHI", None); anh._CHO["luc"] = 0
    assert anh.muc_nhiet() == (68, 64) and thu(67.9) == (True, 0) and thu(68, 67, 65, 64, 63.9) == (True, 3)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); m = t / "muc"; os.environ["MUC_NHIET"] = str(m); assert anh.muc_nhiet() == (68, 64)
        m.write_text("66 62\n"); assert thu(66, 62, 61.9) == (True, 1)
        m.write_text("70 66"); assert thu(69.9) == (True, 0) and thu(70, 66, 65) == (True, 1)
        for sai in ("", "abc", "62 66", "90 80", "75.1 60", "30 20", "66 62 58", "nan nan", "66"):
            m.write_text(sai); assert anh.muc_nhiet() == (68, 64), sai
        m.unlink(); c = t / "x.cho"; c.write_text("có người"); os.environ["NHUONG_KHI"] = str(t / "*.cho"); anh._CHO["luc"] = 0
        assert thu(66, 62, 61.9) == (True, 1); c.write_text(""); anh._CHO["luc"] = 0; assert thu(67.9) == (True, 0)
        lan = iter((False, False, True)); assert thu(80, 79, 79, 79, thoi=lambda: next(lan)) == (False, 2)
        # bộ điều khiển: máy chưa mát thì đợi ngoài hàng; mát mới gọi; 75 thì gọi lại; 0 thì XONG
        b = t / "bin"; b.mkdir()
        for ten, ma in (("cat", f'read -r x < {t}/do; sed -i 1d {t}/do; echo "$x"'), ("sleep", ":"), ("py", f'echo x >> {t}/goi; [ $(wc -l < {t}/goi) -ge 2 ] && exit 0; exit 75')):
            (b / ten).write_text(f"#!/bin/bash\n{ma}\n"); (b / ten).chmod(0o755)

        def chay(do, muc):
            (t / "do").write_text("".join(f"{x}\n" for x in do)); (t / "goi").unlink(missing_ok=True); m.write_text(muc)
            r = subprocess.run(["bash", str(Path(__file__).with_name("chay_lora.sh")), str(t)], capture_output=True, text=True, timeout=30,
                               env={"PATH": f"{b}:/usr/bin:/bin", "PY": str(b / "py"), "MUC_NHIET": str(m)})
            assert r.returncode == 0 and not r.stderr and not (t / "do").read_text(), r
            return [("đợi thêm" in d, "vào hàng" in d, "XONG" in d) for d in r.stdout.splitlines()]
        doi, vao, xong = (True, False, False), (False, True, False), (False, False, True); R = [63000] * 12
        assert chay([64000] * 12 + [70000] + [63000] * 11 + R, "") == [doi, vao, vao, xong]  # một lần vọt lên 70 không làm trễ
        assert chay([65000] * 12 + R, "70 66") == [vao, vao, xong] and chay([63000] * 12 + [61000] * 24, "66 62") == [doi, vao, vao, xong]


def thu_raddino():
    import torch, dac_trung, anh
    from PIL import Image
    from transformers import AutoImageProcessor
    torch.set_num_threads(4)
    muc = dac_trung.nlm("montgomery", sys.argv[2], 2) + dac_trung.nlm("shenzhen", sys.argv[2], 1)
    assert [m[1] for m in muc] == [0, 0, 0]
    raw = [m[2] for m in muc]
    F = dac_trung.trich(muc, "cpu", lo=1, luong=1); assert F.shape == (3, 1536) and np.isfinite(F).all()
    # tiền xử lý tự viết phải khớp bộ xử lý chính thức của RAD-DINO
    a = anh.chuan_hoa(anh.doc_png(raw[0])); p = AutoImageProcessor.from_pretrained(dac_trung.MODEL, revision=dac_trung.BAN)
    q = p(images=Image.fromarray(a).convert("RGB"), return_tensors="pt")["pixel_values"][0]
    d = (q - dac_trung.thanh_tensor(a)).abs(); print("lệch so với bộ xử lý chính thức: lớn nhất", round(d.max().item(), 4), "trung bình", round(d.mean().item(), 5))
    assert q.shape == (3, 518, 518) and d.mean() < .02
    cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)); print("giống nhau giữa ảnh:", round(cos(F[0], F[1]), 3), round(cos(F[0], F[2]), 3))
    Image.fromarray(np.hstack([anh.chuan_hoa(anh.doc_png(b)) for b in raw])).save(Path(sys.argv[2]) / "xem-thu.png")


if __name__ == "__main__":
    globals()["thu_" + sys.argv[1]](); print("ĐẠT:", sys.argv[1])
