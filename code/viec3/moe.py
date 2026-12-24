"""Model expert trên đặc trưng RAD-DINO và các cách cập nhật (phụ lục, mục 3 và 5)."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LO, WD, PHAT_DEU, T_LWF, ALPHA, BETA = 256, 0.01, 0.01, 2.0, 1.0, 5.0


class MoE(nn.Module):
    def __init__(self, d, so_cg=6, an=32, tat=0.2):
        super().__init__()
        self.register_buffer("tb", torch.zeros(d)); self.register_buffer("lech", torch.ones(d))
        self.cong = nn.Linear(d, so_cg)
        self.cg = nn.ModuleList(nn.Sequential(nn.Linear(d, an), nn.GELU(), nn.Dropout(tat), nn.Linear(an, 1))
                                for _ in range(so_cg))

    def forward(self, x):
        x = (x - self.tb) / self.lech
        g = self.cong(x).softmax(1)
        return (g * torch.cat([c(x) for c in self.cg], 1)).sum(1), g


class ThemNhanh(nn.Module):
    """Mỗi nơi một nhánh: phần cũ đứng yên, thêm một nhánh cho nơi mới. Nhánh mới bắt đầu bằng 0.

    Mỗi người chỉ đi qua một nhánh, là nhánh của nơi có tâm đặc trưng gần họ nhất; gần nơi gốc nhất thì không cộng gì.
    """
    def __init__(self, truoc, X, an=32, tat=0.2):
        super().__init__()
        cu = truoc if isinstance(truoc, ThemNhanh) else None
        self.goc = copy.deepcopy(cu.goc if cu else truoc)
        moi = nn.Sequential(nn.Linear(X.shape[1], an), nn.GELU(), nn.Dropout(tat), nn.Linear(an, 1))
        nn.init.zeros_(moi[3].weight); nn.init.zeros_(moi[3].bias)
        self.nhanh = nn.ModuleList([*(copy.deepcopy(cu.nhanh) if cu else []), moi])
        tam = self.chuan(X).mean(0, keepdim=True)
        self.register_buffer("tam", torch.cat([cu.tam if cu else torch.zeros_like(tam), tam]))  # nơi gốc có tâm 0

    def chuan(self, x):
        return (x - self.goc.tb) / self.goc.lech

    def forward(self, x):
        z, g = self.goc(x)
        u = self.chuan(x)
        ai = torch.stack([((u - t) ** 2).sum(1) for t in self.tam], 1).argmin(1, keepdim=True)
        cong = torch.stack([torch.zeros_like(z)] + [n(u).squeeze(1) for n in self.nhanh], 1)
        return z + cong.gather(1, ai).squeeze(1), g


@torch.no_grad()
def diem(m, X):
    m.eval()
    return m(X)[0]


def hoc(m, X, y, lr, vong, seed, phan=None, mat_them=None, kiem=None, cho=5):
    """Train tại chỗ. phan: các khối được học (None = tất cả); khối còn lại đứng yên và tắt dropout.

    kiem = (X, y) thì dừng sớm và lấy lại vòng tốt nhất.
    """
    torch.manual_seed(seed)
    m.requires_grad_(False); m.eval()
    khoi = [m] if phan is None else list(phan)
    for k in khoi:
        k.requires_grad_(True); k.train()
    P = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(P, lr, weight_decay=WD)
    y = y.float(); pw = (y == 0).sum() / (y == 1).sum()
    tot, giu, xau = np.inf, None, 0
    for _ in range(vong):
        for i in torch.randperm(len(X)).split(LO):
            z, g = m(X[i])
            mat = F.binary_cross_entropy_with_logits(z, y[i], pos_weight=pw)
            if g.requires_grad:
                mat = mat + PHAT_DEU * (g.shape[1] * (g.mean(0) ** 2).sum() - 1)
            if mat_them is not None:
                mat = mat + mat_them(z, i)
            opt.zero_grad(); mat.backward(); opt.step()
        if kiem is not None:
            v = F.binary_cross_entropy_with_logits(diem(m, kiem[0]), kiem[1].float(), pos_weight=pw).item()
            for k in khoi:
                k.train()
            if v < tot:
                tot, giu, xau = v, copy.deepcopy(m.state_dict()), 0
            elif (xau := xau + 1) >= cho:
                break
    if giu is not None:
        m.load_state_dict(giu)
    return m.eval().requires_grad_(False)


def model_goc(X, y, seed, vong=50, lr=1e-3):
    """Model nơi cũ; 10% tập train tách ra để dừng sớm (cách tách không đổi theo seed)."""
    r = np.random.default_rng(20261222); kt = np.zeros(len(y), bool)
    for c in (0, 1):
        j = r.permutation(np.flatnonzero(y.numpy() == c)); kt[j[:max(1, len(j) // 10)]] = True
    kt = torch.from_numpy(kt)
    torch.manual_seed(seed); m = MoE(X.shape[1])
    m.tb.copy_(X[~kt].mean(0)); m.lech.copy_(X[~kt].std(0).clamp_min(1e-6))
    return hoc(m, X[~kt], y[~kt], lr, vong, seed, kiem=(X[kt], y[kt]))


# ---------- các cách cập nhật: (model gốc, X, y, cấu hình, seed) -> model mới ----------
def cn_toan_bo(goc, X, y, ch, seed, nguong=None):
    return hoc(copy.deepcopy(goc), X, y, ch["lr"], ch["vong"], seed)


def cn_lwf(goc, X, y, ch, seed, nguong=None):
    q = torch.sigmoid(diem(goc, X) / T_LWF)
    return hoc(copy.deepcopy(goc), X, y, ch["lr"], 20, seed, mat_them=lambda z, i:
               ch["lam"] * T_LWF ** 2 * F.binary_cross_entropy_with_logits(z / T_LWF, q[i]))


def cn_fd(goc, X, y, ch, seed, nguong):
    """Focal Distillation, bản khớp logit (Yan 2021, công thức 7 và 9)."""
    zc = diem(goc, X); w = ALPHA + BETA * ((zc >= nguong).long() == y).float()
    return hoc(copy.deepcopy(goc), X, y, ch["lr"], 20, seed, mat_them=lambda z, i:
               ch["lam"] * (w[i] * 0.5 * (z - zc[i]) ** 2).mean())


def cn_nhanh(goc, X, y, ch, seed, nguong=None):
    torch.manual_seed(seed); m = ThemNhanh(goc, X)
    return hoc(m, X, y, ch["lr"], ch["vong"], seed, phan=[m.nhanh[-1]])


def cn_expert(goc, X, y, lr, chon, seed):
    m = copy.deepcopy(goc)
    return hoc(m, X, y, lr, 20, seed, phan=[m.cg[k] for k in chon]) if len(chon) else m


LRS = (3e-4, 1e-3)
CAU_HINH = {"toan_bo": [dict(lr=l, vong=v) for l in LRS for v in (10, 20, 40)],
            "lwf": [dict(lr=l, lam=v) for l in LRS for v in (0.3, 1.0, 3.0)],
            "fd": [dict(lr=l, lam=v) for l in LRS for v in (0.3, 1.0, 3.0)],
            "nhanh": [dict(lr=l, vong=v) for l in LRS for v in (10, 20, 40)],
            "cua_ta": [dict(lr=l, m=v) for l in LRS for v in (1, 2, 3)]}
HAM = {"toan_bo": cn_toan_bo, "lwf": cn_lwf, "fd": cn_fd, "nhanh": cn_nhanh}
