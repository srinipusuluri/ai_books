"""Deep Learning Simplified: every experiment whose numbers appear in the book. Saves figures + results_dl.json."""
import json, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
OUT = "/private/tmp/claude-501/s/437119253141/scratchpad/build_dl/"
ML = json.load(open("/private/tmp/claude-501/s/437119253141/scratchpad/build/results.json"))
NAVY, ORANGE, BLUE, GREEN, PURPLE, RED, GREY, TEAL = "#0B1F3A", "#F59E0B", "#0EA5E9", "#059669", "#7C3AED", "#DC2626", "#64748B", "#14B8A6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": NAVY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "figure.dpi": 200})
R = {}
torch.set_num_threads(1)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)

# ============ house data: identical generator + split to the ML Simplified book ============
rng = np.random.default_rng(42); N = 800
sqft = rng.uniform(600, 4000, N); bed = np.clip(np.round(sqft / 900 + rng.normal(0, .7, N)), 1, 6)
bath = np.clip(np.round(bed * .6 + rng.normal(0, .5, N)), 1, 5); age = rng.uniform(0, 60, N); dist = rng.uniform(1, 30, N)
school = np.clip(rng.normal(6, 2, N), 1, 10); j1, j2, j3 = rng.normal(size=(3, N))
price = (30 + 0.085 * sqft * (0.55 + 0.08 * school) * (1.3 - 0.022 * dist) + 16 * bath + 45 * (school > 7.5) - 0.7 * age - 40 * (age > 40)
         + 70 * np.exp(-dist / 4) + rng.normal(0, 18, N))
price = np.clip(price, 60, None)
X = np.c_[sqft, bed, bath, age, dist, school, j1, j2, j3]; y = price
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=0)
sc = StandardScaler().fit(Xtr); ym, ys = ytr.mean(), ytr.std()
Xtr_t = torch.tensor(sc.transform(Xtr), dtype=torch.float32); Xte_t = torch.tensor(sc.transform(Xte), dtype=torch.float32)
ytr_t = torch.tensor((ytr - ym) / ys, dtype=torch.float32)[:, None]; yte_np = yte
rmse_k = lambda pred_std, true: float(np.sqrt(np.mean((pred_std * ys + ym - true) ** 2)))
R["ml_linear_rmse"] = ML["algos"]["Linear regression"]["te_rmse"]; R["ml_gb_rmse"] = ML["algos"]["Gradient boosting"]["te_rmse"]
R["ml_rf_rmse"] = ML["algos"]["Random forest"]["te_rmse"]; R["baseline_rmse"] = ML["baseline_rmse"]


def mlp(widths, act=nn.ReLU, drop=0., bn=False):
    L = []
    for a, b in zip(widths[:-2], widths[1:-1]):
        L.append(nn.Linear(a, b))
        if bn: L.append(nn.BatchNorm1d(b))
        L.append(act())
        if drop: L.append(nn.Dropout(drop))
    L.append(nn.Linear(widths[-2], widths[-1])); return nn.Sequential(*L)


def fit_house(model, epochs=300, lr=1e-2, wd=0., opt="adam", bs=None, val_frac=.2, patience=None, seed=0, mom=0.9):
    torch.manual_seed(seed)
    n = len(Xtr_t); nv = int(n * val_frac); idx = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    vi, ti = idx[:nv], idx[nv:]
    Xa, ya, Xv, yv = Xtr_t[ti], ytr_t[ti], Xtr_t[vi], ytr_t[vi]
    o = {"adam": lambda: torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd),
         "sgd": lambda: torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd),
         "mom": lambda: torch.optim.SGD(model.parameters(), lr=lr, momentum=mom, weight_decay=wd)}[opt]()
    tl, vl, best, best_state, bad, best_ep = [], [], 1e9, None, 0, 0
    for ep in range(epochs):
        model.train()
        if bs is None: batches = [(Xa, ya)]
        else:
            p = torch.randperm(len(Xa)); batches = [(Xa[p[i:i + bs]], ya[p[i:i + bs]]) for i in range(0, len(Xa), bs)]
        for xb, yb in batches:
            o.zero_grad(); F.mse_loss(model(xb), yb).backward(); o.step()
        model.eval()
        with torch.no_grad(): tl.append(F.mse_loss(model(Xa), ya).item()); vl.append(F.mse_loss(model(Xv), yv).item())
        if vl[-1] < best: best, best_ep, bad = vl[-1], ep, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else: bad += 1
        if patience and bad >= patience: break
    return tl, vl, best_ep, best_state


def test_rmse(model, state=None):
    if state: model.load_state_dict(state)
    model.eval()
    with torch.no_grad(): return rmse_k(model(Xte_t).numpy().ravel(), yte_np)


# ---------------- E1: house MLP + overfitting + regularisation ----------------
log("E1 house MLP")
torch.manual_seed(0)
lin = nn.Linear(9, 1); tl, vl, be, st = fit_house(lin, 300, 1e-2); R["nn_linear_rmse"] = test_rmse(lin)
small = mlp([9, 32, 16, 1]); tl_s, vl_s, be_s, st_s = fit_house(small, 400, 5e-3, patience=40)
R["small_rmse"] = test_rmse(small, st_s); R["small_best_epoch"] = be_s; R["small_params"] = sum(p.numel() for p in small.parameters())
big = mlp([9, 256, 256, 256, 1]); tl_b, vl_b, be_b, st_b = fit_house(big, 600, 3e-3)       # no regularisation, train all epochs
big_final = test_rmse(big); R["big_final_rmse"] = big_final; R["big_best_epoch"] = be_b; R["big_params"] = sum(p.numel() for p in big.parameters())
R["big_train_loss_final"], R["big_val_loss_final"], R["big_val_loss_best"] = tl_b[-1], vl_b[-1], min(vl_b)
R["big_early_stop_rmse"] = test_rmse(big, st_b)
reg = mlp([9, 256, 256, 256, 1], drop=0.2); tl_r, vl_r, be_r, st_r = fit_house(reg, 600, 3e-3, wd=1e-3, patience=60)
R["reg_rmse"] = test_rmse(reg, st_r); R["reg_best_epoch"] = be_r; R["reg_final_val"] = vl_r[-1]
fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.2]})
ax[0].plot(tl_b, c=BLUE, lw=2, label="train"); ax[0].plot(vl_b, c=RED, lw=2, label="validation"); ax[0].axvline(be_b, c=GREY, ls="--", lw=1)
ax[0].set_ylim(0, .5); ax[0].set_title("Big net, no safeguards", fontsize=8.5); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss (standardised MSE)"); ax[0].legend(frameon=False, fontsize=7)
ax[1].plot(tl_r, c=BLUE, lw=2, label="train"); ax[1].plot(vl_r, c=GREEN, lw=2, label="validation"); ax[1].set_ylim(0, .5)
ax[1].set_title("Same net + dropout, weight decay,\nearly stopping", fontsize=8.5); ax[1].set_xlabel("epoch"); ax[1].legend(frameon=False, fontsize=7)
names = ["Linear", "Small\nMLP", "Big MLP\nraw", "Big MLP\nsafe", "Boost-\ning"]
vals = [R["nn_linear_rmse"], R["small_rmse"], big_final, R["reg_rmse"], R["ml_gb_rmse"]]
ax[2].bar(range(5), vals, color=[GREY, BLUE, RED, GREEN, ORANGE], width=.65); ax[2].set_xticks(range(5)); ax[2].set_xticklabels(names, fontsize=7)
for i, v in enumerate(vals): ax[2].text(i, v + .5, f"${v:.0f}k", ha="center", fontsize=7, color=NAVY)
ax[2].set_title("Test error (RMSE, lower = better)", fontsize=8.5); ax[2].set_ylim(0, max(vals) * 1.2)
plt.tight_layout(); plt.savefig(OUT + "fig_house.png"); plt.close()

# ---------------- E2: activations + vanishing gradients ----------------
log("E2 activations")
z = np.linspace(-4, 4, 400); zt = torch.tensor(z, requires_grad=True)
acts = {"Sigmoid": torch.sigmoid, "Tanh": torch.tanh, "ReLU": F.relu, "Leaky ReLU": lambda t: F.leaky_relu(t, .1), "GELU": F.gelu}
cols = [RED, ORANGE, GREEN, BLUE, PURPLE]
fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.55))
for (nm, f), c in zip(acts.items(), cols):
    out = f(zt); g, = torch.autograd.grad(out.sum(), zt)
    ax[0].plot(z, out.detach(), c=c, lw=1.8, label=nm); ax[1].plot(z, g, c=c, lw=1.8)
ax[0].set_ylim(-1.3, 3); ax[0].set_title("Activation functions", fontsize=8.5); ax[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
ax[1].set_ylim(-.2, 1.3); ax[1].set_title("Their slopes (what backprop uses)", fontsize=8.5)
def grad_norms(act, depth=10, width=32, seed=0, init="default"):
    torch.manual_seed(seed); layers = []; d = 9
    for _ in range(depth): layers += [nn.Linear(d, width), act()]; d = width
    net = nn.Sequential(*layers, nn.Linear(width, 1))
    if init == "xavier":
        for m in net:
            if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight)
    if init == "he":
        for m in net:
            if isinstance(m, nn.Linear): nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    F.mse_loss(net(Xtr_t), ytr_t).backward()
    return [m.weight.grad.norm().item() for m in net if isinstance(m, nn.Linear)][:depth]
gs = grad_norms(nn.Sigmoid); gr = grad_norms(nn.ReLU, init="he")
R["vg_sigmoid_first"], R["vg_sigmoid_last"] = gs[0], gs[-1]; R["vg_relu_first"], R["vg_relu_last"] = gr[0], gr[-1]
ax[2].semilogy(range(1, 11), gs, c=RED, lw=2, marker="o", ms=3, label="sigmoid"); ax[2].semilogy(range(1, 11), gr, c=GREEN, lw=2, marker="o", ms=3, label="ReLU + He init")
ax[2].set_xlabel("layer (1 = nearest the input)"); ax[2].set_title("Gradient size per layer, 10-layer net", fontsize=8.5); ax[2].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "fig_act.png"); plt.close()

# ---------------- E3: optimisers ----------------
log("E3 optimisers")
opt_res, curves = {}, {}
for lab, kw in (("SGD", dict(opt="sgd", lr=.02)), ("SGD + momentum", dict(opt="mom", lr=.02)), ("Adam", dict(opt="adam", lr=.005))):
    torch.manual_seed(0); m = mlp([9, 32, 16, 1])
    tl_, vl_, be_, st_ = fit_house(m, 60, bs=32, **kw)
    curves[lab] = tl_; opt_res[lab] = dict(loss_ep5=tl_[4], loss_ep20=tl_[19], loss_ep60=tl_[-1], val60=vl_[-1])
R["opt"] = opt_res
fig, ax = plt.subplots(1, 2, figsize=(9.4, 2.4))
for (lab, c), col in zip(curves.items(), (RED, ORANGE, GREEN)): ax[0].plot(c, lw=2, c=col, label=lab)
ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss"); ax[0].set_title("Same network, three optimisers", fontsize=8.5); ax[0].legend(frameon=False, fontsize=7)
for lr_, col in ((1e-4, BLUE), (5e-3, GREEN), (0.3, RED)):
    torch.manual_seed(0); m = mlp([9, 32, 16, 1]); tl_, _, _, _ = fit_house(m, 60, lr=lr_, opt="adam", bs=32)
    ax[1].plot(tl_, c=col, lw=2, label=f"lr = {lr_:g}"); R[f"adam_lr_{lr_:g}"] = tl_[-1]
ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_title("Adam: the learning rate still matters", fontsize=8.5); ax[1].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "fig_opt.png"); plt.close()

# ---------------- E4: digits, MLP vs CNN ----------------
log("E4 digits")
d = load_digits(); Xd = (d.images / 16.0).astype(np.float32); yd = d.target
Xdtr, Xdte, ydtr, ydte = train_test_split(Xd, yd, test_size=.25, random_state=0, stratify=yd)
tr_x = torch.tensor(Xdtr)[:, None]; te_x = torch.tensor(Xdte)[:, None]; tr_y = torch.tensor(ydtr); te_y = torch.tensor(ydte)
shift = lambda t, dx: torch.roll(t, dx, dims=3)
R["digits_n"], R["digits_train"], R["digits_test"] = len(yd), len(ydtr), len(ydte)
lr_sk = LogisticRegression(max_iter=2000).fit(Xdtr.reshape(len(Xdtr), -1), ydtr); R["digits_logreg"] = float(lr_sk.score(Xdte.reshape(len(Xdte), -1), ydte))
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(s, x): return s.net(x)
class CNN(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv2d(1, 8, 3, padding=1); s.c2 = nn.Conv2d(8, 16, 3, padding=1); s.fc = nn.Linear(16 * 2 * 2, 10)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2); return s.fc(x.flatten(1))
def train_cls(model, x, y_, epochs=60, lr=3e-3, bs=64, augment=False, seed=0):
    torch.manual_seed(seed); o = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train(); p = torch.randperm(len(x))
        for i in range(0, len(x), bs):
            xb, yb = x[p[i:i + bs]], y_[p[i:i + bs]]
            if augment: xb = shift(xb, int(torch.randint(-1, 2, (1,))))
            o.zero_grad(); F.cross_entropy(model(xb), yb).backward(); o.step()
    return model
def acc(model, x, y_):
    model.eval()
    with torch.no_grad(): return float((model(x).argmax(1) == y_).float().mean())
npar = lambda m: sum(p.numel() for p in m.parameters())
dres = {}
for nm, mk, aug in (("MLP", MLP, False), ("CNN", CNN, False), ("CNN + shift augmentation", CNN, True)):
    m = train_cls(mk(), tr_x, tr_y, augment=aug)
    dres[nm] = dict(params=npar(m), train=acc(m, tr_x, tr_y), test=acc(m, te_x, te_y), shifted=acc(m, shift(te_x, 1), te_y))
    if nm == "CNN": cnn_model = m
R["digits"] = dres
log(f"digits {dres}")
fig = plt.figure(figsize=(9.4, 2.7))
for i in range(10):
    a = fig.add_axes([0.01 + (i % 5) * 0.058, 0.50 - (i // 5) * 0.42, 0.052, 0.38]); a.imshow(Xd[i], cmap="gray_r"); a.axis("off"); a.set_title(str(yd[i]), fontsize=7, pad=2)
w = cnn_model.c1.weight.detach().numpy()[:, 0]
for i in range(8):
    a = fig.add_axes([0.335 + (i % 4) * 0.075, 0.50 - (i // 4) * 0.42, 0.068, 0.38]); a.imshow(w[i], cmap="RdBu_r", vmin=-abs(w).max(), vmax=abs(w).max()); a.axis("off")
fig.text(.15, .96, "Input: 8×8 digit images", ha="center", fontsize=8, fontweight="bold", color=NAVY)
fig.text(.48, .96, "8 filters the CNN learned (3×3)", ha="center", fontsize=8, fontweight="bold", color=NAVY)
a = fig.add_axes([0.70, 0.22, 0.28, 0.62]); nm_ = list(dres); xs = np.arange(3)
a.bar(xs - .2, [dres[k]["test"] * 100 for k in nm_], .38, color=BLUE, label="test"); a.bar(xs + .2, [dres[k]["shifted"] * 100 for k in nm_], .38, color=ORANGE, label="test, shifted 1 px")
a.set_xticks(xs); a.set_xticklabels(["MLP", "CNN", "CNN + aug."], fontsize=6.5); a.set_ylim(0, 118); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("accuracy %", fontsize=7)
a.legend(frameon=False, fontsize=6, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.02)); a.set_title("Accuracy", fontsize=8.5, pad=2)
plt.savefig(OUT + "fig_cnn.png"); plt.close()

# ---------------- E5: sequence memory: RNN vs LSTM vs GRU vs attention ----------------
log("E5 sequences")
V, NC = 10, 6
def make_seq(n, T, seed):
    g = torch.Generator().manual_seed(seed); x = torch.randint(0, V, (n, T), generator=g); return x, x[:, 0] % NC   # label = class of the FIRST token
class RNNc(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.emb = nn.Embedding(V, 16); s.kind = kind
        s.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](16, 32, batch_first=True); s.fc = nn.Linear(32, NC)
        if kind == "LSTM":                      # standard trick: start with the forget gate "open" (bias = 1)
            for n_, p_ in s.rnn.named_parameters():
                if "bias" in n_: p_.data[32:64] = 1.0
    def forward(s, x, ret_emb=False):
        e = s.emb(x)
        if ret_emb: e.retain_grad(); s.e = e
        o, _ = s.rnn(e); return s.fc(o[:, -1])
class Attn(nn.Module):
    def __init__(s, T):
        super().__init__(); s.emb = nn.Embedding(V, 32); s.pos = nn.Embedding(T + 1, 32)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 2, 64, dropout=0., batch_first=True), 1); s.fc = nn.Linear(32, NC); s.T = T
    def forward(s, x):
        p = torch.arange(x.shape[1])[None]; h = s.enc(s.emb(x) + s.pos(p)); return s.fc(h[:, -1])
def run_seq(kind, T, epochs=60, seed=0):
    torch.manual_seed(seed); xtr, ytr_ = make_seq(2400, T, 1); xte, yte_ = make_seq(800, T, 2)
    m = Attn(T) if kind == "Attention" else RNNc(kind); o = torch.optim.Adam(m.parameters(), lr=3e-3)
    for ep in range(epochs):
        p = torch.randperm(len(xtr)); m.train()
        for i in range(0, len(xtr), 64):
            xb, yb = xtr[p[i:i + 64]], ytr_[p[i:i + 64]]; o.zero_grad(); F.cross_entropy(m(xb), yb).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
    m.eval()
    with torch.no_grad(): return float((m(xte).argmax(1) == yte_).float().mean())
Ts = [10, 20, 30, 40, 60]; seq = {k: [] for k in ("RNN", "LSTM", "GRU", "Attention")}
for T in Ts:
    for k in seq: seq[k].append(float(np.mean([run_seq(k, T, seed=sd) for sd in (0, 1)]))); log(f"seq {k} T={T} acc={seq[k][-1]:.3f}")
R["seq_T"] = Ts; R["seq"] = seq; R["seq_chance"] = 1 / NC
# gradient reaching each time step (untrained) at T=30
def grad_per_step(kind, T=30, seed=0):
    torch.manual_seed(seed); m = RNNc(kind); x, y_ = make_seq(256, T, 3); F.cross_entropy(m(x, ret_emb=True), y_).backward()
    g = m.e.grad.norm(dim=2).mean(0).detach().numpy(); return g / g.max()
gp = {k: grad_per_step(k) for k in ("RNN", "LSTM", "GRU")}
R["grad_first_over_last"] = {k: float(v[0] / v[-1]) for k, v in gp.items()}
fig, ax = plt.subplots(1, 2, figsize=(9.4, 2.55))
for k, c, mk in (("RNN", RED, "o"), ("LSTM", GREEN, "s"), ("GRU", BLUE, "^"), ("Attention", PURPLE, "D")):
    ax[0].plot(Ts, [v * 100 for v in seq[k]], c=c, lw=2, marker=mk, ms=4, label=k)
ax[0].axhline(100 / NC, c=GREY, ls="--", lw=1); ax[0].text(Ts[0], 100 / NC + 2, "guessing level", fontsize=6.5, color=GREY, ha="left")
ax[0].set_xlabel("sequence length (steps to remember)"); ax[0].set_ylabel("test accuracy %"); ax[0].set_title("Remember the FIRST item (mean of 2 runs)", fontsize=8.5); ax[0].legend(frameon=False, fontsize=7)
for k, c in (("RNN", RED), ("LSTM", GREEN), ("GRU", BLUE)): ax[1].semilogy(range(1, 31), np.maximum(gp[k], 1e-12), c=c, lw=2, label=k)
ax[1].set_xlabel("time step (30 = most recent)"); ax[1].set_ylabel("relative gradient size"); ax[1].set_title("How much learning signal reaches each step", fontsize=8.5); ax[1].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "fig_seq.png"); plt.close()
R["seq_params"] = {"RNN": npar(RNNc("RNN")), "LSTM": npar(RNNc("LSTM")), "GRU": npar(RNNc("GRU")), "Attention": npar(Attn(60))}

# ---------------- E6: autoencoder vs PCA ----------------
log("E6 autoencoder")
flat_tr = torch.tensor(Xdtr.reshape(len(Xdtr), -1)); flat_te = torch.tensor(Xdte.reshape(len(Xdte), -1))
torch.manual_seed(0)
ae = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 64), nn.Sigmoid())
o = torch.optim.Adam(ae.parameters(), lr=3e-3)
for ep in range(300):
    p = torch.randperm(len(flat_tr))
    for i in range(0, len(p), 64): xb = flat_tr[p[i:i + 64]]; o.zero_grad(); F.mse_loss(ae(xb), xb).backward(); o.step()
ae.eval()
with torch.no_grad(): rec = ae(flat_te)
R["ae_mse"] = float(F.mse_loss(rec, flat_te)); pca = PCA(8).fit(Xdtr.reshape(len(Xdtr), -1))
prec = pca.inverse_transform(pca.transform(Xdte.reshape(len(Xdte), -1))); R["pca8_mse"] = float(((prec - Xdte.reshape(len(Xdte), -1)) ** 2).mean())
R["ae_ratio"] = 64 / 8
fig, ax = plt.subplots(3, 10, figsize=(7.2, 2.3))
for i in range(10):
    for r, (im, t) in enumerate(((Xdte[i], "original"), (rec[i].reshape(8, 8).numpy(), "autoencoder (8 numbers)"), (prec[i].reshape(8, 8), "PCA (8 numbers)"))):
        ax[r, i].imshow(im, cmap="gray_r", vmin=0, vmax=1); ax[r, i].axis("off")
        if i == 0: ax[r, i].set_title(t, fontsize=7, loc="left", color=NAVY, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT + "fig_ae.png"); plt.close()

R["runtime_s"] = time.time() - T0
json.dump(R, open(OUT + "results_dl.json", "w"), indent=1); log("done"); print(json.dumps({k: v for k, v in R.items()}, indent=1)[:6000])
