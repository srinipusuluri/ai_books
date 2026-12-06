"""Runs every House-price experiment used in the book. Saves charts + results.json."""
import json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor,
                              BaggingRegressor, StackingRegressor, HistGradientBoostingRegressor)
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

warnings.filterwarnings("ignore")
OUT = "/private/tmp/claude-501/s/437119253141/scratchpad/build/"
NAVY, ORANGE, BLUE, GREEN, PURPLE, RED, GREY = "#0B1F3A", "#F59E0B", "#0EA5E9", "#059669", "#7C3AED", "#DC2626", "#64748B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": NAVY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "figure.dpi": 200})
R = {}
rng = np.random.default_rng(42)

# ---------------- the house dataset (synthetic, price in $1000s) ----------------
N = 800
sqft = rng.uniform(600, 4000, N)
bed = np.clip(np.round(sqft / 900 + rng.normal(0, .7, N)), 1, 6)
bath = np.clip(np.round(bed * .6 + rng.normal(0, .5, N)), 1, 5)
age = rng.uniform(0, 60, N)
dist = rng.uniform(1, 30, N)                       # miles to downtown
school = np.clip(rng.normal(6, 2, N), 1, 10)       # school rating
# junk columns that SHOULD NOT matter (used to show regularisation / feature selection)
j1, j2, j3 = rng.normal(size=(3, N))
price = (30 + 0.085 * sqft * (0.55 + 0.08 * school) * (1.3 - 0.022 * dist) + 16 * bath
         + 45 * (school > 7.5) - 0.7 * age - 40 * (age > 40) + 70 * np.exp(-dist / 4)
         + rng.normal(0, 18, N))
price = np.clip(price, 60, None)
names = ["sqft", "bedrooms", "bathrooms", "age", "dist_downtown", "school", "junk1", "junk2", "junk3"]
X = np.c_[sqft, bed, bath, age, dist, school, j1, j2, j3]
y = price
R["ytr_mean_placeholder"] = 0; R["n"] = N; R["price_mean"] = float(y.mean()); R["price_min"] = float(y.min()); R["price_max"] = float(y.max())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=0)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
R["ntrain"], R["ntest"] = len(ytr), len(yte); R["ytr_mean"] = float(ytr.mean()); R["x_std"] = float(Xtr[:, 0].std())

# ---------------- 1. one-feature line, weights & bias ----------------
s = Xtr[:, 0:1]
lr = LinearRegression().fit(s, ytr)
R["line_w"], R["line_b"] = float(lr.coef_[0]), float(lr.intercept_)
R["line_r2_te"] = float(r2_score(yte, lr.predict(Xte[:, 0:1])))
R["line_pred_2000"] = float(lr.predict([[2000]])[0])

# gradient descent by hand on standardized sqft
mu, sd = s.mean(), s.std()
z = ((s[:, 0] - mu) / sd); ym, ys = ytr.mean(), ytr.std(); t = (ytr - ym) / ys
w, b, lrate, losses, snap = 0., 0., 0.1, [], {}
for i in range(60):
    p = w * z + b; e = p - t
    losses.append(float((e ** 2).mean()))
    w -= lrate * 2 * (e * z).mean(); b -= lrate * 2 * e.mean()
    if i in (0, 3, 10, 59): snap[i] = (w, b)
R["gd_loss0"], R["gd_loss10"], R["gd_loss59"] = losses[0], losses[10], losses[59]
# convert to original units
w_orig = w * ys / sd; b_orig = ym + ys * b - w_orig * mu
R["gd_w"], R["gd_b"] = float(w_orig), float(b_orig)

fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.7))
ax[0].scatter(s, ytr, s=6, c=BLUE, alpha=.45)
xs = np.linspace(600, 4000, 50)
for k, col in zip((0, 3, 59), (RED, ORANGE, GREEN)):
    wk, bk = snap[k]
    ax[0].plot(xs, ym + ys * (wk * (xs - mu) / sd + bk), c=col, lw=2, label=f"step {k+1}")
ax[0].set_xlabel("size (sqft)"); ax[0].set_ylabel("price ($1000s)"); ax[0].set_title("The line learns"); ax[0].legend(frameon=False, fontsize=7)
ax[1].plot(losses, c=NAVY, lw=2); ax[1].set_xlabel("step"); ax[1].set_ylabel("loss (MSE)"); ax[1].set_title("Loss goes down")
for lrt, col in ((0.01, BLUE), (0.1, GREEN), (1.05, RED)):
    ww, ls = 0., []
    for i in range(30):
        e = ww * z - t; ls.append((e ** 2).mean()); ww -= lrt * 2 * (e * z).mean()
    ax[2].plot(ls, c=col, lw=2, label=f"rate {lrt}")
ax[2].set_ylim(0, 2.2); ax[2].set_xlabel("step"); ax[2].set_title("Learning rate matters"); ax[2].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "fig_gd.png"); plt.close()

# ---------------- 2. under/over-fit with polynomial degree (one-neighbourhood toy) ----------------
def toy(n, seed):
    r = np.random.default_rng(seed); x = r.uniform(800, 3800, n)
    return x[:, None], 420 * (1 - np.exp(-x / 1400)) - 20 + r.normal(0, 30, n)
xs_s, ys_s = toy(15, 5); xT, yT = toy(400, 99)
deg_tr, deg_te = [], []
mk = lambda d, reg=None: make_pipeline(StandardScaler(), PolynomialFeatures(d), reg or LinearRegression())
for d in range(1, 13):
    m = mk(d).fit(xs_s, ys_s); deg_tr.append(rmse(ys_s, m.predict(xs_s))); deg_te.append(rmse(yT, m.predict(xT)))
R["deg_tr"], R["deg_te"] = deg_tr, deg_te
R["best_deg"] = int(np.argmin(deg_te)) + 1
fig, ax = plt.subplots(1, 4, figsize=(9.4, 2.55), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
xs = np.linspace(800, 3800, 300)
for a_, d, ttl, col in zip(ax[:3], (1, 3, 12), ("Underfit (degree 1)", "Good fit (degree 3)", "Overfit (degree 12)"), (ORANGE, GREEN, RED)):
    a_.scatter(xs_s, ys_s, s=10, c=BLUE); a_.plot(xs, mk(d).fit(xs_s, ys_s).predict(xs[:, None]), c=col, lw=2)
    a_.set_ylim(0, 500); a_.set_title(ttl, fontsize=8); a_.set_xlabel("sqft")
ax[0].set_ylabel("price ($1000s)")
ax[3].plot(range(1, 13), deg_tr, c=BLUE, lw=2, marker="o", ms=3, label="train error")
ax[3].plot(range(1, 13), deg_te, c=RED, lw=2, marker="o", ms=3, label="test error")
ax[3].set_yscale("log"); ax[3].set_xlabel("model complexity (degree)"); ax[3].set_title("Error vs complexity", fontsize=8); ax[3].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "fig_fit.png"); plt.close()

# ---------------- 3. bias / variance: refit on many different 25-house samples ----------------
bvr = {}
for d in (1, 3, 12):
    P = np.array([mk(d).fit(*toy(15, 1000 + r)).predict(np.array([[1500], [3000]])) for r in range(80)])
    true = 420 * (1 - np.exp(-np.array([1500, 3000]) / 1400)) - 20
    bvr[d] = dict(bias=float(np.abs(P.mean(0) - true).mean()), spread=float(P.std(0).mean()))
R["bv"] = bvr

# ---------------- 4. regularisation path ----------------
sc = StandardScaler().fit(Xtr); Xs, Xts = sc.transform(Xtr), sc.transform(Xte)
alphas = np.logspace(-2, 2.2, 40)
coefR = np.array([Ridge(alpha=a * 10).fit(Xs, ytr).coef_ for a in alphas])
coefL = np.array([Lasso(alpha=a / 4, max_iter=20000).fit(Xs, ytr).coef_ for a in alphas])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.7), sharey=True)
cols = [NAVY, BLUE, GREEN, ORANGE, PURPLE, "#14B8A6", RED, RED, RED]
for a, C, ttl in ((ax[0], coefR, "Ridge (L2): shrinks"), (ax[1], coefL, "Lasso (L1): drops to zero")):
    for j in range(9):
        a.plot(alphas, C[:, j], c=cols[j], lw=2 if j < 6 else 1.2, ls="-" if j < 6 else "--", label=names[j] if a is ax[1] else None)
    a.set_xscale("log"); a.set_xlabel("penalty strength (more regularisation →)"); a.set_title(ttl)
ax[0].set_ylabel("weight (std. units)"); ax[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, .5))
plt.tight_layout(); plt.savefig(OUT + "fig_reg.png"); plt.close()
lin = LinearRegression().fit(Xs, ytr)
ridge = Ridge(alpha=50).fit(Xs, ytr); lasso = Lasso(alpha=2, max_iter=20000).fit(Xs, ytr)
enet = ElasticNet(alpha=.1, l1_ratio=.5, max_iter=20000).fit(Xs, ytr)
R["coef"] = {n: [float(lin.coef_[i]), float(ridge.coef_[i]), float(lasso.coef_[i])] for i, n in enumerate(names)}
R["lasso_zero"] = [n for n, c in zip(names, lasso.coef_) if abs(c) < 1e-9]
R["reg_rmse"] = {k: rmse(yte, m.predict(Xts)) for k, m in (("OLS", lin), ("Ridge", ridge), ("Lasso", lasso), ("ElasticNet", enet))}
reg_demo = {}
for lab, reg in (("No penalty", LinearRegression()), ("Ridge", Ridge(alpha=1)), ("Lasso", Lasso(alpha=.5, max_iter=100000))):
    m = make_pipeline(StandardScaler(), PolynomialFeatures(10), StandardScaler(), reg).fit(xs_s, ys_s)
    reg_demo[lab] = rmse(yT, m.predict(xT))
R["reg_demo"] = reg_demo

# ---------------- 5. the big algorithm comparison ----------------
models = {
    "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=50)),
    "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=2, max_iter=20000)),
    "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsRegressor(7)),
    "Decision tree (no limit)": DecisionTreeRegressor(random_state=0),
    "Decision tree (min leaf 5)": DecisionTreeRegressor(min_samples_leaf=5, random_state=0),
    "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=300, epsilon=5, gamma=.05)),
    "Bagging of trees": BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=0),
    "Random forest": RandomForestRegressor(200, min_samples_leaf=2, max_features=0.5, random_state=0),
    "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=100, random_state=0),
    "Gradient boosting": GradientBoostingRegressor(n_estimators=250, learning_rate=.05, max_depth=3, subsample=.8, random_state=0),
    "Hist. gradient boosting": HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, random_state=0),
    "Stacking": StackingRegressor([("rf", RandomForestRegressor(100, min_samples_leaf=2, max_features=0.5, random_state=0)),
                                   ("gb", GradientBoostingRegressor(n_estimators=250, learning_rate=.05, subsample=.8, random_state=0)),
                                   ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=50)))], final_estimator=Ridge()),
}
res = {}
for k, m in models.items():
    m.fit(Xtr, ytr)
    res[k] = dict(tr_r2=float(r2_score(ytr, m.predict(Xtr))), te_r2=float(r2_score(yte, m.predict(Xte))),
                  te_rmse=rmse(yte, m.predict(Xte)), te_mae=float(mean_absolute_error(yte, m.predict(Xte))))
R["algos"] = res
order = sorted(res, key=lambda k: res[k]["te_rmse"])
fig, ax = plt.subplots(figsize=(9.2, 3.1))
yy = np.arange(len(order))
ax.barh(yy, [res[k]["te_rmse"] for k in order], color=[GREEN if i == 0 else BLUE for i in range(len(order))], height=.62)
for i, k in enumerate(order): ax.text(res[k]["te_rmse"] + .3, i, f'${res[k]["te_rmse"]:.1f}k', va="center", fontsize=7, color=NAVY)
ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=7.5); ax.invert_yaxis(); ax.set_xlabel("test error: RMSE in $1000s (lower is better)")
plt.tight_layout(); plt.savefig(OUT + "fig_algos.png"); plt.close()
R["order"] = order

# cross-validation example
cv = cross_val_score(models["Random forest"], Xtr, ytr, cv=5, scoring="r2")
R["cv"] = [float(c) for c in cv]; R["cv_mean"], R["cv_std"] = float(cv.mean()), float(cv.std())

# ---------------- 6. tree depth + importance ----------------
dd = list(range(1, 16)); dtr, dte = [], []
for d in dd:
    t_ = DecisionTreeRegressor(max_depth=d, random_state=0).fit(Xtr, ytr)
    dtr.append(rmse(ytr, t_.predict(Xtr))); dte.append(rmse(yte, t_.predict(Xte)))
R["tree_depth_best"] = int(dd[int(np.argmin(dte))]); R["tree_dtr"], R["tree_dte"] = dtr, dte
rf = models["Random forest"]; imp = rf.feature_importances_
R["imp"] = {n: float(v) for n, v in zip(names, imp)}
tshow = DecisionTreeRegressor(max_depth=2, random_state=0).fit(Xtr[:, :6], ytr)
fig, ax = plt.subplots(1, 2, figsize=(9.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
plot_tree(tshow, feature_names=names[:6], filled=True, rounded=True, fontsize=7, ax=ax[0], impurity=False, precision=0)
ax[0].set_title("A tiny house-price tree (depth 2)", fontsize=8.5)
o = np.argsort(imp)
ax[1].barh([names[i] for i in o], imp[o], color=[RED if names[i].startswith("junk") else BLUE for i in o], height=.65)
ax[1].set_title("Random forest: which features matter?", fontsize=8.5); ax[1].set_xlabel("importance")
plt.tight_layout(); plt.savefig(OUT + "fig_tree.png"); plt.close()

# ---------------- 7. classification: "expensive house?" ----------------
yc = (y > np.median(y)).astype(int)
Xc = X[:, [0, 3]]                                   # sqft + age for 2-D boundary pictures
Xctr, Xcte, yctr, ycte = train_test_split(Xc, yc, test_size=.25, random_state=1)
cls_sets = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
            "Naive Bayes": GaussianNB(),
            "KNN (k=1)": make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
            "KNN (k=25)": make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
            "Decision tree (no limit)": DecisionTreeClassifier(random_state=0),
            "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
            "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=3))}
cres = {}
for k, m in cls_sets.items():
    m.fit(Xctr, yctr); cres[k] = [float(accuracy_score(yctr, m.predict(Xctr))), float(accuracy_score(ycte, m.predict(Xcte)))]
R["cls"] = cres
gx, gy = np.meshgrid(np.linspace(600, 4000, 200), np.linspace(0, 60, 200)); G = np.c_[gx.ravel(), gy.ravel()]
from matplotlib.colors import ListedColormap
cm = ListedColormap(["#FDE7C2", "#BFE9D5"])
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.45), sharey=True)
for a, k in zip(ax, ("KNN (k=1)", "KNN (k=25)", "Decision tree (depth 3)", "SVM (RBF)")):
    a.contourf(gx, gy, cls_sets[k].predict(G).reshape(gx.shape), cmap=cm, alpha=.9)
    a.scatter(Xctr[:, 0], Xctr[:, 1], c=np.where(yctr == 1, GREEN, ORANGE), s=5, alpha=.7)
    a.set_title(f"{k}\ntest acc {cres[k][1]*100:.1f}%", fontsize=7.5); a.set_xlabel("sqft")
ax[0].set_ylabel("age (years)")
plt.tight_layout(); plt.savefig(OUT + "fig_cls.png"); plt.close()
# logistic probability for a sample house
lg = cls_sets["Logistic regression"]; from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
pc = lg_pred = cls_sets["Logistic regression"].predict(Xcte)
tn, fp, fn, tp = confusion_matrix(ycte, pc).ravel()
R["conf"] = dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), acc=float(accuracy_score(ycte, pc)),
                 prec=float(precision_score(ycte, pc)), rec=float(recall_score(ycte, pc)), f1=float(f1_score(ycte, pc)))
R["median_price"] = float(np.median(y))
R["logit_prob"] = float(lg.predict_proba([[2800, 5]])[0, 1])
nb = cls_sets["Naive Bayes"]

# ---------------- 8. unsupervised ----------------
Xu = StandardScaler().fit_transform(X[:, [0, 3, 4, 5]])
km = KMeans(3, n_init=10, random_state=0).fit(Xu)
R["kmeans_sizes"] = [int((km.labels_ == i).sum()) for i in range(3)]
R["kmeans_mean_price"] = [float(y[km.labels_ == i].mean()) for i in range(3)]
R["kmeans_mean_sqft"] = [float(X[km.labels_ == i, 0].mean()) for i in range(3)]
R["inertia"] = [float(KMeans(k, n_init=5, random_state=0).fit(Xu).inertia_) for k in range(1, 9)]
pca = PCA().fit(StandardScaler().fit_transform(X[:, :6]))
R["pca_var"] = [float(v) for v in pca.explained_variance_ratio_]
P2 = PCA(2).fit_transform(StandardScaler().fit_transform(X[:, :6]))
db = DBSCAN(eps=1.0, min_samples=10).fit(Xu); R["dbscan_clusters"] = int(db.labels_.max() + 1); R["dbscan_noise"] = int((db.labels_ == -1).sum())
fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.5))
for i, col in enumerate((BLUE, ORANGE, GREEN)):
    ax[0].scatter(X[km.labels_ == i, 0], X[km.labels_ == i, 3], s=5, c=col, alpha=.6, label=f"group {i+1}")
ax[0].set_xlabel("sqft"); ax[0].set_ylabel("age"); ax[0].set_title("K-Means: 3 house groups", pad=16); ax[0].legend(frameon=False, fontsize=6.5, markerscale=3, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0), handletextpad=.1, columnspacing=.6)
ax[1].plot(range(1, 9), R["inertia"], c=NAVY, marker="o", ms=3, lw=2); ax[1].set_xlabel("number of clusters K"); ax[1].set_title("Elbow: pick K")
ax[2].bar(range(1, 7), np.array(R["pca_var"]) * 100, color=BLUE); ax[2].set_xlabel("principal component"); ax[2].set_ylabel("% variance"); ax[2].set_title("PCA: how much each keeps")
plt.tight_layout(); plt.savefig(OUT + "fig_unsup.png"); plt.close()

# ---------------- 9. boosting vs bagging learning curves ----------------
gb = GradientBoostingRegressor(n_estimators=400, learning_rate=.05, max_depth=3, subsample=.8, random_state=0).fit(Xtr, ytr)
st = [rmse(yte, p) for p in gb.staged_predict(Xte)]
R["gb_best_n"] = int(np.argmin(st)) + 1; R["gb_best"] = float(min(st)); R["gb_n1"] = st[0]; R["gb_n400"] = st[-1]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 2.5))
ax[0].plot(range(1, 401), st, c=GREEN, lw=2); ax[0].set_xlabel("number of trees added"); ax[0].set_ylabel("test RMSE ($1000s)"); ax[0].set_title("Boosting: each tree fixes mistakes")
ne = [1, 3, 5, 10, 25, 50, 100, 200]
oob = [rmse(yte, RandomForestRegressor(n, random_state=0, min_samples_leaf=2, max_features=0.5).fit(Xtr, ytr).predict(Xte)) for n in ne]
ax[1].plot(ne, oob, c=BLUE, lw=2, marker="o", ms=3); ax[1].set_xscale("log"); ax[1].set_xlabel("number of trees averaged"); ax[1].set_title("Bagging: averaging cuts variance")
plt.tight_layout(); plt.savefig(OUT + "fig_ens.png"); plt.close()
R["rf_1tree"], R["rf_200"] = oob[0], oob[-1]

# ---------------- 10. data leakage / scaling effect on KNN ----------------
knn_raw = KNeighborsRegressor(7).fit(Xtr, ytr); R["knn_raw_rmse"] = rmse(yte, knn_raw.predict(Xte))
R["knn_scaled_rmse"] = res["KNN (k=7)"]["te_rmse"]
R["baseline_rmse"] = rmse(yte, np.full_like(yte, ytr.mean()))

json.dump(R, open(OUT + "results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("tree_dtr", "tree_dte", "inertia")}, indent=1)[:7000])
