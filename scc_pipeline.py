# ============================================================
# EcoSCC — Full pipeline for SCC strength modeling & design
# Phases 0–7 exactly as requested, with exports:
#   - results/tables/*.xlsx
#   - results/figures/*.eps  (600 dpi, CMU/Computer Modern look)
#
# Notes:
# - Uses std scientific stack only (numpy/pandas/scipy/sklearn/matplotlib).
# - Optional GPU if xgboost with GPU is available; otherwise CPU primary model
#   uses sklearn HistGradientBoostingRegressor with monotone constraints.
# - Handles tiny N by switching to repeated K-fold for outer CV.
# - No seaborn; each chart is a single-plot figure (no subplots), colorful,
#   and LaTeX-styled (mathtext Computer Modern).
# ============================================================

import os, sys, json, math, time, random, hashlib, warnings, itertools, textwrap, platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    KFold, RepeatedKFold, StratifiedKFold, train_test_split, GridSearchCV, learning_curve
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.ensemble import GradientBoostingRegressor
from scipy.optimize import minimize
from scipy import stats

import matplotlib
import matplotlib.pyplot as plt
import warnings, re



warnings.filterwarnings("ignore")
SEED = 2025
np.random.seed(SEED); random.seed(SEED)

# ---------------------- Paths & Folders ----------------------
ROOT = Path(os.getcwd())
DATA_DIR = ROOT / "data"
RAW_DIR  = DATA_DIR / "raw";   RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR = DATA_DIR / "proc";  PROC_DIR.mkdir(exist_ok=True)
SRC_DIR = ROOT / "src";        SRC_DIR.mkdir(exist_ok=True)
MODELS_DIR = ROOT / "models";  MODELS_DIR.mkdir(exist_ok=True)
RES_DIR = ROOT / "results";    RES_DIR.mkdir(exist_ok=True)
FIG_DIR = RES_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)
TAB_DIR = RES_DIR / "tables";  TAB_DIR.mkdir(exist_ok=True)
CFG_DIR = ROOT / "config";     CFG_DIR.mkdir(exist_ok=True)
NB_DIR  = ROOT / "notebooks";  NB_DIR.mkdir(exist_ok=True)

RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
LEDGER_PATH = RES_DIR / f"ledger_{RUN_TS}.json"
MANIFEST_PATH = RES_DIR / f"manifest_{RUN_TS}.json"

# ---------------------- Figure Styling (CMU/CM look) ----------------------
matplotlib.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.format": "eps",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.6,
    "figure.autolayout": True,
    "text.usetex": False,                    # keep portable (no TeX dependency)
    "mathtext.fontset": "cm",                # Computer Modern mathtext
    "mathtext.rm": "serif",
})
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["CMU Serif", "Computer Modern Serif", "Latin Modern Roman", "DejaVu Serif", "Times New Roman"]

def cm_fig(w=6.2, h=4.6):
    return plt.figure(figsize=(w, h))

def save_eps(fig, stem):
    out = FIG_DIR / f"{stem}.eps"
    fig.savefig(out, format="eps", dpi=600, bbox_inches="tight")
    plt.close(fig)

def save_excel(df, stem, sheet_name="Sheet1"):
    out = TAB_DIR / f"{stem}.xlsx"
    with pd.ExcelWriter(out, engine="xlsxwriter") as w:
        df.to_excel(w, index=False, sheet_name=sheet_name)

def save_multi_sheets(dfs, stem):
    out = TAB_DIR / f"{stem}.xlsx"
    with pd.ExcelWriter(out, engine="xlsxwriter") as w:
        for name, d in dfs.items():
            d.to_excel(w, index=False, sheet_name=name[:31])

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

# ---------------------- Phase 0 — Manifest & Ledger ----------------------
def collect_manifest():
    gpu_info = {}
    try:
        import xgboost as xgb
        gpu_info["xgboost"] = xgb.__version__
    except Exception:
        gpu_info["xgboost"] = None
    try:
        import torch
        gpu_info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            gpu_info["torch_device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    manifest = {
        "timestamp": RUN_TS,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "python": sys.version,
            "processor": platform.processor(),
            "machine": platform.machine(),
        },
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "scipy": __import__("scipy").__version__,
        },
        "gpu": gpu_info,
        "seed": SEED
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest

manifest = collect_manifest()

# Load data (prefers /mnt/data/scc_final_database.csv if present)
preferred = [
    Path("scc_final_database.csv"),
    Path("Dataset.csv"),
    RAW_DIR / "scc_input.csv"
]
df_raw = None
for p in preferred:
    if p.exists():
        try:
            df_raw = pd.read_csv(p)
            break
        except Exception:
            pass

if df_raw is None:
    # Fallback to your inline rows
    df_raw = pd.DataFrame({
        "Cement (kg/m3 )": [350,350,350],
        "Sand (kg/m3 )":   [890,890,890],
        "Gravel (kg/m3 )": [900,900,900],
        "admixture kg/m3": [170,170,170],
        "SP kg/m3":        [0,1.56,2.08],
        "water kg/m3":     [192.4,192.4,192.4],
        "VMA kg/m3":       [0,0,0],
        "fc' 28 days":     [50.8,73.48,71.44],
    })
    df_raw.to_csv(RAW_DIR / "scc_input.csv", index=False)

# Canonicalize columns
colmap = {
    'cement':'cement','cement (kg/m3)':'cement','cement (kg/m3 )':'cement','cement_kgm3':'cement',
    'sand':'sand','sand (kg/m3)':'sand','sand (kg/m3 )':'sand','fine aggregates':'sand',
    'gravel':'gravel','gravel (kg/m3)':'gravel','gravel (kg/m3 )':'gravel','coarse aggregates':'gravel',
    'admixture':'scm','admixture kg/m3':'scm','scm':'scm',
    'sp':'sp','sp kg/m3':'sp','superplasticizer':'sp',
    'water':'water','water kg/m3':'water','water (kg/m3)':'water',
    'vma':'vma','vma kg/m3':'vma',
    "fc' 28 days":'fc28','fc28':'fc28','compressive_strength':'fc28'
}


# --- Robust column canonicalization + mapping ---
import re

def _canon(c: str) -> str:
    s = str(c).lower()
    s = s.replace("’", "'").replace("′", "'").replace("³", "3")
    s = re.sub(r"\s+", " ", s)                 # collapse spaces (handles double spaces)
    s = s.strip()
    # remove common unit decorations and punctuation
    s = s.replace("(", " ").replace(")", " ")
    s = s.replace("/", " ").replace("-", " ")
    s = re.sub(r"\s*m\^?(-?)3\s*", " m3 ", s)  # m^3, m-3 → m3
    s = s.replace("kg m3", "kgm3")
    s = re.sub(r"[^a-z0-9_ ]+", " ", s)        # drop stray symbols
    s = re.sub(r"\s+", " ", s).strip()
    return s

df = df_raw.copy()
norm_cols = [_canon(c) for c in df.columns]

# Map normalized names to canonical schema
colmap = {
    # cement
    "cement": "cement", "cement kgm3": "cement", "cement kg m3": "cement",
    "cement kg m 3": "cement",

    # sand / fine aggregate
    "sand": "sand", "sand kgm3": "sand", "fine aggregates": "sand",
    "fine aggregate": "sand", "sand kg m3": "sand",

    # gravel / coarse aggregate
    "gravel": "gravel", "gravel kgm3": "gravel", "coarse aggregates": "gravel",
    "coarse aggregate": "gravel", "gravel kg m3": "gravel",

    # supplementary cementitious material / admixture
    "admixture": "scm", "admixture kgm3": "scm", "scm": "scm",
    "fly ash": "scm", "slag": "scm", "silica fume": "scm",

    # superplasticizer
    "sp": "sp", "sp kgm3": "sp", "superplasticizer": "sp",
    "superplasticizer kgm3": "sp",

    # water  (covers your 'water  kg/m3' → 'water kgm3' after _canon)
    "water": "water", "water kgm3": "water", "water kg m3": "water",

    # viscosity modifying agent
    "vma": "vma", "vma kgm3": "vma",

    # strength
    "fc 28 days": "fc28", "fc28": "fc28", "compressive_strength": "fc28",
    "f c 28 days": "fc28", "f c 28": "fc28"
}

# Apply mapping
mapped = [colmap.get(nc, nc) for nc in norm_cols]
df.columns = mapped

# Final sanity: assert required columns exist and show what’s present if not
expected = ['cement','sand','gravel','scm','sp','water','vma','fc28']
missing = [c for c in expected if c not in df.columns]
if missing:
    raise RuntimeError(
        f"Missing expected columns: {missing}. "
        f"Available columns after mapping: {list(df.columns)}"
    )


print(df.columns)

expected = ['cement','sand','gravel','scm','sp','water','vma','fc28']
missing = [c for c in expected if c not in df.columns]
if missing:
    raise RuntimeError(f"Missing expected columns: {missing}. Got: {list(df.columns)}")

for c in expected:
    df[c] = pd.to_numeric(df[c], errors='coerce')

def hash_key(df, seed):
    h = hashlib.sha256()
    h.update(str(df.shape).encode()); h.update(str(seed).encode())
    return h.hexdigest()[:16]

ledger = {
    "run_id": RUN_TS,
    "data_hash": hash_key(df, SEED),
    "hyperparams": {},
    "constraints": {"monotone": True, "conformal": True, "physics_bounds": True}
}
with open(LEDGER_PATH, "w") as f:
    json.dump(ledger, f, indent=2)

(RES_DIR / "ethics_and_license.txt").write_text(
    "Dataset provided by the user; units kg/m^3 & MPa; no PII; used for research only."
)


# --- XGBoost: train on GPU, predict on CPU to avoid device mismatch warnings ---
def _xgb_cpu_infer(model):
    try:
        booster = model.get_booster()
        booster.set_param({'device': 'cpu'})
    except Exception:
        pass
    return model


# ---------------------- Phase 1 — Data Audit & Curation ----------------------
def in_range(v, lo, hi):
    if pd.isna(v): return False
    return lo <= v <= hi

def sanity_flags(r):
    f = []
    for c in expected:
        if pd.isna(r[c]) or r[c] < 0: f.append(f"neg/{c}")
    if not in_range(r['cement'], 250, 550): f.append("range/cement")
    if not in_range(r['water'], 140, 220):  f.append("range/water")
    if not in_range(r['scm'], 0, 250):      f.append("range/scm")
    if not in_range(r['sp'], 0, 12):        f.append("range/sp")
    if not in_range(r['vma'], 0, 10):       f.append("range/vma")
    agg_sum = (r['sand'] + r['gravel']) if not (pd.isna(r['sand']) or pd.isna(r['gravel'])) else np.nan
    if not (not pd.isna(agg_sum) and (1600 <= agg_sum <= 1900)):
        f.append("range/sand+gravel")
    return ";".join(f) if f else ""

audit = []
for i, row in df.iterrows():
    audit.append({**{k: row[k] for k in expected}, "index": i, "flags": sanity_flags(row)})
audit_df = pd.DataFrame(audit)
save_excel(audit_df, f"phase1_audit_{RUN_TS}")

df_nodup = df.drop_duplicates()
# Outliers (IQR over each column; union)
out_mask = pd.Series(False, index=df_nodup.index)
for c in expected:
    x = df_nodup[c].values
    q1, q3 = np.nanpercentile(x, [25, 75])
    iqr = (q3 - q1) + 1e-9
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    out_mask |= ((x < lo) | (x > hi))
df_clean = df_nodup.loc[~out_mask].copy().reset_index(drop=True)

curation = pd.DataFrame({
    "total_rows":[len(df)],
    "duplicates_removed":[len(df) - len(df_nodup)],
    "outliers_flagged":[int(out_mask.sum())],
    "rows_after_cleaning":[len(df_clean)]
})
save_multi_sheets({"audit": audit_df, "curation_summary": curation}, f"phase1_curation_{RUN_TS}")

# ---------------------- Phase 2 — Feature Engineering ----------------------
def compute_features(df_in):
    Z = df_in.copy()
    Z["b"] = Z["cement"] + Z["scm"]
    Z["w_b"] = Z["water"] / (Z["b"] + 1e-9)
    Z["w_p"] = Z["water"] / (Z["b"] + Z["vma"] + 1e-9)
    Z["sp_b"] = Z["sp"] / (Z["b"] + 1e-9)
    Z["vma_b"] = Z["vma"] / (Z["b"] + 1e-9)
    Z["S_A"] = Z["sand"] / (Z["sand"] + Z["gravel"] + 1e-9)
    Z["a_p"] = (Z["sand"] + Z["gravel"]) / (Z["water"] + Z["b"] + Z["sp"] + Z["vma"] + 1e-9)
    denom = (Z["cement"] + Z["scm"] + Z["water"] + Z["sp"] + Z["vma"] + Z["sand"] + Z["gravel"] + 1e-9)
    Z["phi_paste"] = (Z["water"] + Z["b"] + Z["sp"] + Z["vma"]) / denom
    Z["w_b_sq"] = Z["w_b"]**2
    Z["log_b"] = np.log(Z["b"] + 1.0)
    Z["wb_spb"] = Z["w_b"] * Z["sp_b"]
    base = ['cement','scm','water','sand','gravel','sp','vma']
    eng  = ['b','w_b','w_p','sp_b','vma_b','S_A','a_p','phi_paste','w_b_sq','log_b','wb_spb']
    Xcols = base + eng
    return Z[Xcols].copy(), Z['fc28'].copy(), Xcols

X_full, y_full, X_cols = compute_features(df_nodup)
X_clean, y_clean, _     = compute_features(df_clean)

def corr_and_heatmaps(X, stem):
    pear = X.corr(method="pearson")
    spear = X.corr(method="spearman")
    save_multi_sheets({"pearson": pear.reset_index(), "spearman": spear.reset_index()}, stem + "_corrs")

    def heatmap(M, title):
        fig = cm_fig(7, 6); ax = fig.add_subplot(111)
        im = ax.imshow(M.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=90)
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
        ax.set_title(title); fig.colorbar(im, ax=ax)
        # annotate cells
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                val = M.values[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if abs(val) > 0.5 else "black", fontsize=7)
        save_eps(fig, f"{stem}_{title.replace(' ','_').lower()}_heatmap")

    heatmap(pear, f"{stem} Pearson Correlation")
    heatmap(spear, f"{stem} Spearman Correlation")

corr_and_heatmaps(X_full, f"phase2_full_{RUN_TS}")
corr_and_heatmaps(X_clean, f"phase2_clean_{RUN_TS}")

# ---------------------- Phase 3 — Physically-guided modeling ----------------------
def monotone_vector(features):
    v = []
    for f in features:
        if f in ("b","cement"):
            v.append(1)    # monotone +
        elif f in ("w_b","a_p"):
            v.append(-1)   # monotone –
        else:
            v.append(0)    # free
    return v

mono_vec = monotone_vector(X_cols)

def make_splits(y, outer_k=5, inner_k=4):
    N = len(y)
    if N < 60:
        outer = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(np.arange(N)))
        inner = KFold(n_splits=4, shuffle=True, random_state=SEED)
    else:
        q = pd.qcut(y, q=min(10, max(3, N//20)), labels=False, duplicates='drop')
        outer = list(StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=SEED).split(np.zeros(N), q))
        inner = KFold(n_splits=inner_k, shuffle=True, random_state=SEED)
    return outer, inner

outer_splits, inner_cv = make_splits(y_full)

# Baselines
lin   = LinearRegression()
ridge = RidgeCV(alphas=np.logspace(-4,4,41), cv=inner_cv)
lasso = LassoCV(alphas=np.logspace(-4,1,30), cv=inner_cv, random_state=SEED, n_jobs=25)
rf    = RandomForestRegressor(n_estimators=600, min_samples_leaf=2, n_jobs=25, random_state=SEED, bootstrap=True)

# Primary model: HGBR w/ monotone constraints (CPU); optional XGBoost GPU if available
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

def build_hg(mono):
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=None,
        max_iter=500,
        learning_rate=0.06,
        early_stopping=True,
        random_state=SEED,
        monotonic_cst=mono
    )

def build_xgb(mono, use_gpu=None):
    # XGBoost 2.x: 'device' controls GPU/CPU; keep tree_method='hist'
    use_gpu = XGB_AVAILABLE if use_gpu is None else use_gpu
    device = "cuda" if use_gpu else "cpu"
    predictor = "gpu_predictor" if use_gpu else "cpu_predictor"
    s = "(" + ",".join(str(int(m)) for m in mono) + ")"
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        device=device,
        predictor=predictor,
        random_state=SEED,
        n_estimators=800,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        monotone_constraints=s,
        n_jobs=-1,
        verbosity=0,
    )



PRIMARY_IS_XGB = XGB_AVAILABLE

# Inner grid
hg_grid = {"max_depth":[3,4,6], "learning_rate":[0.03,0.06,0.1], "min_samples_leaf":[10,20,40], "max_iter":[400,700,1000]}
xgb_grid = {"max_depth":[4,6], "learning_rate":[0.03,0.06], "n_estimators":[500,800,1200]}

alpha_levels = [0.10, 0.05]
oof = pd.DataFrame(index=np.arange(len(y_full)), columns=["pred_primary","pred_rf","pred_ridge","pred_lasso","pred_lin"], dtype=float)
oof_low = {a: np.full(len(y_full), np.nan) for a in alpha_levels}
oof_high= {a: np.full(len(y_full), np.nan) for a in alpha_levels}

for fold_id, (tr_idx, te_idx) in enumerate(outer_splits):
    X_tr, X_te = X_full.iloc[tr_idx], X_full.iloc[te_idx]
    y_tr, y_te = y_full.iloc[tr_idx], y_full.iloc[te_idx]

    prim = build_xgb(mono_vec, use_gpu=False) if PRIMARY_IS_XGB else build_hg(mono_vec)
    grid = xgb_grid if PRIMARY_IS_XGB else hg_grid

    gscv = GridSearchCV(prim, param_grid=grid, cv=inner_cv, scoring="neg_mean_absolute_error", n_jobs=25, refit=True)
    gscv.fit(X_tr, y_tr)
    best_prim = gscv.best_estimator_
    if PRIMARY_IS_XGB:
        _xgb_cpu_infer(best_prim)

    lin.fit(X_tr, y_tr)
    ridge.fit(X_tr, y_tr)
    lasso.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)

    p_prim  = best_prim.predict(X_te)
    p_lin   = lin.predict(X_te)
    p_ridge = ridge.predict(X_te)
    p_lasso = lasso.predict(X_te)
    p_rf    = rf.predict(X_te)

    oof.loc[te_idx, "pred_primary"] = p_prim
    oof.loc[te_idx, "pred_lin"]     = p_lin
    oof.loc[te_idx, "pred_ridge"]   = p_ridge
    oof.loc[te_idx, "pred_lasso"]   = p_lasso
    oof.loc[te_idx, "pred_rf"]      = p_rf

    # Conformal calibration split
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED)
    mdl_c = gscv.best_estimator_
    mdl_c.fit(X_fit, y_fit)
    cal_pred = mdl_c.predict(X_cal)
    abs_res = np.abs(y_cal.values - cal_pred)
    for a in alpha_levels:
        q = np.quantile(abs_res, 1-a)
        oof_low[a][te_idx]  = p_prim - q
        oof_high[a][te_idx] = p_prim + q

oof_export = pd.DataFrame({
    "y_true": y_full.values,
    "pred_primary": oof["pred_primary"].values,
    "pred_lin":     oof["pred_lin"].values,
    "pred_ridge":   oof["pred_ridge"].values,
    "pred_lasso":   oof["pred_lasso"].values,
    "pred_rf":      oof["pred_rf"].values,
})
for a in alpha_levels:
    oof_export[f"low_{int((1-a)*100)}"]  = oof_low[a]
    oof_export[f"high_{int((1-a)*100)}"] = oof_high[a]
save_excel(oof_export, f"phase3_4_oof_{RUN_TS}")

# Residual plot
fig = cm_fig()
ax = fig.add_subplot(111)
ax.scatter(oof_export["pred_primary"], oof_export["y_true"] - oof_export["pred_primary"], alpha=0.85)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("Predicted fc′ (MPa)"); ax.set_ylabel("Residual (MPa)")
ax.set_title("Residuals vs Predicted (Primary)")
save_eps(fig, f"phase3_{RUN_TS}_residuals")

# ---------------------- Phase 4 — Conformal & Quantile Alternative ----------------------
cover_rows = []
for a in alpha_levels:
    lo = oof_export[f"low_{int((1-a)*100)}"].values
    hi = oof_export[f"high_{int((1-a)*100)}"].values
    cov = np.mean((y_full.values >= lo) & (y_full.values <= hi))
    cover_rows.append({"alpha":a, "nominal": 1-a, "empirical_coverage": float(cov)})
coverage_df = pd.DataFrame(cover_rows)
save_excel(coverage_df, f"phase4_coverage_{RUN_TS}")

fig = cm_fig()
ax = fig.add_subplot(111)
width90 = oof_export["high_90"] - oof_export["low_90"]
ax.scatter(oof_export["pred_primary"], width90, alpha=0.8)
ax.set_xlabel("Predicted fc′ (MPa)"); ax.set_ylabel("Conformal Width (90%) (MPa)")
ax.set_title("Reliability: Predicted vs 90% Width")
save_eps(fig, f"phase4_{RUN_TS}_reliability")

# Quantile GBM (CQR-like alternative)
q05 = GradientBoostingRegressor(loss="quantile", alpha=0.05, random_state=SEED)
q50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, random_state=SEED)
q95 = GradientBoostingRegressor(loss="quantile", alpha=0.95, random_state=SEED)
q05.fit(X_full, y_full); q50.fit(X_full, y_full); q95.fit(X_full, y_full)
cqr_df = pd.DataFrame({"y_true": y_full, "q05": q05.predict(X_full), "q50": q50.predict(X_full), "q95": q95.predict(X_full)})
save_excel(cqr_df, f"phase4_quantiles_{RUN_TS}")

# ---------------------- Phase 5 — Interpretability & Physics Checks ----------------------
primary_all = build_xgb(mono_vec, use_gpu=True) if PRIMARY_IS_XGB else build_hg(mono_vec)
primary_all.fit(X_full, y_full)
if PRIMARY_IS_XGB:
    _xgb_cpu_infer(primary_all)

# Permutation importance
perm = permutation_importance(primary_all, X_full, y_full, n_repeats=10, random_state=SEED, n_jobs=25)
imp_df = pd.DataFrame({"feature": X_cols, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std})
imp_df = imp_df.sort_values("importance_mean", ascending=False)
save_excel(imp_df, f"phase5_importance_{RUN_TS}")

fig = cm_fig(6.8, 5.4)
ax = fig.add_subplot(111)
ax.barh(imp_df["feature"], imp_df["importance_mean"], xerr=imp_df["importance_std"], alpha=0.9)
ax.invert_yaxis()
ax.set_xlabel("Permutation importance (decrease in score)")
ax.set_title("Global Feature Importance")
save_eps(fig, f"phase5_{RUN_TS}_importance")

# ALE (simple 1D)
def ale_1d(model, X, feat, bins=15):
    x = X.copy(); vals = x[feat].values
    edges = np.quantile(vals, np.linspace(0,1,bins+1))
    centers = 0.5*(edges[:-1]+edges[1:])
    effects = []
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        mask = (vals >= lo) & (vals <= hi)
        if mask.sum() < 2:
            effects.append(np.nan); continue
        x_lo = x.copy(); x_hi = x.copy()
        x_lo.loc[mask, feat] = lo
        x_hi.loc[mask, feat] = hi
        e = model.predict(x_hi.loc[mask]) - model.predict(x_lo.loc[mask])
        effects.append(np.mean(e))
    eff = np.array(effects, float)
    ale = np.nancumsum(np.nan_to_num(eff, nan=0.0))
    ale = ale - np.nanmean(ale)
    return centers, ale

for f in ["w_b","b","a_p","sp_b"]:
    try:
        xs, ys = ale_1d(primary_all, X_full, f, bins=15)
        fig = cm_fig()
        ax = fig.add_subplot(111)
        ax.plot(xs, ys, marker="o")
        ax.set_xlabel(f); ax.set_ylabel("ALE (centered)")
        ax.set_title(f"ALE — {f}")
        save_eps(fig, f"phase5_{RUN_TS}_ALE_{f}")
    except Exception:
        pass

# Physics consistency score (dfc/d(w_b) < 0 and dfc/d(b) > 0)
def physics_consistency(model, X, eps=1e-3):
    pred = lambda X_: model.predict(X_)
    Xp, Xm = X.copy(), X.copy()

    # grad wrt w_b
    Xp["w_b"] = X["w_b"] + eps
    Xm["w_b"] = X["w_b"] - eps
    gwb = (pred(Xp) - pred(Xm)) / (2*eps)

    # grad wrt b
    Xp2, Xm2 = X.copy(), X.copy()
    Xp2["b"] = X["b"] + eps
    Xm2["b"] = X["b"] - eps
    gb = (pred(Xp2) - pred(Xm2)) / (2*eps)

    ok = (gwb < 0) & (gb > 0)
    return float(np.mean(ok)), np.vstack([gwb, gb]).T

pc_frac, grads = physics_consistency(primary_all, X_full)
save_excel(pd.DataFrame([{"physics_consistency_fraction": pc_frac}]), f"phase5_physics_consistency_{RUN_TS}")
save_excel(pd.DataFrame({"grad_w_b": grads[:,0], "grad_b": grads[:,1]}), f"phase5_gradients_{RUN_TS}")

# Counterfactual sanity
def counterfactual_examples(model, X, k=5):
    rng = np.random.default_rng(SEED)
    idxs = rng.choice(len(X), size=min(k, len(X)), replace=False)
    rows = []
    for i in idxs:
        x0 = X.iloc[[i]].copy()
        y0 = float(model.predict(x0)[0])
        x1 = x0.copy()
        x1["w_b"] *= 0.98
        x1["b"]   *= 1.02
        y1 = float(model.predict(x1)[0])
        rows.append({"idx": int(i), "y_before": y0, "y_after": y1, "delta": y1 - y0})
    return pd.DataFrame(rows)

cf = counterfactual_examples(primary_all, X_full, k=5)
save_excel(cf, f"phase5_counterfactuals_{RUN_TS}")

# ---------------------- Phase 6 — Optimization (ε-constraint + Pareto) ----------------------
def scc_feasible(mix):
    b = mix["cement"] + mix["scm"]
    w_b = mix["water"] / (b + 1e-9)
    S_A = mix["sand"] / (mix["sand"] + mix["gravel"] + 1e-9)
    phi = (mix["water"] + b + mix["sp"] + mix["vma"]) / (mix["cement"] + mix["scm"] + mix["water"] + mix["sp"] + mix["vma"] + mix["sand"] + mix["gravel"] + 1e-9)
    sp_b = mix["sp"] / (b + 1e-9)
    vma_b = mix["vma"] / (b + 1e-9)
    return (
        0.30 <= w_b <= 0.40 and
        0.36 <= phi <= 0.44 and
        0.48 <= S_A <= 0.58 and
        0.0 <= sp_b <= 12/100 and
        0.0 <= vma_b <= 3/100 and
        all(mix[k] >= 0 for k in ["cement","scm","water","sand","gravel","sp","vma"])
    )

def to_Xrow(mix):
    d = dict(mix)
    d["b"] = d["cement"] + d["scm"]
    d["w_b"] = d["water"] / (d["b"] + 1e-9)
    d["w_p"] = d["water"] / (d["b"] + d["vma"] + 1e-9)
    d["sp_b"] = d["sp"] / (d["b"] + 1e-9)
    d["vma_b"] = d["vma"] / (d["b"] + 1e-9)
    d["S_A"] = d["sand"] / (d["sand"] + d["gravel"] + 1e-9)
    d["a_p"] = (d["sand"] + d["gravel"]) / (d["water"] + d["b"] + d["sp"] + d["vMA"] if "vMA" in d else d["vma"] + 1e-9)
    denom = (d["cement"] + d["scm"] + d["water"] + d["sp"] + d["vma"] + d["sand"] + d["gravel"] + 1e-9)
    d["phi_paste"] = (d["water"] + d["b"] + d["sp"] + d["vma"]) / denom
    d["w_b_sq"] = d["w_b"]**2
    d["log_b"] = np.log(d["b"] + 1.0)
    d["wb_spb"] = d["w_b"] * d["sp_b"]
    # Ensure all X_cols present
    return pd.DataFrame([{k: d.get(k, np.nan) for k in X_cols}])

# current mix: median row
mid = int(np.median(np.arange(len(df_nodup))))
cur = {k: float(df_nodup.iloc[mid][k]) for k in ["cement","scm","water","sand","gravel","sp","vma"]}
fc_target = float(np.nanpercentile(y_full, 90))

# Conformal width proxy for safety
width90 = (oof_export["high_90"] - oof_export["low_90"]).values
w_proxy = float(np.nanmedian(width90)) if np.isfinite(width90).any() else 0.0

def pred_and_lower(mix):
    yhat = float(primary_all.predict(to_Xrow(mix))[0])
    lower = yhat - 0.5*w_proxy
    return yhat, lower

# bounds = ±20% around current (with some caps)
bounds = {
    "cement": (max(0, cur["cement"]*0.8), cur["cement"]*1.2),
    "scm":    (max(0, cur["scm"]*0.8),    cur["scm"]*1.2 + 50),
    "water":  (max(0, cur["water"]*0.8),  cur["water"]*1.2),
    "sand":   (max(0, cur["sand"]*0.8),   cur["sand"]*1.2),
    "gravel": (max(0, cur["gravel"]*0.8), cur["gravel"]*1.2),
    "sp":     (max(0, cur["sp"]*0.5),     max(12.0, cur["sp"]*1.5)),
    "vma":    (max(0, cur["vma"]*0.5),    max(10.0, cur["vma"]*1.5)),
}
order = ["cement","scm","water","sand","gravel","sp","vma"]
x0 = np.array([cur[k] for k in order], float)
bnds = [bounds[k] for k in order]

def L1(x): return float(np.sum(np.abs(x - x0)))

def penalty(x, rho=1e6):
    m = {k: float(v) for k, v in zip(order, x)}
    ok = scc_feasible(m)
    yhat, lower = pred_and_lower(m)
    pen = 0.0
    if not ok: pen += 1.0
    if lower < fc_target: pen += (fc_target - lower) / max(1.0, abs(fc_target))
    return L1(x) + rho*pen

res = minimize(penalty, x0, method="SLSQP", bounds=bnds, options={"maxiter": 500, "ftol": 1e-6})
x_opt = res.x
opt = {k: float(v) for k, v in zip(order, x_opt)}
yhat_opt, lower_opt = pred_and_lower(opt)

opt_rows = pd.DataFrame([{"var": k, "current": cur[k], "optimized": opt[k], "delta": opt[k]-cur[k]} for k in order])
opt_summary = pd.DataFrame([{
    "fc_target": fc_target, "yhat_opt": yhat_opt, "lower90_opt": lower_opt,
    "feasible": scc_feasible(opt), "success": bool(res.success)
}])
save_multi_sheets({"mix_changes": opt_rows, "summary": opt_summary}, f"phase6_optimize_eps_{RUN_TS}")

# Pareto via scalarization sweep
prices = {"cement":7.0,"scm":4.0,"water":0.2,"sand":0.5,"gravel":0.5,"sp":15.0,"vma":12.0}
def cost(mix): return sum(prices[k]*mix[k] for k in order)
def l1chg(mix): return float(np.sum(np.abs(np.array([mix[k] for k in order]) - x0)))

cands = []
rng = np.random.default_rng(SEED)
for lam in np.linspace(0,1,12):
    best, best_val = None, 1e18
    for _ in range(200):
        xs = np.array([rng.uniform(*bounds[k]) for k in order], float)
        def scalar(x):
            m = {k: float(v) for k, v in zip(order, x)}
            if not scc_feasible(m): return 1e12
            yhat, lower = pred_and_lower(m)
            if lower < fc_target: return 1e12
            return lam*cost(m) + (1-lam)*l1chg(m)
        r = minimize(scalar, xs, method="SLSQP", bounds=bnds, options={"maxiter": 200, "ftol":1e-6})
        if r.success and r.fun < best_val:
            best, best_val = r.x, r.fun
    if best is not None:
        m = {k: float(v) for k, v in zip(order, best)}
        yhat, lower = pred_and_lower(m)
        cands.append({**m, "yhat": yhat, "lower90": lower, "cost": cost(m), "l1change": l1chg(m)})

pareto_df = pd.DataFrame(cands)

def nondominated(df):
    if len(df)==0: return df
    idx = []
    V = df[["cost","l1change","yhat"]].values
    for i in range(len(V)):
        v = V[i]; dom=False
        for j in range(len(V)):
            if i==j: continue
            w = V[j]
            if (w[0]<=v[0]) and (w[1]<=v[1]) and (w[2]>=v[2]) and ((w[0]<v[0]) or (w[1]<v[1]) or (w[2]>v[2])):
                dom=True; break
        if not dom: idx.append(i)
    return df.iloc[idx].copy()

nd = nondominated(pareto_df)
save_multi_sheets({"candidates": pareto_df, "pareto": nd}, f"phase6_pareto_{RUN_TS}")

if len(nd)>0:
    fig = cm_fig()
    ax = fig.add_subplot(111)
    ax.scatter(pareto_df["cost"], pareto_df["l1change"], alpha=0.7, label="feasible")
    ax.scatter(nd["cost"], nd["l1change"], marker="D", label="Pareto")
    ax.set_xlabel("Cost (a.u.)"); ax.set_ylabel("L1 change (kg/m³)"); ax.legend()
    ax.set_title("Pareto: Cost vs L1 change")
    save_eps(fig, f"phase6_{RUN_TS}_pareto_cost_l1")

    fig = cm_fig()
    ax = fig.add_subplot(111)
    ax.scatter(pareto_df["cost"], pareto_df["yhat"], alpha=0.7, label="feasible")
    ax.scatter(nd["cost"], nd["yhat"], marker="D", label="Pareto")
    ax.set_xlabel("Cost (a.u.)"); ax.set_ylabel("Predicted fc′ (MPa)"); ax.legend()
    ax.set_title("Pareto: Cost vs Strength")
    save_eps(fig, f"phase6_{RUN_TS}_pareto_cost_strength")

# ---------------------- Phase 7 — Validation, CIs, Ablations ----------------------
def bootstrap_ci(values, stat_fn, B=800, alpha=0.05):
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(values))
    S = []
    for _ in range(B):
        s = rng.choice(idx, size=len(idx), replace=True)
        S.append(stat_fn(values[s]))
    return float(np.quantile(S, alpha/2)), float(np.quantile(S, 1-alpha/2))

true = y_full.values
metrics_rows = []
for name in ["pred_primary","pred_rf","pred_ridge","pred_lasso","pred_lin"]:
    pred = oof_export[name].values.astype(float)
    rm = rmse(true, pred)
    ma = mean_absolute_error(true, pred)
    try: r2 = r2_score(true, pred)
    except: r2 = np.nan
    rm_lo, rm_hi = bootstrap_ci((true-pred)**2, lambda v: np.sqrt(np.mean(v)))
    ma_lo, ma_hi = bootstrap_ci(np.abs(true-pred), np.mean)
    # simple boot for R2 by resampling indices
    r2_lo, r2_hi = bootstrap_ci(np.arange(len(true)), lambda idx: r2_score(true[idx], pred[idx]) if len(np.unique(true[idx]))>1 else np.nan)
    metrics_rows.append({
        "model": name,
        "RMSE": rm, "RMSE_ci_lo": rm_lo, "RMSE_ci_hi": rm_hi,
        "MAE": ma, "MAE_ci_lo": ma_lo, "MAE_ci_hi": ma_hi,
        "R2": r2, "R2_ci_lo": r2_lo, "R2_ci_hi": r2_hi
    })
metrics_df = pd.DataFrame(metrics_rows)
save_excel(metrics_df, f"phase7_metrics_{RUN_TS}")

# Learning curve (primary)
sizes, train_scores, test_scores = learning_curve(primary_all, X_full, y_full, cv=5,
                                                  scoring="neg_mean_absolute_error",
                                                  n_jobs=25, train_sizes=np.linspace(0.2,1.0,5))
fig = cm_fig()
ax = fig.add_subplot(111)
ax.plot(sizes, -train_scores.mean(0), marker="o", label="Train MAE")
ax.plot(sizes, -test_scores.mean(0), marker="s", label="CV MAE")
ax.set_xlabel("Training size"); ax.set_ylabel("MAE"); ax.legend()
ax.set_title("Learning Curve — Primary")
save_eps(fig, f"phase7_{RUN_TS}_learning_curve")

# Ablations
# A) Remove monotone constraints
alt = (HistGradientBoostingRegressor(loss="squared_error",
                                     max_iter=primary_all.get_params().get("max_iter",500),
                                     learning_rate=primary_all.get_params().get("learning_rate",0.06),
                                     random_state=SEED, monotonic_cst=None)
       if not PRIMARY_IS_XGB else
       build_xgb([0]*len(mono_vec)))
alt.fit(X_full, y_full)
if PRIMARY_IS_XGB:
    _xgb_cpu_infer(alt)
abl_A = pd.DataFrame([{"ablation":"no_monotone", **{
    "RMSE": rmse(y_full, alt.predict(X_full)),
    "MAE": mean_absolute_error(y_full, alt.predict(X_full)),
    "R2":  r2_score(y_full, alt.predict(X_full)) if len(np.unique(y_full))>1 else np.nan
}}])

# B) No conformal: naive ~90% normal assumption
resid = y_full - primary_all.predict(X_full)
sigma = float(np.std(resid))
lo_nc = primary_all.predict(X_full) - 1.64*sigma
hi_nc = primary_all.predict(X_full) + 1.64*sigma
cov_nc = np.mean((y_full.values >= lo_nc) & (y_full.values <= hi_nc))
abl_B = pd.DataFrame([{"ablation":"no_conformal", "empirical_coverage_approx90": float(cov_nc)}])

# C) Remove engineered ratios: base features only
base_cols = ['cement','scm','water','sand','gravel','sp','vma']
prim_base = HistGradientBoostingRegressor(loss="squared_error", random_state=SEED, monotonic_cst=[0]*len(base_cols)) \
            if not PRIMARY_IS_XGB else build_xgb([0]*len(base_cols))
prim_base.fit(df_nodup[base_cols], y_full)
if PRIMARY_IS_XGB:
    _xgb_cpu_infer(prim_base)
pred_base = prim_base.predict(df_nodup[base_cols])
abl_C = pd.DataFrame([{"ablation":"no_engineered_ratios",
                       "RMSE": rmse(y_full, pred_base),
                       "MAE": mean_absolute_error(y_full, pred_base),
                       "R2":  r2_score(y_full, pred_base) if len(np.unique(y_full))>1 else np.nan}])

save_multi_sheets({"A_no_monotone": abl_A, "B_no_conformal": abl_B, "C_no_engineered": abl_C}, f"phase7_ablations_{RUN_TS}")

# Wilcoxon (primary vs RF) on absolute OOF errors
try:
    e1 = np.abs(oof_export["y_true"] - oof_export["pred_primary"]).values
    e2 = np.abs(oof_export["y_true"] - oof_export["pred_rf"]).values
    W, p = stats.wilcoxon(e1, e2, zero_method="wilcox", correction=True)
    test_df = pd.DataFrame([{"test":"Wilcoxon (primary vs RF)", "W": float(W), "p_value": float(p)}])
except Exception as e:
    test_df = pd.DataFrame([{"test":"Wilcoxon (primary vs RF)", "error": str(e)}])
save_excel(test_df, f"phase7_significance_{RUN_TS}")

# Sensitivity: outliers removed
if len(df_clean) >= 2:
    Xc, yc, _ = compute_features(df_clean)
    prim_c = build_hg(mono_vec) if not PRIMARY_IS_XGB else build_xgb(mono_vec)
    prim_c.fit(Xc, yc)
    if PRIMARY_IS_XGB:
        _xgb_cpu_infer(prim_c)

    predc = prim_c.predict(Xc)
    sens = pd.DataFrame([{"RMSE": rmse(yc, predc), "MAE": mean_absolute_error(yc, predc),
                          "R2": r2_score(yc, predc) if len(np.unique(yc))>1 else np.nan}])
    save_excel(sens, f"phase7_sensitivity_outliers_removed_{RUN_TS}")

# ---------------------- Index of artifacts ----------------------
index_df = pd.DataFrame({
    "artifact": [
        "Manifest", "Ledger",
        "Phase1 Audit", "Phase1 Curation",
        "Phase2 Correlations (full/clean)",
        "Phase3-4 OOF preds + intervals",
        "Phase4 Coverage", "Phase4 Quantile (CQR-alt)",
        "Phase5 Importance", "Phase5 ALE (eps)", "Phase5 Physics consistency",
        "Phase6 Optimize ε-constraint", "Phase6 Pareto",
        "Phase7 Metrics", "Phase7 Learning curve", "Phase7 Ablations", "Phase7 Significance", "Phase7 Sensitivity"
    ],
    "path": [
        str(MANIFEST_PATH), str(LEDGER_PATH),
        str(TAB_DIR / f"phase1_audit_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase1_curation_{RUN_TS}.xlsx"),
        f"{TAB_DIR}/phase2_full_{RUN_TS}_corrs.xlsx ; {TAB_DIR}/phase2_clean_{RUN_TS}_corrs.xlsx",
        str(TAB_DIR / f"phase3_4_oof_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase4_coverage_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase4_quantiles_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase5_importance_{RUN_TS}.xlsx"),
        f"{FIG_DIR}/phase5_{RUN_TS}_ALE_*.eps",
        str(TAB_DIR / f"phase5_physics_consistency_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase6_optimize_eps_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase6_pareto_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase7_metrics_{RUN_TS}.xlsx"),
        str(FIG_DIR / f"phase7_{RUN_TS}_learning_curve.eps"),
        str(TAB_DIR / f"phase7_ablations_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase7_significance_{RUN_TS}.xlsx"),
        str(TAB_DIR / f"phase7_sensitivity_outliers_removed_{RUN_TS}.xlsx") if (TAB_DIR / f"phase7_sensitivity_outliers_removed_{RUN_TS}.xlsx").exists() else "n/a",
    ]
})
save_excel(index_df, f"INDEX_{RUN_TS}")

print(f"[EcoSCC] DONE. Artifacts under: {RES_DIR}")
