# %% [markdown]
# # Predicting Earthquake Building Damage Using Artificial Neural Networks
# **Course project — progress version (Week 11)**
#
# Task: 3-class classification of `damage_grade` (1 = low, 2 = medium, 3 = near-complete destruction)
# for buildings affected by the 2015 Gorkha (Nepal) earthquake.
#
# Models compared on the **same stratified 70/15/15 split**:
# - **LR**  – multinomial Logistic Regression (linear reference)
# - **RF**  – Random Forest (main conventional ML baseline)
# - **ANN-1** – MLP on one-hot encoded inputs (sparse input layer)
# - **ANN-2** – MLP with learned embeddings for the three geographic levels, BatchNorm + Dropout
# - **ANN-2w** – ANN-2 trained with class weights (imbalance ablation)
#
# All encoders/scalers are fitted on the training split only (no leakage).
# Data: DrivenData "Richter's Predictor: Modeling Earthquake Damage" — `train_values.csv`, `train_labels.csv`
# placed in `./data/`. Only the labelled training file is used.

# %%
import os, json, time, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import keras
from keras import layers

SEED = 42
random.seed(SEED); np.random.seed(SEED); keras.utils.set_random_seed(SEED)

DATA_DIR, FIG_DIR, RES_DIR = "data", "figures", "results"
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

# Training settings (documented for reproducibility)
BATCH_SIZE = 1024
MAX_EPOCHS = 40
PATIENCE = 5
LR_ADAM = 1e-3

# %% [markdown]
# ## 1. Load data and explore

# %%
values = pd.read_csv(f"{DATA_DIR}/train_values.csv")
labels = pd.read_csv(f"{DATA_DIR}/train_labels.csv")
df = values.merge(labels, on="building_id")
if os.environ.get("SMOKE"):                     # quick pipeline test only
    df = df.sample(20000, random_state=SEED); MAX_EPOCHS = 2
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print(df["damage_grade"].value_counts().sort_index())

GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
CAT = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
BIN = [c for c in df.columns if c.startswith("has_")]
NUM = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families"]
print(f"{len(CAT)} categorical, {len(BIN)} binary, {len(NUM)} numeric, {len(GEO)} geographic features")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
df["damage_grade"].value_counts().sort_index().plot.bar(ax=ax[0], color=["#4C9F70", "#E0A030", "#C8453B"])
ax[0].set_title("Target distribution (damage_grade)"); ax[0].set_xlabel("grade"); ax[0].set_ylabel("buildings")
ax[1].hist(df["age"], bins=60, color="#5577AA"); ax[1].set_yscale("log")
ax[1].set_title("Building age (log count) – note the 995 spike"); ax[1].set_xlabel("age (years)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_eda.png", dpi=130); plt.close()
print("Buildings with age == 995:", int((df.age == 995).sum()))

# %% [markdown]
# ## 2. Train / validation / test split (stratified 70 / 15 / 15)

# %%
y_all = df["damage_grade"].values - 1          # classes 0,1,2
X_all = df.drop(columns=["building_id", "damage_grade"])
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_all, y_all, test_size=0.30, stratify=y_all, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
for n, yy in [("train", y_tr), ("val", y_va), ("test", y_te)]:
    print(f"{n:5s} n={len(yy):6d}  class share={np.round(np.bincount(yy)/len(yy), 3)}")

# %% [markdown]
# ## 3. Preprocessing (fitted on the training split only)
# - `age == 995` looks like a placeholder value → binary flag `age_995`, and age capped at the 99th training percentile.
# - Numeric features: `log1p` then StandardScaler.
# - Categorical (8 obfuscated features): one-hot.
# - Geographic IDs: one-hot for LR and ANN-1, integer codes for RF, learned embeddings for ANN-2.
#   Levels not seen in training map to an "unknown" bucket.

# %%
AGE_CAP = float(np.percentile(X_tr.loc[X_tr.age != 995, "age"], 99))

def numeric_block(X):
    N = X[NUM].astype(float).copy()
    N["age"] = N["age"].where(X["age"] != 995, np.nan).clip(upper=AGE_CAP)
    N["age"] = N["age"].fillna(AGE_CAP)
    N = np.log1p(N)
    N["age_995"] = (X["age"] == 995).astype(float)
    return N

scaler = StandardScaler().fit(numeric_block(X_tr))
cat_ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(X_tr[CAT])
geo_ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(X_tr[GEO])

def base_dense(X):
    """Numeric (scaled) + binary flags + one-hot categoricals -> dense float32 (no geo)."""
    return np.hstack([scaler.transform(numeric_block(X)),
                      X[BIN].values.astype(np.float32),
                      cat_ohe.transform(X[CAT]).toarray()]).astype(np.float32)

B_tr, B_va, B_te = base_dense(X_tr), base_dense(X_va), base_dense(X_te)

# Sparse one-hot design matrix (LR, ANN-1)
def onehot_sparse(X, B):
    return sp.hstack([sp.csr_matrix(B), geo_ohe.transform(X[GEO])]).tocsr().astype(np.float32)
S_tr, S_va, S_te = onehot_sparse(X_tr, B_tr), onehot_sparse(X_va, B_va), onehot_sparse(X_te, B_te)

# Tree input (RF): base features + raw geo IDs as integers
T_tr, T_va, T_te = [np.hstack([B, X[GEO].values]) for B, X in [(B_tr, X_tr), (B_va, X_va), (B_te, X_te)]]

# Embedding indices (ANN-2): 0 = unknown, 1..K = levels seen in training
geo_vocab = {g: {v: i + 1 for i, v in enumerate(sorted(X_tr[g].unique()))} for g in GEO}
def geo_idx(X):
    return [X[g].map(geo_vocab[g]).fillna(0).astype(np.int32).values for g in GEO]
G_tr, G_va, G_te = geo_idx(X_tr), geo_idx(X_va), geo_idx(X_te)

print("Base dense features:", B_tr.shape[1])
print("One-hot sparse features:", S_tr.shape[1])
print("Geo vocab sizes (train):", {g: len(v) for g, v in geo_vocab.items()})
print("Val/test buildings with unseen geo_level_3:", int((G_va[2] == 0).sum()), int((G_te[2] == 0).sum()))

# %% [markdown]
# ## 4. Evaluation helper

# %%
RESULTS, PREDS = {}, {}
def evaluate(name, p_va, p_te, train_time):
    r = {"val_micro_f1": f1_score(y_va, p_va, average="micro"),
         "val_macro_f1": f1_score(y_va, p_va, average="macro"),
         "test_micro_f1": f1_score(y_te, p_te, average="micro"),
         "test_macro_f1": f1_score(y_te, p_te, average="macro"),
         "test_accuracy": accuracy_score(y_te, p_te),
         "train_time_s": round(train_time, 1)}
    per = f1_score(y_te, p_te, average=None)
    for k in range(3): r[f"test_f1_grade{k+1}"] = per[k]
    RESULTS[name], PREDS[name] = r, p_te
    print(f"{name}: val micro-F1={r['val_micro_f1']:.4f} | test micro-F1={r['test_micro_f1']:.4f} "
          f"macro-F1={r['test_macro_f1']:.4f} | time {train_time:.0f}s")
    return r

# %% [markdown]
# ## 5. Conventional ML models
# ### 5a. Multinomial Logistic Regression (linear reference)

# %%
t = time.time()
lr = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
lr.fit(S_tr, y_tr)
evaluate("LogReg", lr.predict(S_va), lr.predict(S_te), time.time() - t)

# %% [markdown]
# ### 5b. Random Forest (main conventional baseline)

# %%
t = time.time()
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                            n_jobs=-1, random_state=SEED)
rf.fit(T_tr, y_tr)
evaluate("RandomForest", rf.predict(T_va), rf.predict(T_te), time.time() - t)

feat_names = (list(numeric_block(X_tr.head()).columns) + BIN +
              list(cat_ohe.get_feature_names_out(CAT)) + GEO)
imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)
imp[::-1].plot.barh(figsize=(7, 5), color="#5577AA"); plt.title("Random Forest – top 15 feature importances")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_rf_importance.png", dpi=130); plt.close()
print(imp.round(4))

# %% [markdown]
# ## 6. ANN-1: MLP on one-hot encoded inputs
# Input: sparse one-hot vector (numeric + binary + categorical + all three geo levels).
# Architecture: Dense(128, ReLU) → Dense(64, ReLU) → Dense(3, softmax).
# Loss: sparse categorical cross-entropy; Adam (lr=1e-3); batch 1024; early stopping on val loss (patience 5).

# %%
def callbacks():
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]

def build_ann1(n_in):
    inp = keras.Input((n_in,), sparse=True, name="onehot_input")
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = keras.Model(inp, out, name="ANN1_onehot_MLP")
    m.compile(optimizer=keras.optimizers.Adam(LR_ADAM), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

keras.utils.set_random_seed(SEED)
ann1 = build_ann1(S_tr.shape[1]); ann1.summary()
t = time.time()
h1 = ann1.fit(S_tr, y_tr, validation_data=(S_va, y_va), epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
              callbacks=callbacks(), verbose=2)
evaluate("ANN-1", ann1.predict(S_va, verbose=0).argmax(1), ann1.predict(S_te, verbose=0).argmax(1), time.time() - t)
RESULTS["ANN-1"]["epochs"] = len(h1.history["loss"]); RESULTS["ANN-1"]["params"] = ann1.count_params()

# %% [markdown]
# ## 7. ANN-2: MLP with learned geographic embeddings
# Geo IDs → Embedding layers (level 1: 4-d, level 2: 16-d, level 3: 32-d), concatenated with the dense
# base features. Architecture: [256 → 128 → 64] each Dense → BatchNorm → ReLU → Dropout(0.3), softmax output.
# Same loss, optimizer, batch size and early stopping as ANN-1.

# %%
EMB_DIMS = {"geo_level_1_id": 4, "geo_level_2_id": 16, "geo_level_3_id": 32}

def build_ann2(n_base):
    base_in = keras.Input((n_base,), name="base_features")
    geo_in, embs = [], []
    for g in GEO:
        i = keras.Input((1,), dtype="int32", name=g)
        e = layers.Embedding(len(geo_vocab[g]) + 1, EMB_DIMS[g], name=f"emb_{g}")(i)
        geo_in.append(i); embs.append(layers.Flatten()(e))
    x = layers.Concatenate()([base_in] + embs)
    for units in (256, 128, 64):
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.3)(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = keras.Model([base_in] + geo_in, out, name="ANN2_embedding_MLP")
    m.compile(optimizer=keras.optimizers.Adam(LR_ADAM), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

ann2_in = lambda B, G: {"base_features": B, **{g: G[k] for k, g in enumerate(GEO)}}
In_tr, In_va, In_te = ann2_in(B_tr, G_tr), ann2_in(B_va, G_va), ann2_in(B_te, G_te)

keras.utils.set_random_seed(SEED)
ann2 = build_ann2(B_tr.shape[1]); ann2.summary()
t = time.time()
h2 = ann2.fit(In_tr, y_tr, validation_data=(In_va, y_va), epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
              callbacks=callbacks(), verbose=2)
evaluate("ANN-2", ann2.predict(In_va, verbose=0).argmax(1), ann2.predict(In_te, verbose=0).argmax(1), time.time() - t)
RESULTS["ANN-2"]["epochs"] = len(h2.history["loss"]); RESULTS["ANN-2"]["params"] = ann2.count_params()

# %% [markdown]
# ### 7b. Ablation: ANN-2 with class weights (imbalance handling)
# Same architecture; loss weighted by inverse class frequency computed on the training split.

# %%
cw = compute_class_weight("balanced", classes=np.arange(3), y=y_tr)
CLASS_WEIGHT = {k: float(w) for k, w in enumerate(cw)}
print("Class weights:", {k: round(v, 3) for k, v in CLASS_WEIGHT.items()})
keras.utils.set_random_seed(SEED)
ann2w = build_ann2(B_tr.shape[1])
t = time.time()
h2w = ann2w.fit(In_tr, y_tr, validation_data=(In_va, y_va), epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
                class_weight=CLASS_WEIGHT, callbacks=callbacks(), verbose=2)
evaluate("ANN-2 (class-weighted)", ann2w.predict(In_va, verbose=0).argmax(1),
         ann2w.predict(In_te, verbose=0).argmax(1), time.time() - t)
RESULTS["ANN-2 (class-weighted)"]["epochs"] = len(h2w.history["loss"])

# %% [markdown]
# ## 8. Results: comparison table, learning curves, confusion matrices

# %%
res = pd.DataFrame(RESULTS).T
res.to_csv(f"{RES_DIR}/results.csv")
print(res[["val_micro_f1", "test_micro_f1", "test_macro_f1", "test_f1_grade1", "test_f1_grade2",
           "test_f1_grade3", "train_time_s"]].round(4).to_string())

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a, (n, h) in zip(ax, [("ANN-1", h1), ("ANN-2", h2), ("ANN-2 (class-weighted)", h2w)]):
    a.plot(h.history["loss"], label="train"); a.plot(h.history["val_loss"], label="validation")
    a.set_title(f"{n} – loss"); a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_learning_curves.png", dpi=130); plt.close()

names = list(PREDS)
fig, ax = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4))
for a, n in zip(ax, names):
    cm = confusion_matrix(y_te, PREDS[n], normalize="true")
    a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
    a.set_xticks(range(3), [1, 2, 3]); a.set_yticks(range(3), [1, 2, 3])
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(n, fontsize=10)
plt.suptitle("Test confusion matrices (row-normalised = recall per true grade)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_confusion_matrices.png", dpi=130); plt.close()

x = np.arange(len(res)); w = 0.38
plt.figure(figsize=(9, 3.8))
plt.bar(x - w/2, res["test_micro_f1"], w, label="micro-F1"); plt.bar(x + w/2, res["test_macro_f1"], w, label="macro-F1")
plt.xticks(x, res.index, rotation=15); plt.ylim(0.4, 0.8); plt.ylabel("score (test set)"); plt.legend()
plt.title("Model comparison on the held-out test set")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/05_model_comparison.png", dpi=130); plt.close()

for n in names:
    print(f"\n=== {n} (test) ===")
    print(classification_report(y_te, PREDS[n], target_names=["grade 1", "grade 2", "grade 3"], digits=3))

# %% [markdown]
# ## 9. First look at failure cases
# Where does the best ANN make mistakes? (a) error rate by `geo_level_1_id` region, (b) error on buildings whose
# geo_level_3 was unseen in training.

# %%
best_ann = max(["ANN-1", "ANN-2"], key=lambda n: RESULTS[n]["test_micro_f1"])
err = pd.DataFrame({"region": X_te["geo_level_1_id"].values, "wrong": PREDS[best_ann] != y_te})
by_region = err.groupby("region")["wrong"].agg(["mean", "size"]).sort_values("mean", ascending=False)
by_region.to_csv(f"{RES_DIR}/error_by_region_{best_ann}.csv")
print(f"{best_ann}: error rate by geo_level_1 region (top 5 worst, regions with >=500 test buildings)")
print(by_region[by_region["size"] >= 500].head(5).round(3))
unseen = G_te[2] == 0
if unseen.any():
    print(f"Error on unseen geo_level_3 ({unseen.sum()} bldgs): {err.wrong[unseen].mean():.3f} "
          f"vs seen: {err.wrong[~unseen].mean():.3f}")

with open(f"{RES_DIR}/results.json", "w") as f:
    json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in RESULTS.items()}, f, indent=2)
print("Saved results to", RES_DIR, "and figures to", FIG_DIR)
