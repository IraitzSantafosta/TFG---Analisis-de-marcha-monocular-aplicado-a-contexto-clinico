"""
grid_search_bilstm.py
======================
Busqueda completa de hiperparametros del BiLSTM con LOPO-CV.

Hiperparametros explorados:
  - HIDDEN:  [16, 32, 64, 128]
  - VENTANA: [7, 11, 15, 21]
  - LR:      [1e-3, 5e-4, 1e-4]
  - DROPOUT: [0.3, 0.5, 0.7]

Total: 4 x 4 x 3 x 3 = 144 combinaciones x 46 folds = 6.624 entrenamientos

Mejor combinacion encontrada: H=128, V=11, LR=5e-4, D=0.3 (90.8%).

Genera:
  resultados/grid_search_resultados.csv
  resultados/grid_search_heatmaps.png

USO:
  python grid_search_bilstm.py
  python grid_search_bilstm.py --resume   # retomar desde checkpoint
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import argparse, warnings, time, json
warnings.filterwarnings("ignore")

try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import Adam
except ImportError:
    print("[ERROR] pip install torch")
    exit(1)

# ── Config (rutas relativas al script) ─────────────────────────────────────
BASE       = Path(__file__).resolve().parent
FEAT_DIR   = BASE / "features"
LABEL_DIR  = BASE / "etiquetas"
RESULT_DIR = BASE / "resultados"
RESULT_DIR.mkdir(exist_ok=True)

OUT_CSV    = RESULT_DIR / "grid_search_resultados.csv"
CHECKPOINT = RESULT_DIR / "grid_search_checkpoint.json"

FEATURES = [
    "pelvis_y","pelvis_z","pelvis_x",
    "ankle_r_y","ankle_l_y",
    "ankle_vel_r","ankle_vel_l",
    "knee_angle_r","knee_angle_l",
    "torso_angle","pelvis_vel"
]
N_CLASES     = 5
PASO_TRAIN   = 3
EPOCHS       = 100
BATCH_SIZE   = 16
WD           = 1e-4
VAL_SPLIT    = 0.20
PATIENCE     = 5
LABEL_SMOOTH = 0.05
EXCLUIR      = {"1993372_pre_anonimizado"}
FASES        = {0:"Sentado",1:"Levantandose",2:"Caminando",3:"Girando",4:"Sentandose"}

# ── GRID ────────────────────────────────────────────────────────────────────
GRID_HIDDEN  = [16, 32, 64, 128]
GRID_VENTANA = [7, 11, 15, 21]
GRID_LR      = [1e-3, 5e-4, 1e-4]
GRID_DROPOUT = [0.3, 0.5, 0.7]

NEG_INF = -1e9
LOG_TRANS = np.array([
    [  0,   0, NEG_INF, NEG_INF, NEG_INF],
    [NEG_INF, 0,   0, NEG_INF, NEG_INF],
    [NEG_INF, NEG_INF, 0,   0,   0],
    [NEG_INF, NEG_INF, 0,   0, NEG_INF],
    [NEG_INF, NEG_INF, NEG_INF, NEG_INF, 0],
], dtype=np.float64)


class BiLSTM(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(len(FEATURES), hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden*2, N_CLASES)
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(self.drop(o[:, o.shape[1]//2, :]))

class DS(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


def cargar_video(nombre):
    fp = FEAT_DIR  / f"{nombre}_features.csv"
    lp = LABEL_DIR / f"{nombre}_labels.csv"
    if not fp.exists() or not lp.exists(): return None, None
    df = pd.read_csv(fp).merge(pd.read_csv(lp), on="frame", how="inner")
    return df[FEATURES].values.astype(np.float32), df["fase"].values.astype(np.int64)

def normalizar(Xlist, Xtest):
    todas = np.concatenate(Xlist, axis=0)
    mu, std = todas.mean(0), todas.std(0) + 1e-8
    return [(x-mu)/std for x in Xlist], (Xtest-mu)/std

def hacer_ventanas(X, y, ventana):
    Xs, ys, c = [], [], ventana // 2
    for i in range(0, len(X) - ventana + 1, PASO_TRAIN):
        Xs.append(X[i:i+ventana]); ys.append(y[i+c])
    return (np.array(Xs), np.array(ys)) if Xs else (np.empty((0,ventana,len(FEATURES))), np.array([]))

def calcular_proporciones(y_list):
    props = []
    for y in y_list:
        if len(y) == 0: continue
        props.append(np.array([np.sum(y == c) / len(y) for c in range(N_CLASES)]))
    return np.mean(props, axis=0) if props else np.ones(N_CLASES) / N_CLASES

def viterbi(log_probs):
    T, n = log_probs.shape
    score = np.full((T, n), NEG_INF); bp = np.zeros((T, n), dtype=int)
    score[0] = log_probs[0]
    for t in range(1, T):
        for j in range(n):
            s = score[t-1] + LOG_TRANS[:, j]
            score[t, j] = s.max() + log_probs[t, j]; bp[t, j] = s.argmax()
    path = [int(score[-1].argmax())]
    for t in range(T-1, 0, -1): path.append(bp[t, path[-1]])
    return np.array(path[::-1])

def prob_por_frame(model, X_norm, ventana, device):
    model.eval()
    T, pad = len(X_norm), ventana // 2
    Xp = np.concatenate([np.tile(X_norm[0],(pad,1)), X_norm, np.tile(X_norm[-1],(pad,1))])
    probs, batch = [], []
    for i in range(T):
        batch.append(Xp[i:i+ventana])
        if len(batch) == 64 or i == T-1:
            Xt = torch.tensor(np.array(batch), dtype=torch.float32).to(device)
            with torch.no_grad(): p = torch.softmax(model(Xt), dim=1).cpu().numpy()
            probs.append(p); batch = []
    return np.concatenate(probs, axis=0)


def entrenar_fold(X_train_list, y_train_list, X_test, y_test,
                  hidden, ventana, lr, dropout):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_norm, X_test_norm = normalizar(X_train_list, X_test)
    proporciones = calcular_proporciones(y_train_list)
    log_prior = np.log(proporciones + 1e-9)

    n_vids = len(X_train_norm)
    n_val = max(1, int(n_vids * VAL_SPLIT))
    perm = np.random.permutation(n_vids)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xw_tr, yw_tr = [], []
    for i in tr_idx:
        Xw, yw = hacer_ventanas(X_train_norm[i], y_train_list[i], ventana)
        if len(Xw): Xw_tr.append(Xw); yw_tr.append(yw)
    if not Xw_tr: return 0.0
    Xw_tr = np.concatenate(Xw_tr); yw_tr = np.concatenate(yw_tr)

    Xw_val, yw_val = [], []
    for i in val_idx:
        Xw, yw = hacer_ventanas(X_train_norm[i], y_train_list[i], ventana)
        if len(Xw): Xw_val.append(Xw); yw_val.append(yw)
    if not Xw_val: return 0.0
    Xw_val = np.concatenate(Xw_val); yw_val = np.concatenate(yw_val)

    tr_dl  = DataLoader(DS(Xw_tr, yw_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(DS(Xw_val, yw_val), batch_size=BATCH_SIZE)

    pesos = torch.tensor(1.0/(proporciones+1e-9)).float().to(device)
    pesos = pesos / pesos.sum() * N_CLASES

    model = BiLSTM(hidden, dropout).to(device)
    opt = Adam(model.parameters(), lr=lr, weight_decay=WD)
    crit = nn.CrossEntropyLoss(weight=pesos, label_smoothing=LABEL_SMOOTH)

    best_val, best_state, pat_cnt = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        for Xb, yb in tr_dl:
            opt.zero_grad()
            loss = crit(model(Xb.to(device)), yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for Xb, yb in val_dl:
                vl += crit(model(Xb.to(device)), yb.to(device)).item()
        vl /= len(val_dl)
        if vl < best_val - 1e-4:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            pat_cnt = 0
        else:
            pat_cnt += 1
            if pat_cnt >= PATIENCE: break

    if best_state is None: return 0.0
    model.load_state_dict(best_state)
    probs = prob_por_frame(model, X_test_norm, ventana, device)
    pred = viterbi(np.log(probs + 1e-9) + log_prior)
    return float((pred == y_test).mean())


def generar_heatmaps(df):
    """Genera dos heatmaps (Hidden x Ventana y LR x Dropout) y top 10."""
    resumen = df.groupby(["hidden","ventana","lr","dropout"])["accuracy"].agg(
        ["mean","std"]).reset_index()
    resumen["mean"] *= 100; resumen["std"] *= 100
    resumen = resumen.sort_values("mean", ascending=False)

    best = resumen.head(10)
    print(f"\n  TOP 10 COMBINACIONES:")
    for i, (_, r) in enumerate(best.iterrows()):
        marca = " *" if i == 0 else ""
        print(f"  {i+1:2d}. H={int(r.hidden):3d} V={int(r.ventana):2d} "
              f"LR={r.lr:.0e} D={r.dropout:.1f}  ->  "
              f"{r['mean']:.1f}% +/- {r['std']:.1f}%{marca}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    pivot1 = resumen.groupby(["hidden","ventana"])["mean"].max().reset_index()
    mat1 = pivot1.pivot(index="hidden", columns="ventana", values="mean").sort_index(ascending=False)
    data1 = mat1.values
    im1 = ax.imshow(data1, cmap="YlGnBu", vmin=data1.min()-2, vmax=data1.max()+1, aspect="auto")
    fig.colorbar(im1, ax=ax, label="Accuracy (%)", fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(mat1.columns))); ax.set_xticklabels([str(v) for v in mat1.columns], fontsize=10)
    ax.set_yticks(range(len(mat1.index))); ax.set_yticklabels([str(v) for v in mat1.index], fontsize=10)
    ax.set_xlabel("Ventana (frames)", fontsize=11); ax.set_ylabel("Hidden (uds/dir)", fontsize=11)
    best1 = data1.max()
    for i in range(data1.shape[0]):
        for j in range(data1.shape[1]):
            v = data1[i,j]; col = "white" if v > (data1.min()+data1.max())/2 else "black"
            txt = f"* {v:.1f}" if abs(v-best1) < 0.05 else f"{v:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    fontweight="bold" if abs(v-best1)<0.05 else "normal", color=col)
    bi = np.unravel_index(data1.argmax(), data1.shape)
    ax.add_patch(plt.Rectangle((bi[1]-0.5, bi[0]-0.5), 1, 1, fill=False, edgecolor="red", lw=3))
    ax.set_title("A.  Hidden x Ventana", fontsize=10, fontweight="bold")

    ax = axes[1]
    pivot2 = resumen.groupby(["lr","dropout"])["mean"].max().reset_index()
    mat2 = pivot2.pivot(index="lr", columns="dropout", values="mean").sort_index(ascending=False)
    data2 = mat2.values
    im2 = ax.imshow(data2, cmap="YlGnBu", vmin=data2.min()-2, vmax=data2.max()+1, aspect="auto")
    fig.colorbar(im2, ax=ax, label="Accuracy (%)", fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(mat2.columns))); ax.set_xticklabels([f"{v:.1f}" for v in mat2.columns], fontsize=10)
    ax.set_yticks(range(len(mat2.index))); ax.set_yticklabels([f"{v:.0e}" for v in mat2.index], fontsize=10)
    ax.set_xlabel("Dropout", fontsize=11); ax.set_ylabel("Learning Rate", fontsize=11)
    best2 = data2.max()
    for i in range(data2.shape[0]):
        for j in range(data2.shape[1]):
            v = data2[i,j]; col = "white" if v > (data2.min()+data2.max())/2 else "black"
            txt = f"* {v:.1f}" if abs(v-best2) < 0.05 else f"{v:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    fontweight="bold" if abs(v-best2)<0.05 else "normal", color=col)
    bi2 = np.unravel_index(data2.argmax(), data2.shape)
    ax.add_patch(plt.Rectangle((bi2[1]-0.5, bi2[0]-0.5), 1, 1, fill=False, edgecolor="red", lw=3))
    ax.set_title("B.  Learning Rate x Dropout", fontsize=10, fontweight="bold")

    r0 = resumen.iloc[0]
    fig.suptitle(
        f"Grid Search BiLSTM -- LOPO-CV, 144 combinaciones\n"
        f"Mejor: Hidden={int(r0.hidden)}, Ventana={int(r0.ventana)}, "
        f"LR={r0.lr:.0e}, Dropout={r0.dropout:.1f} -> {r0['mean']:.1f}%",
        fontsize=12, fontweight="bold", y=1.05)

    plt.tight_layout()
    plt.savefig(RESULT_DIR / "grid_search_heatmaps.png", dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\n  Heatmaps guardados en resultados/")


def main(resume=False):
    np.random.seed(42)

    videos = []
    for lf in sorted(LABEL_DIR.glob("*_labels.csv")):
        nombre = lf.stem.replace("_labels", "")
        if nombre in EXCLUIR: continue
        X, y = cargar_video(nombre)
        if X is not None:
            videos.append({"nombre": nombre, "X": X, "y": y})

    combos = [(h, v, lr, d)
              for h in GRID_HIDDEN for v in GRID_VENTANA
              for lr in GRID_LR for d in GRID_DROPOUT]

    n_videos = len(videos)
    n_total  = len(combos) * n_videos

    print(f"\n{'='*65}")
    print(f"  GRID SEARCH COMPLETO -- BiLSTM + LOPO-CV")
    print(f"{'='*65}")
    print(f"  Videos:          {n_videos}")
    print(f"  Combinaciones:   {len(combos)}")
    print(f"  Total entrenos:  {n_total}")
    print(f"{'='*65}\n")

    resultados = []
    completados = set()
    if resume and CHECKPOINT.exists():
        with open(CHECKPOINT) as f:
            checkpoint = json.load(f)
        resultados = checkpoint.get("resultados", [])
        completados = {(r["hidden"], r["ventana"], r["lr"], r["dropout"], r["video"])
                       for r in resultados}
        print(f"  Retomando: {len(completados)} folds completados\n")

    t0 = time.time()
    n_done = len(completados)

    for ci, (hidden, ventana, lr, dropout) in enumerate(combos):
        combo_str = f"H={hidden:3d} V={ventana:2d} LR={lr:.0e} D={dropout:.1f}"
        accs = []

        for fi, vtest in enumerate(videos):
            key = (hidden, ventana, lr, dropout, vtest["nombre"])
            if key in completados:
                prev = [r for r in resultados
                        if r["hidden"]==hidden and r["ventana"]==ventana
                        and r["lr"]==lr and r["dropout"]==dropout
                        and r["video"]==vtest["nombre"]]
                if prev: accs.append(prev[0]["accuracy"])
                continue

            n_done += 1
            vtrain = [v for j, v in enumerate(videos) if j != fi]
            acc = entrenar_fold(
                [v["X"] for v in vtrain], [v["y"] for v in vtrain],
                vtest["X"], vtest["y"], hidden, ventana, lr, dropout
            )
            accs.append(acc)

            resultados.append({
                "hidden": hidden, "ventana": ventana,
                "lr": lr, "dropout": dropout,
                "video": vtest["nombre"], "accuracy": acc
            })

            if n_done % 5 == 0 or fi == n_videos - 1:
                print(f"  [{n_done:5d}/{n_total}] {combo_str}  fold={fi+1:2d}/{n_videos}  acc={acc:.3f}")

            if n_done % 20 == 0:
                with open(CHECKPOINT, "w") as f:
                    json.dump({"resultados": resultados}, f)

        if accs:
            media = np.mean(accs) * 100; std = np.std(accs) * 100
            print(f"\n  >>> {combo_str}  ->  {media:.1f}% +/- {std:.1f}%")
            print(f"      [{ci+1}/{len(combos)} combos completados]\n")

    df = pd.DataFrame(resultados)
    df.to_csv(OUT_CSV, index=False)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  GRID SEARCH COMPLETADO")
    print(f"  Tiempo: {int(elapsed//3600)}h {int((elapsed%3600)//60)}m")
    print(f"  Resultados: {OUT_CSV}")
    print(f"{'='*65}")

    generar_heatmaps(df)

    if CHECKPOINT.exists():
        CHECKPOINT.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    main(args.resume)
