"""
entrenar_bilstm.py  — v5
=========================
Clasificador BiLSTM para la segmentacion de las 5 fases del test TUG
(Timed Up and Go) a partir de las 11 features biomecanicas extraidas
del esqueleto 3D (HMR2 / 4D-Humans).

Mejoras respecto a v4:
  1. Label smoothing (epsilon=0.05): compensa el error de +-1 frame
  2. Pesos de clase por PROPORCION media por video (no conteo de frames)
  3. Prior de proporciones en Viterbi (combinacion bayesiana)

Decodificacion: greedy (argmax) vs. Viterbi vs. Viterbi+Prior bayesiano.
Validacion: Leave-One-Patient-Out (LOPO-CV).

Hiperparametros por defecto = ganadores del grid search
(HIDDEN=128, VENTANA=11, LR=5e-4, DROPOUT=0.3).

Fases: 0=Sentado 1=Levantandose 2=Caminando 3=Girando 4=Sentandose
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import argparse, warnings
warnings.filterwarnings('ignore')

# Rutas relativas al directorio del script (portable)
BASE       = Path(__file__).resolve().parent
FEAT_DIR   = BASE / "features"
LABEL_DIR  = BASE / "etiquetas"
MODEL_DIR  = BASE / "modelos"
RESULT_DIR = BASE / "resultados"
MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "pelvis_y","pelvis_z","pelvis_x",
    "ankle_r_y","ankle_l_y",
    "ankle_vel_r","ankle_vel_l",
    "knee_angle_r","knee_angle_l",
    "torso_angle","pelvis_vel"
]
N_CLASES     = 5
VENTANA      = 11      # ganador del grid search
PASO_TRAIN   = 3
EPOCHS       = 100
BATCH_SIZE   = 16
LR           = 5e-4
HIDDEN       = 128     # ganador del grid search
DROPOUT      = 0.3     # ganador del grid search
WD           = 1e-4
VAL_SPLIT    = 0.20
PATIENCE     = 5
LABEL_SMOOTH = 0.05   # incertidumbre +-1 frame

EXCLUIR = {"1993372_pre_anonimizado"}
FASES   = {0:"Sentado",1:"Levantandose",2:"Caminando",3:"Girando",4:"Sentandose"}

NEG_INF = -1e9
LOG_TRANS = np.array([
    [  0,   0, NEG_INF, NEG_INF, NEG_INF],
    [NEG_INF, 0,   0, NEG_INF, NEG_INF],
    [NEG_INF, NEG_INF, 0,   0,   0],
    [NEG_INF, NEG_INF, 0,   0, NEG_INF],
    [NEG_INF, NEG_INF, NEG_INF, NEG_INF, 0],
], dtype=np.float64)

try:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import Adam
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


# ===========================================================================
# PROPORCIONES
# ===========================================================================

def calcular_proporciones(y_list):
    """
    Proporcion media de cada fase a traves de los videos.
    Cada video tiene el mismo peso independientemente de su longitud.
    """
    props = []
    for y in y_list:
        T = len(y)
        if T == 0: continue
        props.append(np.array([np.sum(y == c) / T for c in range(N_CLASES)]))
    return np.mean(props, axis=0) if props else np.ones(N_CLASES) / N_CLASES

def imprimir_proporciones(props):
    print("  Proporcion media de cada fase:")
    for c in range(N_CLASES):
        barra = "#" * int(props[c] * 50)
        print(f"  {FASES[c]:<16} {props[c]*100:5.1f}%  {barra}")
    print()


# ===========================================================================
# VITERBI
# ===========================================================================

def viterbi(log_probs):
    T, n = log_probs.shape
    score = np.full((T, n), NEG_INF)
    bp    = np.zeros((T, n), dtype=int)
    score[0] = log_probs[0]
    for t in range(1, T):
        for j in range(n):
            s = score[t-1] + LOG_TRANS[:, j]
            score[t, j] = s.max() + log_probs[t, j]
            bp[t, j]    = s.argmax()
    path = [int(score[-1].argmax())]
    for t in range(T-1, 0, -1):
        path.append(bp[t, path[-1]])
    return np.array(path[::-1])

def viterbi_con_prior(log_probs, log_prior):
    """
    Combina la prediccion del BiLSTM con el prior de proporciones.
    posterior ~ likelihood(BiLSTM) x prior(proporcion media)
    Sin definir ningun limite fijo: aprende de los datos.
    """
    return viterbi(log_probs + log_prior)


# ===========================================================================
# DATOS
# ===========================================================================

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

def ventanas(X, y):
    Xs, ys, c = [], [], VENTANA // 2
    for i in range(0, len(X) - VENTANA + 1, PASO_TRAIN):
        Xs.append(X[i:i+VENTANA]); ys.append(y[i+c])
    return np.array(Xs), np.array(ys)

def prob_por_frame(model, X_norm, device):
    model.eval()
    T, pad = len(X_norm), VENTANA // 2
    Xp = np.concatenate([
        np.tile(X_norm[0], (pad, 1)), X_norm, np.tile(X_norm[-1], (pad, 1))
    ], axis=0)
    probs, batch = [], []
    for i in range(T):
        batch.append(Xp[i:i+VENTANA])
        if len(batch) == 64 or i == T-1:
            Xt = torch.tensor(np.array(batch), dtype=torch.float32).to(device)
            with torch.no_grad():
                p = torch.softmax(model(Xt), dim=1).cpu().numpy()
            probs.append(p); batch = []
    return np.concatenate(probs, axis=0)


# ===========================================================================
# MODELO
# ===========================================================================

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(FEATURES), HIDDEN, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(DROPOUT)
        self.fc   = nn.Linear(HIDDEN*2, N_CLASES)
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(self.drop(o[:, o.shape[1]//2, :]))

class DS(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ===========================================================================
# ENTRENAMIENTO
# ===========================================================================

def entrenar_fold(X_train_list, y_train_list, X_test, y_test, debug=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_norm, X_test_norm = normalizar(X_train_list, X_test)

    # Proporciones medias aprendidas de los datos de train
    proporciones = calcular_proporciones(y_train_list)
    log_prior    = np.log(proporciones + 1e-9)

    # Split train/val POR VIDEO
    n_vids = len(X_train_norm)
    n_val  = max(1, int(n_vids * VAL_SPLIT))
    perm   = np.random.permutation(n_vids)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xw_tr, yw_tr = [], []
    for i in tr_idx:
        Xw, yw = ventanas(X_train_norm[i], y_train_list[i])
        if len(Xw): Xw_tr.append(Xw); yw_tr.append(yw)
    Xw_tr = np.concatenate(Xw_tr); yw_tr = np.concatenate(yw_tr)

    Xw_val, yw_val = [], []
    for i in val_idx:
        Xw, yw = ventanas(X_train_norm[i], y_train_list[i])
        if len(Xw): Xw_val.append(Xw); yw_val.append(yw)
    Xw_val = np.concatenate(Xw_val); yw_val = np.concatenate(yw_val)

    tr_dl  = DataLoader(DS(Xw_tr, yw_tr),   batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(DS(Xw_val, yw_val), batch_size=BATCH_SIZE)

    # Pesos inversos a la proporcion media (no al conteo de frames)
    pesos = torch.tensor(1.0 / (proporciones + 1e-9)).float().to(device)
    pesos = pesos / pesos.sum() * N_CLASES

    model = BiLSTM().to(device)
    opt   = Adam(model.parameters(), lr=LR, weight_decay=WD)
    # label_smoothing compensa el error de +-1 frame en el etiquetado
    crit  = nn.CrossEntropyLoss(weight=pesos, label_smoothing=LABEL_SMOOTH)

    best_val, best_state, patience_cnt = float('inf'), None, 0
    hist_tr, hist_val = [], []

    for epoch in range(EPOCHS):
        model.train()
        tl = 0
        for Xb, yb in tr_dl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        tl /= len(tr_dl)

        model.eval(); vl = 0
        with torch.no_grad():
            for Xb, yb in val_dl:
                vl += crit(model(Xb.to(device)), yb.to(device)).item()
        vl /= len(val_dl)

        hist_tr.append(tl); hist_val.append(vl)
        if debug and (epoch+1) % 10 == 0:
            print(f"    Epoch {epoch+1:3}  train={tl:.4f}  val={vl:.4f}")

        if vl < best_val - 1e-4:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                if debug: print(f"    Early stop epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    probs     = prob_por_frame(model, X_test_norm, device)
    log_probs = np.log(probs + 1e-9)

    return (probs.argmax(axis=1),
            viterbi(log_probs),
            viterbi_con_prior(log_probs, log_prior),
            y_test, hist_tr, hist_val, proporciones)


# ===========================================================================
# METRICAS Y CURVAS
# ===========================================================================

def metricas(yt, yp):
    acc = (yt == yp).mean()
    pc  = {FASES[c]: (yt[yt==c] == yp[yt==c]).mean()
           for c in range(N_CLASES) if (yt==c).sum() > 0}
    return acc, pc

def matriz_conf(yt, yp):
    M = np.zeros((N_CLASES, N_CLASES), dtype=int)
    for t, p in zip(yt, yp): M[t][p] += 1
    return M

def guardar_curvas(historiales, nombres):
    n = len(historiales); cols = min(4, n); rows = (n+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*3.2), facecolor='white')
    axes = np.array(axes).flatten()
    for i, ((tr, val), nom) in enumerate(zip(historiales, nombres)):
        ax = axes[i]
        ax.plot(tr, label='Train', color='#2980B9', lw=1.8)
        ax.plot(val, label='Val',   color='#E74C3C', lw=1.8)
        titulo = nom.replace('_anonimizado', '')
        ax.set_title(titulo, fontsize=7); ax.legend(fontsize=6)
        ax.set_xlabel('Epoca', fontsize=7); ax.set_ylabel('Loss', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    fig.suptitle('Curvas de Aprendizaje', fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = RESULT_DIR / "curvas_aprendizaje_v5.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Curvas: {out.name}")

def imprimir_tabla(yt, yp, titulo):
    acc, _ = metricas(yt, yp)
    M = matriz_conf(yt, yp)
    print(f"\n  -- {titulo} -- Accuracy: {acc:.3f} ({acc*100:.1f}%) --")
    print(f"  {'Clase':<16} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    print("  " + "-"*38)
    for c in range(N_CLASES):
        tp = M[c,c]; fp = M[:,c].sum()-tp; fn = M[c,:].sum()-tp
        pr = tp/(tp+fp) if tp+fp > 0 else 0
        rc = tp/(tp+fn) if tp+fn > 0 else 0
        f1 = 2*pr*rc/(pr+rc) if pr+rc > 0 else 0
        print(f"  {FASES[c]:<16} {pr:>6.3f} {rc:>6.3f} {f1:>6.3f}")
    return acc, M


# ===========================================================================
# MAIN -- LOPO-CV
# ===========================================================================

def main(debug=False):
    if not TORCH_OK:
        print("[ERROR] pip install torch")
        return

    np.random.seed(42)

    videos = []
    for lf in sorted(LABEL_DIR.glob("*_labels.csv")):
        nombre = lf.stem.replace("_labels", "")
        if nombre in EXCLUIR: continue
        X, y = cargar_video(nombre)
        if X is not None:
            videos.append({"nombre": nombre, "X": X, "y": y})

    props_glob = calcular_proporciones([v["y"] for v in videos])

    print(f"\n{'='*65}")
    print(f"  BiLSTM v5 -- Label Smoothing + Prior de Proporciones")
    print(f"{'='*65}")
    print(f"  Videos: {len(videos)}  |  Label smooth: {LABEL_SMOOTH}")
    print()
    imprimir_proporciones(props_glob)
    print(f"{'='*65}\n")

    g_all, v_all, p_all, yt_all = [], [], [], []
    historiales, fold_res = [], []

    for i, vtest in enumerate(videos):
        vtrain = [v for j, v in enumerate(videos) if j != i]
        print(f"Fold {i+1:2}/{len(videos)}  test={vtest['nombre']}")

        pg, pv, pp, yt, h_tr, h_val, props_fold = entrenar_fold(
            [v["X"] for v in vtrain], [v["y"] for v in vtrain],
            vtest["X"], vtest["y"], debug=debug
        )

        ag, _ = metricas(yt, pg)
        av, _ = metricas(yt, pv)
        ap, _ = metricas(yt, pp)
        print(f"  Greedy={ag:.3f}  Viterbi={av:.3f}  Viterbi+Prior={ap:.3f}  Epocas={len(h_tr)}")

        g_all.extend(pg); v_all.extend(pv); p_all.extend(pp); yt_all.extend(yt)
        historiales.append((h_tr, h_val))
        fold_res.append({"video": vtest["nombre"], "acc_greedy": ag,
                          "acc_viterbi": av, "acc_prior": ap, "epocas": len(h_tr)})

    yt = np.array(yt_all)
    print(f"\n{'='*65}")
    print(f"  RESULTADOS GLOBALES (LOPO-CV)")
    print(f"{'='*65}")
    acc_g, Mg = imprimir_tabla(yt, np.array(g_all), "SIN Viterbi (greedy)")
    acc_v, Mv = imprimir_tabla(yt, np.array(v_all), "CON Viterbi")
    acc_p, Mp = imprimir_tabla(yt, np.array(p_all), "CON Viterbi + Prior")
    print(f"\n  Mejora Viterbi     : {(acc_v-acc_g)*100:+.1f} pp")
    print(f"  Mejora +Prior      : {(acc_p-acc_v)*100:+.1f} pp")
    print(f"  Mejora total       : {(acc_p-acc_g)*100:+.1f} pp")
    print(f"{'='*65}\n")

    pd.DataFrame(fold_res).to_csv(RESULT_DIR/"resultados_lopo_v5.csv", index=False)
    for nombre, M in [("greedy",Mg),("viterbi",Mv),("prior",Mp)]:
        pd.DataFrame(M, index=[FASES[i] for i in range(N_CLASES)],
                     columns=[FASES[i] for i in range(N_CLASES)]).to_csv(
                     RESULT_DIR/f"matriz_{nombre}_v5.csv")
    pd.DataFrame({"fase": [FASES[c] for c in range(N_CLASES)],
                  "proporcion": props_glob,
                  "porcentaje": props_glob * 100
                  }).to_csv(RESULT_DIR/"proporciones_fases.csv", index=False)
    guardar_curvas(historiales, [v["nombre"] for v in videos])
    print(f"Resultados en: {RESULT_DIR}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    main(args.debug)
