"""
inferir_fases_todos.py
=======================
Entrena el modelo BiLSTM final con los videos etiquetados
(hiperparametros optimos: H=128, V=11, LR=5e-4, D=0.3) e infiere las
fases del TUG para TODOS los videos del dataset.

Para los videos etiquetados: guarda tambien la prediccion.
Para los no etiquetados: genera la prediccion por primera vez.

Genera:
  resultados/fases_predichas/pred_NOMBRE.csv  (para cada video)

USO:
  python inferir_fases_todos.py
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from pathlib import Path

BASE       = Path(__file__).resolve().parent
FEAT_DIR   = BASE / "features"
LABEL_DIR  = BASE / "etiquetas"
SEL_CSV    = BASE / "seleccion_paciente.csv"
OUT_DIR    = BASE / "resultados" / "fases_predichas"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["pelvis_y","pelvis_z","pelvis_x","ankle_r_y","ankle_l_y",
            "ankle_vel_r","ankle_vel_l","knee_angle_r","knee_angle_l",
            "torso_angle","pelvis_vel"]
N_CLASES = 5
EXCLUIR  = {"1993372_pre_anonimizado"}

# Hiperparametros optimos (ganadores del grid search)
HIDDEN=128; VENTANA=11; LR=5e-4; DROPOUT=0.3
PASO_TRAIN=3; EPOCHS=100; BATCH_SIZE=16; WD=1e-4
VAL_SPLIT=0.20; PATIENCE=5; LABEL_SMOOTH=0.05

NEG_INF = -1e9
LOG_TRANS = np.array([
    [0,0,NEG_INF,NEG_INF,NEG_INF],[NEG_INF,0,0,NEG_INF,NEG_INF],
    [NEG_INF,NEG_INF,0,0,0],[NEG_INF,NEG_INF,0,0,NEG_INF],
    [NEG_INF,NEG_INF,NEG_INF,NEG_INF,0]], dtype=np.float64)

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
        self.X=torch.tensor(X,dtype=torch.float32)
        self.y=torch.tensor(y,dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

def cargar_features(nombre):
    fp = FEAT_DIR / f"{nombre}_features.csv"
    if not fp.exists(): return None
    return pd.read_csv(fp)[FEATURES].values.astype(np.float32)

def cargar_labels(nombre):
    lp = LABEL_DIR / f"{nombre}_labels.csv"
    if not lp.exists(): return None
    return pd.read_csv(lp)["fase"].values.astype(np.int64)

def hacer_ventanas(X, y):
    Xs,ys,c=[],[],VENTANA//2
    for i in range(0,len(X)-VENTANA+1,PASO_TRAIN):
        Xs.append(X[i:i+VENTANA]); ys.append(y[i+c])
    return (np.array(Xs),np.array(ys)) if Xs else (np.empty((0,VENTANA,len(FEATURES))),np.array([]))

def calc_props(yl):
    ps=[]
    for y in yl:
        if len(y)==0: continue
        ps.append(np.array([np.sum(y==c)/len(y) for c in range(N_CLASES)]))
    return np.mean(ps,axis=0) if ps else np.ones(N_CLASES)/N_CLASES

def viterbi(lp):
    T,n=lp.shape; sc=np.full((T,n),NEG_INF); bp=np.zeros((T,n),dtype=int); sc[0]=lp[0]
    for t in range(1,T):
        for j in range(n):
            s=sc[t-1]+LOG_TRANS[:,j]; sc[t,j]=s.max()+lp[t,j]; bp[t,j]=s.argmax()
    path=[int(sc[-1].argmax())]
    for t in range(T-1,0,-1): path.append(bp[t,path[-1]])
    return np.array(path[::-1])

def prob_frame(model, Xn, dev):
    model.eval(); T,pad=len(Xn),VENTANA//2
    Xp=np.concatenate([np.tile(Xn[0],(pad,1)),Xn,np.tile(Xn[-1],(pad,1))])
    ps,b=[],[]
    for i in range(T):
        b.append(Xp[i:i+VENTANA])
        if len(b)==64 or i==T-1:
            Xt=torch.tensor(np.array(b),dtype=torch.float32).to(dev)
            with torch.no_grad(): p=torch.softmax(model(Xt),dim=1).cpu().numpy()
            ps.append(p); b=[]
    return np.concatenate(ps)


def main():
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_sel = pd.read_csv(SEL_CSV)
    todos = df_sel["video"].values

    etiquetados = []
    no_etiquetados = []
    for nombre in todos:
        if nombre in EXCLUIR:
            continue
        X = cargar_features(nombre)
        y = cargar_labels(nombre)
        if X is None:
            continue
        if y is not None:
            etiquetados.append({"nombre": nombre, "X": X, "y": y})
        else:
            no_etiquetados.append({"nombre": nombre, "X": X})

    print(f"\n{'='*60}")
    print(f"  INFERENCIA DE FASES -- Modelo final BiLSTM")
    print(f"  H={HIDDEN}, V={VENTANA}, LR={LR:.0e}, D={DROPOUT}")
    print(f"{'='*60}")
    print(f"  Etiquetados (entrenamiento): {len(etiquetados)}")
    print(f"  Sin etiquetar (inferencia):  {len(no_etiquetados)}")
    print(f"{'='*60}\n")

    print("  Entrenando modelo final con todos los etiquetados...")
    X_all = [v["X"] for v in etiquetados]
    y_all = [v["y"] for v in etiquetados]

    todas = np.concatenate(X_all)
    mu, std = todas.mean(0), todas.std(0) + 1e-8
    X_norm = [(x - mu) / std for x in X_all]

    props = calc_props(y_all)
    log_prior = np.log(props + 1e-9)
    pesos = torch.tensor(1.0/(props+1e-9)).float().to(device)
    pesos = pesos / pesos.sum() * N_CLASES

    n = len(X_norm)
    nval = max(1, int(n * VAL_SPLIT))
    perm = np.random.permutation(n)
    vi, ti = perm[:nval], perm[nval:]

    Xwt, ywt = [], []
    for i in ti:
        Xw, yw = hacer_ventanas(X_norm[i], y_all[i])
        if len(Xw): Xwt.append(Xw); ywt.append(yw)
    Xwt = np.concatenate(Xwt); ywt = np.concatenate(ywt)

    Xwv, ywv = [], []
    for i in vi:
        Xw, yw = hacer_ventanas(X_norm[i], y_all[i])
        if len(Xw): Xwv.append(Xw); ywv.append(yw)
    Xwv = np.concatenate(Xwv); ywv = np.concatenate(ywv)

    trdl = DataLoader(DS(Xwt, ywt), batch_size=BATCH_SIZE, shuffle=True)
    vdl  = DataLoader(DS(Xwv, ywv), batch_size=BATCH_SIZE)

    model = BiLSTM().to(device)
    opt = Adam(model.parameters(), lr=LR, weight_decay=WD)
    crit = nn.CrossEntropyLoss(weight=pesos, label_smoothing=LABEL_SMOOTH)

    bv, bs, pc = float("inf"), None, 0
    for ep in range(EPOCHS):
        model.train()
        for Xb, yb in trdl:
            opt.zero_grad()
            loss = crit(model(Xb.to(device)), yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for Xb, yb in vdl:
                vl += crit(model(Xb.to(device)), yb.to(device)).item()
        vl /= len(vdl)
        if vl < bv - 1e-4:
            bv = vl; bs = {k:v.clone() for k,v in model.state_dict().items()}; pc = 0
        else:
            pc += 1
            if pc >= PATIENCE: break

    model.load_state_dict(bs)
    print(f"  Modelo entrenado ({ep+1} epocas)\n")

    total = etiquetados + [{"nombre": v["nombre"], "X": v["X"], "y": None}
                           for v in no_etiquetados]

    for vi_item in total:
        nombre = vi_item["nombre"]
        X = vi_item["X"]
        X_n = (X - mu) / std

        probs = prob_frame(model, X_n, device)
        lps = np.log(probs + 1e-9)
        pred = viterbi(lps + log_prior)

        df_out = pd.DataFrame({"frame": range(1, len(pred)+1), "fase_pred": pred})
        out_path = OUT_DIR / f"pred_{nombre}.csv"
        df_out.to_csv(out_path, index=False)

        tipo = "etiq" if vi_item.get("y") is not None else "INFER"
        print(f"  [{tipo}] {nombre[:40]:<40s}  frames={len(pred)}")

    print(f"\n  Predicciones guardadas en: {OUT_DIR}")
    print(f"  Total: {len(total)} videos")


if __name__ == "__main__":
    main()
