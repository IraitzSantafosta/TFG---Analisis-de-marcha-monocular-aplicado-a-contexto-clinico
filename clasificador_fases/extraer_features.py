"""
extraer_features.py
=====================================================
Lee los esqueletos 3D (frame_XXXX_0.pkl generados por HMR2 / 4D-Humans)
desde pkls_paciente/ y calcula las 11 features biomecanicas que alimentan
el clasificador BiLSTM.

Las 11 features son:
  Posicion:  pelvis_y, pelvis_z, pelvis_x, ankle_r_y, ankle_l_y
  Velocidad: ankle_vel_r, ankle_vel_l, pelvis_vel
  Angulares: knee_angle_r, knee_angle_l, torso_angle

SISTEMA DE COORDENADAS HMR2:
  Eje Y apunta HACIA ABAJO.
  pelvis_y MAS NEGATIVO = persona MAS erguida.

Uso:
    python extraer_features.py                               # todos los videos
    python extraer_features.py --video 1364177_pre_anonimizado
"""

import pickle, numpy as np, pandas as pd, argparse
from pathlib import Path

BASE     = Path(__file__).resolve().parent
PKL_DIR  = BASE / "pkls_paciente"
FEAT_DIR = BASE / "features"
FEAT_DIR.mkdir(exist_ok=True)

# Indices de articulaciones en el esqueleto SMPL extendido
NECK=1; R_HIP=9; R_KNEE=10; R_ANKLE=11
L_HIP=12; L_KNEE=13; L_ANKLE=14; MID_HIP=8


def angle_3joints(a, b, c):
    """Angulo (grados) en la articulacion b formado por a-b-c."""
    ba = a-b; bc = c-b
    n1 = np.linalg.norm(ba); n2 = np.linalg.norm(bc)
    if n1 < 1e-6 or n2 < 1e-6: return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba,bc)/(n1*n2), -1, 1))))


def torso_angle_deg(pelvis, neck):
    """Inclinacion del tronco respecto a la vertical (grados)."""
    v = neck - pelvis
    n = np.linalg.norm(v)
    if n < 1e-6: return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v/n, [0., -1., 0.]), -1, 1))))


def cargar_kp(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)["pred_keypoints_3d"]


def procesar_video(video_dir):
    pkls = sorted(video_dir.glob("frame_*_0.pkl"))
    if not pkls:
        print(f"  [AVISO] No hay PKLs en {video_dir.name}")
        return pd.DataFrame()
    print(f"  {len(pkls)} frames...")
    rows = []; kpa = None
    for p in pkls:
        kp = cargar_kp(p)
        pelvis  = kp[MID_HIP]; r_hip = kp[R_HIP]
        r_knee  = kp[R_KNEE];  r_ankle = kp[R_ANKLE]
        l_hip   = kp[L_HIP];   l_knee = kp[L_KNEE]
        l_ankle = kp[L_ANKLE]; neck = kp[NECK]
        if kpa is not None:
            avr = float(np.linalg.norm(r_ankle - kpa[R_ANKLE]))
            avl = float(np.linalg.norm(l_ankle - kpa[L_ANKLE]))
            pv  = float(np.linalg.norm(pelvis  - kpa[MID_HIP]))
        else:
            avr = avl = pv = 0.0
        rows.append({
            "frame":        int(p.stem.split("_")[1]),
            "pelvis_y":     float(pelvis[1]),
            "pelvis_z":     float(pelvis[2]),
            "pelvis_x":     float(pelvis[0]),
            "ankle_r_y":    float(r_ankle[1]),
            "ankle_l_y":    float(l_ankle[1]),
            "ankle_vel_r":  avr,
            "ankle_vel_l":  avl,
            "knee_angle_r": angle_3joints(r_hip, r_knee, r_ankle),
            "knee_angle_l": angle_3joints(l_hip, l_knee, l_ankle),
            "torso_angle":  torso_angle_deg(pelvis, neck),
            "pelvis_vel":   pv,
        })
        kpa = kp
    df = pd.DataFrame(rows)
    cols = ["pelvis_y","pelvis_z","pelvis_x","ankle_r_y","ankle_l_y",
            "ankle_vel_r","ankle_vel_l","pelvis_vel","torso_angle"]
    df[cols] = df[cols].rolling(window=3, center=True, min_periods=1).mean()
    return df


def main(solo=None):
    if solo:
        carpetas = [PKL_DIR / solo]
        if not carpetas[0].exists():
            print(f"[ERROR] No existe: {carpetas[0]}"); return
    else:
        carpetas = sorted([d for d in PKL_DIR.iterdir() if d.is_dir()])

    print(f"\nExtrayendo features de {len(carpetas)} video(s)...\n")
    ok = err = 0
    for c in carpetas:
        print(f"> {c.name}")
        df = procesar_video(c)
        if df.empty: err += 1; continue
        out = FEAT_DIR / f"{c.name}_features.csv"
        df.to_csv(out, index=False)
        print(f"  OK -- {len(df)} frames -> {out.name}\n")
        ok += 1

    print(f"\nCompletado: {ok} OK, {err} errores")
    print(f"CSVs en: {FEAT_DIR}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", default=None)
    args = p.parse_args()
    main(args.video)
