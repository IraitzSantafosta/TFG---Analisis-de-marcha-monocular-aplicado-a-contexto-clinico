"""
extraer_todos_parametros.py
============================
Extrae TODOS los parametros clinicos de marcha de los videos HNTi:
  - Velocidad media (cm/s) desde YOLO + homografia
  - Base de sustentacion (cm) desde YOLO + homografia
  - Tiempo de ciclo (s) desde esqueleto 3D
  - Cadencia (pasos/min) desde esqueleto 3D
  - Fase de apoyo (%) desde esqueleto 3D

Opera sobre los frames clasificados como "Caminando" (fase==2).

IMPORTANTE (velocidad por tramos): en el TUG el paciente camina
IDA -> GIRO -> VUELTA. Los frames "Caminando" forman DOS tramos separados
por el giro. La velocidad se calcula DENTRO de cada tramo continuo y se
promedia, evitando el salto falso al unir el final de la IDA con el
inicio de la VUELTA (que inflaba artificialmente la velocidad).

FILTRO FISIOLOGICO: ademas, las velocidades por encima de VEL_MAX_FISIOLOGICA
(200 cm/s) se descartan como NO validas. Esos casos provienen de una mala
calibracion de la homografia en el eje de profundidad (la base lateral sale
normal pero la profundidad esta estirada), produciendo velocidades imposibles.

Genera:
  resultados/parametros_clinicos_hnti.csv  -- CSV maestro

NOTA: las rutas de datos (KP_DIR, HOM_DIR, PKL_DIR...) apuntan a datos de
pacientes que NO se distribuyen con el repositorio por proteccion de datos.
Ajustar las rutas al entorno propio antes de ejecutar.

USO:
  python extraer_todos_parametros.py
"""

import json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Rutas (ajustar al entorno propio) ──────────────────────────────────────
BASE      = Path(__file__).resolve().parent
KP_DIR    = BASE / "datos" / "yolo" / "keypoints_json"
HOM_DIR   = BASE / "datos" / "homografias"
PKL_DIR   = BASE / "pkls_paciente"
LABEL_DIR = BASE / "etiquetas"
PRED_DIR  = BASE / "resultados" / "pred_sin_etiquetas"
PRED_NEW_DIR = BASE / "resultados" / "fases_predichas"
RESULT_DIR= BASE / "resultados"
SEL_CSV   = BASE / "seleccion_paciente.csv"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FPS_VIDEO = 30.0
FPS_3D    = 10.0
R_ANKLE_3D = 11
L_ANKLE_3D = 14

# Minimo de frames para considerar un tramo de marcha continuo valido
MIN_FRAMES_TRAMO = 5

# Velocidad fisiologica maxima de marcha humana (cm/s). La marcha humana
# rapida ronda los 160-180 cm/s; correr supera los 250. En el contexto
# clinico HNTi (pacientes lentos) cualquier valor por encima de ~200 cm/s
# es fisiologicamente imposible e indica un error de calibracion de la
# homografia en el eje de profundidad (perspectiva mal estimada). Estos
# casos se marcan como NO validos para velocidad.
VEL_MAX_FISIOLOGICA = 200.0

MOMENTOS_ORDEN = ["pre","postap","postiq6","postiq12","postiq24","postiq36"]


def parsear_nombre(nombre):
    """Extrae paciente_id y momento del nombre del video."""
    nombre = nombre.replace("_anonimizado", "")
    partes = nombre.split("_")
    pac = partes[0]
    momento = partes[1] if len(partes) > 1 else "pre"
    return pac, momento


def cargar_fases(nombre):
    """Carga las fases del video: primero etiquetas, luego predicciones."""
    lp = LABEL_DIR / f"{nombre}_labels.csv"
    if lp.exists():
        df = pd.read_csv(lp)
        return df["fase"].values, "etiqueta"

    pp_new = PRED_NEW_DIR / f"pred_{nombre}.csv"
    if pp_new.exists():
        df = pd.read_csv(pp_new)
        return df["fase_pred"].values, "prediccion_best"

    pp = PRED_DIR / f"pred_{nombre}.csv"
    if pp.exists():
        df = pd.read_csv(pp)
        return df["fase_pred"].values, "prediccion"

    return None, None


def cargar_homografia(nombre):
    """Carga la matriz H si es aplicable."""
    hp = HOM_DIR / f"{nombre}_homografia.json"
    if not hp.exists():
        return None
    with open(hp) as f:
        d = json.load(f)
    if d.get("homografia_aplicable") == False or "H" not in d:
        return None
    return np.array(d["H"])


def proyectar(u, v, H):
    """Aplica homografia: pixeles -> cm."""
    p = H @ np.array([u, v, 1.0])
    return p[0]/p[2], p[1]/p[2]


def extraer_params_2d(nombre, fases, H):
    """Extrae velocidad y base desde YOLO + homografia.

    La velocidad se calcula por TRAMOS CONTINUOS de marcha (ida y vuelta del
    TUG por separado, evitando el salto del giro) y se filtra por rango
    fisiologico. La base de sustentacion es la mediana global de la distancia
    lateral entre tobillos.

    Devuelve: (velocidad_cm_s, base_mediana_cm, n_tramos, vel_filtrada_flag)
    """
    kp_path = KP_DIR / f"{nombre}_keypoints.json"
    if not kp_path.exists():
        return None, None, 0, False

    with open(kp_path) as f:
        kp_data = json.load(f)

    res = kp_data["metricas"]["resolucion"]
    w_img, h_img = [int(x) for x in res.split("x")]
    fps = kp_data["metricas"]["fps"]

    segmentos = []
    seg_actual = []
    bases = []

    def cerrar_segmento():
        nonlocal seg_actual
        if len(seg_actual) >= MIN_FRAMES_TRAMO:
            segmentos.append(seg_actual)
        seg_actual = []

    for i, frame in enumerate(kp_data["frames"]):
        idx_fase = min(int(i / (fps / FPS_3D)), len(fases) - 1)

        if fases[idx_fase] != 2:
            cerrar_segmento()
            continue

        izq = frame.get("15")
        der = frame.get("16")
        if izq is None or der is None or izq["vis"] < 0.3 or der["vis"] < 0.3:
            cerrar_segmento()
            continue

        u_izq, v_izq = izq["x"] * w_img, izq["y"] * h_img
        u_der, v_der = der["x"] * w_img, der["y"] * h_img

        x_izq, y_izq = proyectar(u_izq, v_izq, H)
        x_der, y_der = proyectar(u_der, v_der, H)

        cx = (x_izq + x_der) / 2
        cy = (y_izq + y_der) / 2
        seg_actual.append((cx, cy))

        bases.append(abs(x_izq - x_der))

    cerrar_segmento()

    velocidad = None
    vel_filtrada = False
    if segmentos:
        dist_total = 0.0
        frames_total = 0
        for seg in segmentos:
            if len(seg) < 2:
                continue
            pos = np.array(seg)
            dists = np.sqrt(np.sum(np.diff(pos, axis=0)**2, axis=1))
            dist_total += float(np.sum(dists))
            frames_total += len(seg)
        if frames_total > 0:
            tiempo_total = frames_total / fps
            vel_calc = dist_total / tiempo_total if tiempo_total > 0 else None
            if vel_calc is not None:
                if vel_calc <= VEL_MAX_FISIOLOGICA:
                    velocidad = vel_calc
                else:
                    velocidad = None
                    vel_filtrada = True

    base_mediana = float(np.median(bases)) if bases else None

    return velocidad, base_mediana, len(segmentos), vel_filtrada


def extraer_params_3d(nombre, fases):
    """Extrae parametros temporales desde esqueleto 3D."""
    pkl_dir = PKL_DIR / nombre
    if not pkl_dir.exists():
        return None, None, None

    pkls = sorted(pkl_dir.glob("frame_*_0.pkl"))
    if len(pkls) < 10:
        return None, None, None

    ankle_r_y, ankle_l_y = [], []
    for p in pkls:
        with open(p, "rb") as f:
            d = pickle.load(f)
        kp = d["pred_keypoints_3d"]
        ankle_r_y.append(kp[R_ANKLE_3D, 1])
        ankle_l_y.append(kp[L_ANKLE_3D, 1])

    ankle_r_y = np.array(ankle_r_y)
    ankle_l_y = np.array(ankle_l_y)

    n = min(len(fases), len(ankle_r_y))
    mask_cam = fases[:n] == 2
    if mask_cam.sum() < 10:
        return None, None, None

    idx_cam = np.where(mask_cam)[0]
    ini, fin = idx_cam[0], idx_cam[-1]

    r_y = uniform_filter1d(ankle_r_y[ini:fin+1], size=3)
    l_y = uniform_filter1d(ankle_l_y[ini:fin+1], size=3)

    dist_min = int(FPS_3D * 0.45)
    ciclos = []

    for y_s, label in [(r_y, "R"), (l_y, "L")]:
        prom = np.std(y_s) * 0.15
        peaks, _ = find_peaks(y_s, distance=dist_min, prominence=max(prom, 0.005))
        if len(peaks) >= 2:
            for i in range(len(peaks) - 1):
                ciclo = (peaks[i+1] - peaks[i]) / FPS_3D
                if 0.5 < ciclo < 3.0:
                    ciclos.append(ciclo)

    if not ciclos:
        return None, None, None

    ciclo_medio = float(np.median(ciclos))
    cadencia = 60.0 / (ciclo_medio / 2) if ciclo_medio > 0 else None

    fas_list = []
    for y_s in [r_y, l_y]:
        prom = np.std(y_s) * 0.15
        peaks, _ = find_peaks(y_s, distance=dist_min, prominence=max(prom, 0.005))
        for i in range(len(peaks) - 1):
            ini_c, fin_c = peaks[i], peaks[i+1]
            seg = y_s[ini_c:fin_c]
            if len(seg) < 3:
                continue
            mitad = int(len(seg) * 0.45)
            limite = int(len(seg) * 0.90)
            if mitad >= limite:
                continue
            to_rel = mitad + np.argmin(seg[mitad:limite])
            fa = (to_rel / len(seg)) * 100
            if 40 < fa < 85:
                fas_list.append(fa)

    fase_apoyo = float(np.median(fas_list)) if fas_list else None

    return ciclo_medio, cadencia, fase_apoyo


def main():
    df_sel = pd.read_csv(SEL_CSV)
    videos = df_sel["video"].values

    print(f"\n{'='*70}")
    print(f"  EXTRACCION DE PARAMETROS CLINICOS -- {len(videos)} videos")
    print(f"  (velocidad por TRAMOS continuos + filtro fisiologico {VEL_MAX_FISIOLOGICA:.0f} cm/s)")
    print(f"{'='*70}\n")

    resultados = []
    n_filtradas = 0

    for vi, nombre in enumerate(videos):
        pac, momento = parsear_nombre(nombre)

        fases, fuente = cargar_fases(nombre)
        if fases is None:
            print(f"  [{vi+1:2d}/{len(videos)}] {nombre[:32]:<32s} SIN FASES -- omitido")
            continue

        n_caminando = np.sum(fases == 2)
        if n_caminando < 5:
            print(f"  [{vi+1:2d}/{len(videos)}] {nombre[:32]:<32s} <5 frames caminando -- omitido")
            continue

        H = cargar_homografia(nombre)
        velocidad, base, n_tramos, vel_filt = None, None, 0, False
        if H is not None:
            velocidad, base, n_tramos, vel_filt = extraer_params_2d(nombre, fases, H)
            if vel_filt:
                n_filtradas += 1

        ciclo, cadencia, fase_apoyo = extraer_params_3d(nombre, fases)

        resultados.append({
            "paciente_id": pac,
            "momento": momento,
            "video": nombre,
            "fuente_fases": fuente,
            "n_frames_caminando": int(n_caminando),
            "n_tramos_marcha": n_tramos,
            "homografia_valida": H is not None,
            "velocidad_filtrada": vel_filt,
            "velocidad_cm_s": velocidad,
            "base_cm": base,
            "ciclo_s": ciclo,
            "cadencia_pasos_min": cadencia,
            "fase_apoyo_pct": fase_apoyo,
        })

        v_str = f"v={velocidad:.1f}" if velocidad else ("v=FILT" if vel_filt else "v=---")
        b_str = f"b={base:.1f}" if base else "b=---"
        c_str = f"cad={cadencia:.0f}" if cadencia else "cad=---"
        t_str = f"[{n_tramos}t]" if n_tramos else ""
        print(f"  [{vi+1:2d}/{len(videos)}] {nombre[:32]:<32s} {v_str:<10s} {b_str:<10s} {c_str:<9s} {t_str}")

    df = pd.DataFrame(resultados)
    out_csv = RESULT_DIR / "parametros_clinicos_hnti.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n{'='*70}")
    print(f"  RESUMEN")
    print(f"{'='*70}")
    print(f"  Videos procesados:        {len(df)}")
    print(f"  Con homografia valida:    {df.homografia_valida.sum()}")
    print(f"  Con velocidad valida:     {df.velocidad_cm_s.notna().sum()}")
    print(f"  Velocidades filtradas:    {n_filtradas} (>{VEL_MAX_FISIOLOGICA:.0f} cm/s)")
    print(f"  Con base de apoyo:        {df.base_cm.notna().sum()}")
    print(f"  Con cadencia:             {df.cadencia_pasos_min.notna().sum()}")
    print(f"  Con fase de apoyo:        {df.fase_apoyo_pct.notna().sum()}")

    print(f"\n  Medianas por momento (solo velocidades validas):")
    for m in MOMENTOS_ORDEN:
        sub = df[df.momento == m]
        if len(sub) > 0:
            v_med = sub.velocidad_cm_s.median()
            b_med = sub.base_cm.median()
            c_med = sub.cadencia_pasos_min.median()
            nv = sub.velocidad_cm_s.notna().sum()
            v_s = f"{v_med:.1f}" if not np.isnan(v_med) else "---"
            b_s = f"{b_med:.1f}" if not np.isnan(b_med) else "---"
            c_s = f"{c_med:.0f}" if not np.isnan(c_med) else "---"
            print(f"    {m:<12s}: n={len(sub):2d}  vel={v_s:>6s} cm/s (nv={nv:2d})  base={b_s:>5s} cm  cad={c_s:>3s} p/min")

    print(f"\n  CSV guardado: {out_csv}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
