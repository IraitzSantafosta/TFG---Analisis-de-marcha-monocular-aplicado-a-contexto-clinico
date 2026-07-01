"""
validacion_parametros_sagital.py
=======================================
Algoritmo de extraccion de parametros temporales de marcha para vista
SAGITAL, validado contra el ground truth Vicon del dataset publico GPJATK.

Detecta los heel strikes via picos individuales en la coordenada Y de cada
tobillo (no usa la senal diferencial, que es para vista frontal). Extrae:
tiempo de ciclo, cadencia, fase de apoyo, balanceo, doble apoyo, apoyo
monopodal y ratio mono/bipodal.

Compara los tres detectores (YOLO, MediaPipe, OpenPose) y calcula MAE, RMSE,
sesgo, Pearson, ICC(2,1) y % dentro de umbral, con graficas de Bland-Altman.

Este es el experimento que valida el detector y el algoritmo temporal sobre
sujetos sanos (MAE tiempo de ciclo YOLO = 0.171 s).

NOTA: requiere el dataset GPJATK descargado y los modelos de pose. Ajustar
las rutas a los pesos (OP_PROTO, OP_WEIGHTS, YOLO_CANDIDATOS) al entorno propio.

USO:
  python validacion_parametros_sagital.py
  python validacion_parametros_sagital.py --videos 20 --modelo yolo
  python validacion_parametros_sagital.py --modelo todos
"""

import re, argparse, warnings, urllib.request
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE         = Path(__file__).resolve().parent
SAGITAL_C1   = BASE / "gpjatk" / "sagital_c1"
SAGITAL_C3   = BASE / "gpjatk" / "sagital_c3"
GAIT_CSV_DIR = BASE / "gpjatk" / "dataset" / "Gait_Data" / "MoCap" / "Csv" / "Gait_Cycles"
RESULTS_DIR  = BASE / "resultados_validacion" / "C1C3_sagital" / "01_extraccion_temporal" / "v3_sagital_correcto"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --- Rutas a modelos externos (ajustar al entorno propio) ------------------
OP_PROTO   = "models/openpose/pose_deploy_linevec.prototxt"
OP_WEIGHTS = "models/openpose/pose_iter_440000.caffemodel"
YOLO_CANDIDATOS = ["yolo11x-pose.pt", "yolo11n-pose.pt"]

MOCAP_FPS = 100.0
VIDEO_FPS  = 25.0

PARAMETROS = [
    "tiempo_ciclo_s", "cadencia_pasos_min",
    "fase_apoyo_pct", "fase_balanceo_pct",
    "doble_apoyo_pct", "monopodal_pct", "ratio_mono_bipodal",
]
UMBRAL_CLINICO = {
    "tiempo_ciclo_s": 0.05, "cadencia_pasos_min": 3.0,
    "fase_apoyo_pct": 3.0, "fase_balanceo_pct": 3.0,
    "doble_apoyo_pct": 3.0, "monopodal_pct": 3.0, "ratio_mono_bipodal": 0.15,
}


def leer_vicon(seq_name):
    """Lee los ciclos Vicon de una secuencia y promedia los parametros."""
    resultados = []
    for clothes in ["Clothes1", "Clothes2", "Clothes3", "Clothes4"]:
        csv_folder = GAIT_CSV_DIR / clothes
        if not csv_folder.exists():
            continue
        patron    = re.compile(rf"^{re.escape(seq_name)}_\d+\.csv$", re.IGNORECASE)
        csv_files = sorted([f for f in csv_folder.iterdir() if patron.match(f.name)])
        for csv_path in csv_files:
            try:
                with open(csv_path) as fh:
                    header = fh.readline().lstrip("#").strip()
                cols = [c.strip() for c in header.split(";")]
                df   = pd.read_csv(csv_path, sep=";", comment="#",
                                   header=None, names=cols, low_memory=False)
                if df.empty or len(df) < 5:
                    continue
                n = len(df); ciclo_s = n / MOCAP_FPS; cadencia = 60.0 / (ciclo_s / 2)
                fa = fb = fd = None
                for fc, oc in [("rfoot_rx", "lfoot_rx"), ("rfemur_rx", "lfemur_rx")]:
                    if fc in df.columns and oc in df.columns:
                        r = pd.to_numeric(df[fc], errors="coerce").values
                        l = pd.to_numeric(df[oc], errors="coerce").values
                        if np.any(np.isfinite(r)):
                            ru = np.nanmedian(r) * 0.5; lu = np.nanmedian(l) * 0.5
                            rc = r < ru; lc = l < lu
                            fa_c = 100.0 * rc.sum() / n
                            if 40 <= fa_c <= 70:
                                fa = fa_c; fb = 100.0 - fa
                                fd = 100.0 * (rc & lc).sum() / n
                                break
                fm  = fb if fb is not None else None
                rat = (fm / fd) if (fm is not None and fd is not None and fd > 0) else None
                resultados.append({
                    "tiempo_ciclo_s": round(ciclo_s, 4),
                    "cadencia_pasos_min": round(cadencia, 2),
                    "fase_apoyo_pct": round(fa, 2) if fa is not None else None,
                    "fase_balanceo_pct": round(fb, 2) if fb is not None else None,
                    "doble_apoyo_pct": round(fd, 2) if fd is not None else None,
                    "monopodal_pct": round(fm, 2) if fm is not None else None,
                    "ratio_mono_bipodal": round(rat, 3) if rat is not None else None,
                })
            except Exception as e:
                print(f"    [WARN] {csv_path.name}: {e}")
        if resultados:
            break

    if not resultados:
        return None

    def _mean(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 4) if v else None

    return {k: _mean([r[k] for r in resultados]) for k in resultados[0]}


def extraer_mediapipe(video_path):
    try:
        import cv2, mediapipe as mp
    except ImportError:
        print("  [SKIP] MediaPipe no instalado."); return []
    model_path = BASE / "pose_landmarker_heavy.task"
    if not model_path.exists():
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "pose_landmarker/pose_landmarker_heavy/float16/1/"
               "pose_landmarker_heavy.task")
        try:
            urllib.request.urlretrieve(url, str(model_path))
        except Exception as e:
            print(f"  [ERROR] descarga modelo: {e}"); return []
    try:
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4)
    except Exception as e:
        print(f"  [SKIP] {e}"); return []
    cap = cv2.VideoCapture(str(video_path)); frames = []; ts_ms = 0
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lmk:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = lmk.detect_for_video(img, ts_ms)
            ts_ms += int(1000 / VIDEO_FPS)
            if result.pose_landmarks and result.pose_landmarks:
                lms = result.pose_landmarks[0]
                frames.append({"y_izq": lms[27].y, "y_der": lms[28].y,
                               "vis_izq": getattr(lms[27], "visibility", 1.0),
                               "vis_der": getattr(lms[28], "visibility", 1.0)})
            else:
                frames.append(None)
    cap.release()
    return frames


def extraer_yolo(video_path):
    try:
        from ultralytics import YOLO
        import cv2
    except ImportError:
        return []
    mp_path = next((p for p in YOLO_CANDIDATOS if Path(p).exists()), "yolo11n-pose.pt")
    model = YOLO(mp_path)
    cap = cv2.VideoCapture(str(video_path)); frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        result = model(frame, verbose=False)
        kps = result[0].keypoints if result else None
        if kps is not None and kps.xy is not None and len(kps.xy) > 0:
            xy = kps.xy.cpu().numpy()[0]
            conf = kps.conf.cpu().numpy()[0] if kps.conf is not None else np.ones(17)
            frames.append({
                "y_izq": float(xy[15, 1]) / h if len(xy) > 15 else None,
                "y_der": float(xy[16, 1]) / h if len(xy) > 16 else None,
                "vis_izq": float(conf[15]) if len(conf) > 15 else 0,
                "vis_der": float(conf[16]) if len(conf) > 16 else 0})
        else:
            frames.append(None)
    cap.release()
    return frames


def extraer_openpose(video_path):
    try:
        import cv2
    except ImportError:
        return []
    if not Path(OP_PROTO).exists() or not Path(OP_WEIGHTS).exists():
        print("  [SKIP] OpenPose: modelos no encontrados."); return []
    try:
        net = cv2.dnn.readNetFromCaffe(OP_PROTO, OP_WEIGHTS)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except Exception as e:
        print(f"  [SKIP] OpenPose: {e}"); return []

    CONF_TH = 0.4; SKIP_N = 4
    cap = cv2.VideoCapture(str(video_path))
    idxs = []; l_y = []; r_y = []; l_c = []; r_c = []; idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        if idx % SKIP_N == 0:
            blob = cv2.dnn.blobFromImage(frame, 1.0/255, (368, 368), (0, 0, 0),
                                          swapRB=False, crop=False)
            net.setInput(blob); output = net.forward()
            puntos = []
            for i in range(18):
                pm = cv2.resize(output[0, i, :, :], (w, h))
                _, prob, _, point = cv2.minMaxLoc(pm)
                puntos.append((float(point[1]) / h, float(prob))
                              if prob > CONF_TH else (np.nan, 0.0))
            r_y_v, r_c_v = puntos[10]; l_y_v, l_c_v = puntos[13]
            idxs.append(idx); l_y.append(l_y_v); r_y.append(r_y_v)
            l_c.append(l_c_v); r_c.append(r_c_v)
        idx += 1
    cap.release()
    if not idxs or idx == 0:
        return []
    n = idx; todos = np.arange(n, dtype=float); arr_idx = np.array(idxs, dtype=float)

    def interp(vals):
        a = np.array(vals, dtype=float); m = np.isfinite(a)
        return np.interp(todos, arr_idx[m], a[m]) if m.sum() >= 2 else np.full(n, np.nan)

    l_y_f = interp(l_y); r_y_f = interp(r_y); l_c_f = interp(l_c); r_c_f = interp(r_c)
    frames = []
    for i in range(n):
        lc = float(l_c_f[i]); rc = float(r_c_f[i])
        frames.append({"y_izq": float(l_y_f[i]) if lc > CONF_TH else None,
                       "y_der": float(r_y_f[i]) if rc > CONF_TH else None,
                       "vis_izq": lc, "vis_der": rc})
    return frames


def calcular_parametros_sagital(frames, fps=VIDEO_FPS):
    """Algoritmo sagital: detecta heel strikes por picos de Y de cada tobillo."""
    y_izq_raw = []; y_der_raw = []
    for f in frames:
        if f is None:
            y_izq_raw.append(np.nan); y_der_raw.append(np.nan); continue
        yi = f.get("y_izq"); yd = f.get("y_der")
        vi = f.get("vis_izq", 1.0) or 1.0; vd = f.get("vis_der", 1.0) or 1.0
        y_izq_raw.append(float(yi) if yi is not None and vi > 0.25 else np.nan)
        y_der_raw.append(float(yd) if yd is not None and vd > 0.25 else np.nan)

    y_izq = np.array(y_izq_raw); y_der = np.array(y_der_raw)
    n_validos = np.sum(np.isfinite(y_izq) | np.isfinite(y_der))
    if n_validos < fps * 2:
        return {}

    def interpolar(y):
        idx = np.arange(len(y)); mask = np.isfinite(y)
        if mask.sum() < 4: return y
        return np.interp(idx, idx[mask], y[mask])

    y_izq = interpolar(y_izq); y_der = interpolar(y_der)
    k = max(3, int(fps * 0.06))
    y_izq_s = uniform_filter1d(y_izq, size=k)
    y_der_s = uniform_filter1d(y_der, size=k)

    dist_min = int(fps * 0.55)
    prom_min = np.nanstd(y_izq_s) * 0.15
    hs_izq, _ = find_peaks(y_izq_s, distance=dist_min, prominence=prom_min)
    hs_der, _ = find_peaks(y_der_s, distance=dist_min, prominence=np.nanstd(y_der_s) * 0.15)

    if len(hs_izq) < 2 and len(hs_der) < 2:
        return {}

    def ciclos_de_pie(hs):
        return [(hs[i+1]-hs[i])/fps for i in range(len(hs)-1)
                if 0.6 <= (hs[i+1]-hs[i])/fps <= 2.5]

    tc_all = ciclos_de_pie(hs_izq) + ciclos_de_pie(hs_der)
    if not tc_all:
        return {}
    t_ciclo = float(np.median(tc_all)); cadencia = 60.0 / (t_ciclo / 2)

    def detectar_to(y_s, hs_peaks):
        tos = []
        for i in range(len(hs_peaks) - 1):
            ini, fin = hs_peaks[i], hs_peaks[i+1]
            seg = y_s[ini:fin]
            if len(seg) < 3: continue
            idx_min = ini + np.argmin(seg)
            mitad = ini + int((fin-ini)*0.45); limite = ini + int((fin-ini)*0.90)
            if mitad < idx_min < limite:
                tos.append((i, idx_min))
        return tos

    to_izq = detectar_to(y_izq_s, hs_izq); to_der = detectar_to(y_der_s, hs_der)

    def calc_fa(hs, to_pairs, tc):
        fas = []
        for (hs_idx, to_idx) in to_pairs:
            fa = ((to_idx - hs[hs_idx]) / fps / tc) * 100.0
            if 40 <= fa <= 80: fas.append(fa)
        return fas

    fas_all = calc_fa(hs_izq, to_izq, t_ciclo) + calc_fa(hs_der, to_der, t_ciclo)
    if fas_all:
        fa = float(np.median(fas_all)); fb = 100.0 - fa
        fd = max(0.0, (fa - 50.0) * 2.0); fm = fb
        rat = (fm / fd) if fd > 0 else None
    else:
        fa = fb = fd = fm = rat = None

    def _r(v, nd): return round(v, nd) if v is not None else None

    return {
        "tiempo_ciclo_s": round(t_ciclo, 4), "cadencia_pasos_min": round(cadencia, 2),
        "fase_apoyo_pct": _r(fa, 2), "fase_balanceo_pct": _r(fb, 2),
        "doble_apoyo_pct": _r(fd, 2), "monopodal_pct": _r(fm, 2),
        "ratio_mono_bipodal": _r(rat, 3),
        "n_hs_izq": len(hs_izq), "n_hs_der": len(hs_der), "n_ciclos": len(tc_all),
    }


def icc21(pred, ref):
    pred, ref = np.array(pred, float), np.array(ref, float); n = len(pred)
    if n < 3: return np.nan
    data = np.column_stack([pred, ref]); gm = data.mean()
    ms_r = np.mean((data.mean(axis=1)-gm)**2)*2
    ms_e = np.mean(np.var(data, axis=1, ddof=1))
    ms_c = np.mean((data.mean(axis=0)-gm)**2)*n
    num = (ms_r-ms_e)/2
    return float(np.clip(num/(num+ms_e+(ms_c-ms_e)/n), -1, 1))


def calcular_metricas(pred, ref, param):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    mae = float(np.mean(np.abs(pred-ref))); rmse = float(np.sqrt(np.mean((pred-ref)**2)))
    bias = float(np.mean(pred-ref))
    r, _ = stats.pearsonr(pred, ref) if len(pred) > 2 else (np.nan, np.nan)
    icc = icc21(pred, ref); umb = UMBRAL_CLINICO.get(param, np.nan)
    pct = float(np.mean(np.abs(pred-ref) <= umb) * 100) if np.isfinite(umb) else np.nan
    return {"parametro": param, "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "Sesgo": round(bias, 4),
            "Pearson_r": round(r, 3) if np.isfinite(r) else None,
            "ICC21": round(icc, 3) if np.isfinite(icc) else None,
            "pct_dentro_umbral": round(pct, 1) if np.isfinite(pct) else None,
            "umbral_ref": umb, "N": len(pred)}


def grafica_mae_comparativa(df_res, modelos):
    cols = {"mediapipe": "#2E75B6", "yolo": "#C00000", "openpose": "#375623"}
    params = [p for p in PARAMETROS if p in df_res.parametro.values]
    fig, axes = plt.subplots(1, len(params), figsize=(3.5*len(params), 5))
    if len(params) == 1: axes = [axes]
    for ax, param in zip(axes, params):
        sub = df_res[df_res.parametro == param]
        vals = []
        for m in modelos:
            row = sub[sub.modelo == m]
            vals.append(float(row.MAE.values[0]) if not row.empty else 0.0)
        umb = UMBRAL_CLINICO.get(param)
        ax.bar(modelos, vals, color=[cols.get(m, "#888") for m in modelos],
               width=0.55, edgecolor="white")
        if umb:
            ax.axhline(umb, color="orange", lw=1.5, ls="--", label=f"Umbral {umb}")
            ax.legend(fontsize=8)
        ax.set_title(param.replace("_", "\n"), fontsize=9, fontweight="bold")
        ax.set_ylabel("MAE", fontsize=8)
        lim = max(max(vals)*1.35 if vals else 0.1, umb*1.5 if umb else 0.1)
        ax.set_ylim(0, lim)
        for bar, v in zip(ax.patches, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+lim*0.02,
                    f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("MAE -- Vista Sagital -- vs Vicon GPJATK", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / "comparativa_MAE_v3.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Grafica comparativa: {out.name}")


def bland_altman_plot(pred, ref, param, modelo):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    m = (pred+ref)/2; d = pred-ref; md = np.mean(d); sd = np.std(d, ddof=1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(m, d, alpha=0.6, color="#1F4E79", s=30, zorder=3)
    ax.axhline(md, color="red", lw=1.5, ls="-", label=f"Sesgo: {md:.3f}")
    ax.axhline(md+1.96*sd, color="darkorange", lw=1, ls="--", label=f"+1.96 SD: {md+1.96*sd:.3f}")
    ax.axhline(md-1.96*sd, color="darkorange", lw=1, ls="--", label=f"-1.96 SD: {md-1.96*sd:.3f}")
    ax.set_xlabel("Media (pred + ref) / 2", fontsize=9)
    ax.set_ylabel("Diferencia (pred - ref)", fontsize=9)
    ax.set_title(f"Bland-Altman | {modelo} | {param}", fontsize=9)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / f"bland_altman_v3_{modelo}_{param}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()


EXTRACTORES = {"mediapipe": extraer_mediapipe, "yolo": extraer_yolo, "openpose": extraer_openpose}


def main(n_videos=None, modelos_sel=None, camara="c1"):
    video_dir = SAGITAL_C1 if camara == "c1" else SAGITAL_C3
    videos = sorted(video_dir.glob("*.avi"))
    if n_videos: videos = videos[:n_videos]

    modelos = list(EXTRACTORES.keys()) if (modelos_sel is None or modelos_sel == "todos") else [modelos_sel]

    print(f"\n{'='*65}")
    print(f"  Validacion parametros sagital -- {len(videos)} videos -- camara {camara.upper()}")
    print(f"  Modelos: {modelos}")
    print(f"{'='*65}\n")

    filas_detalle = []; filas_resumen = []

    for modelo in modelos:
        extractor = EXTRACTORES[modelo]
        pred_por_param = {p: [] for p in PARAMETROS}
        gt_por_param = {p: [] for p in PARAMETROS}
        print(f"\n--- Modelo: {modelo.upper()} ---")
        ok = err_det = err_gt = 0

        for video_path in videos:
            nombre = video_path.stem
            seq = re.sub(r"_c[1-4]$", "", nombre, flags=re.IGNORECASE)
            print(f"  {nombre} ", end="", flush=True)
            gt = leer_vicon(seq)
            if gt is None:
                print("[sin GT]"); err_gt += 1; continue
            try:
                frames = extractor(video_path)
            except Exception as e:
                print(f"[ERROR det: {e}]"); err_det += 1; continue
            if not frames:
                print("[sin frames]"); err_det += 1; continue
            pred = calcular_parametros_sagital(frames)
            if not pred:
                print("[sin ciclos]"); err_det += 1; continue
            print(f"OK  ciclo={pred.get('tiempo_ciclo_s','?')}s  cad={pred.get('cadencia_pasos_min','?')}")
            ok += 1

            fila = {"video": nombre, "modelo": modelo, "camara": camara}
            for p in PARAMETROS:
                fila[f"{p}_pred"] = pred.get(p); fila[f"{p}_gt"] = gt.get(p)
                fila[f"err_{p}"] = (abs(pred[p]-gt[p]) if pred.get(p) is not None and gt.get(p) is not None else None)
                if pred.get(p) is not None and gt.get(p) is not None:
                    pred_por_param[p].append(pred[p]); gt_por_param[p].append(gt[p])
            fila["n_ciclos"] = pred.get("n_ciclos", 0)
            filas_detalle.append(fila)

        print(f"\n  Procesados: {ok} OK | {err_det} sin deteccion | {err_gt} sin GT")

        for p in PARAMETROS:
            if len(pred_por_param[p]) < 3: continue
            met = calcular_metricas(pred_por_param[p], gt_por_param[p], p)
            met["modelo"] = modelo; met["camara"] = camara
            met["N"] = len(pred_por_param[p])
            filas_resumen.append(met)
            bland_altman_plot(pred_por_param[p], gt_por_param[p], p, modelo)

    if filas_detalle:
        pd.DataFrame(filas_detalle).to_csv(RESULTS_DIR / "temporal_detalle_v3.csv", index=False)
        print(f"\n  Detalle: temporal_detalle_v3.csv")

    if filas_resumen:
        df_res = pd.DataFrame(filas_resumen)
        df_res.to_csv(RESULTS_DIR / "temporal_resumen_v3.csv", index=False)
        print(f"  Resumen: temporal_resumen_v3.csv")
        print(f"\n{'='*65}")
        print("  RESUMEN DE ERRORES (algoritmo sagital)")
        print(f"{'='*65}")
        cols = ["parametro", "modelo", "MAE", "Pearson_r", "ICC21", "pct_dentro_umbral", "N"]
        print(df_res[cols].to_string(index=False))
        print(f"{'='*65}")
        grafica_mae_comparativa(df_res, modelos)

    print(f"\nResultados en: {RESULTS_DIR}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=int, default=None)
    p.add_argument("--modelo", type=str, default="todos",
                   choices=["mediapipe", "yolo", "openpose", "todos"])
    p.add_argument("--camara", type=str, default="c1", choices=["c1", "c3"])
    args = p.parse_args()
    main(args.videos, args.modelo, args.camara)
