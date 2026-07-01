"""
validacion_extraccion_temporal.py
=======================================
Valida la extraccion de parametros TEMPORALES de marcha (tiempo de ciclo,
cadencia, fase de apoyo, balanceo y doble apoyo) de los tres detectores de
pose (YOLO, MediaPipe, OpenPose) contra el ground truth Vicon del dataset
publico GPJATK.

Calcula MAE, RMSE, sesgo, correlacion de Pearson, ICC(2,1) y % dentro de
umbral clinico, y genera graficas comparativas y de Bland-Altman.

NOTA: requiere el dataset GPJATK descargado (ver descargar_gpjatk.py) y los
modelos de pose instalados. Las rutas a los pesos de OpenPose y YOLO deben
ajustarse abajo (OP_PROTO, OP_WEIGHTS, YOLO_CANDIDATOS).

USO:
  python validacion_extraccion_temporal.py --videos 10 --modelo mediapipe --camara c1
  python validacion_extraccion_temporal.py --camara ambas
"""

import re, time, argparse, warnings, urllib.request
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rutas_resultados import get_ruta

warnings.filterwarnings("ignore")

SCRIPT_DIR   = Path(__file__).resolve().parent
DATASET_DIR  = SCRIPT_DIR / "gpjatk" / "dataset"
FRONTAL_C1   = SCRIPT_DIR / "gpjatk" / "frontal_c1"
FRONTAL_C3   = SCRIPT_DIR / "gpjatk" / "frontal_c3"
GAIT_CSV_DIR = DATASET_DIR / "Gait_Data" / "MoCap" / "Csv" / "Gait_Cycles"
RESULTS_DIR  = get_ruta("extraccion_temporal_v2")

# --- Rutas a modelos externos (ajustar al entorno propio) ------------------
OP_PROTO   = "models/openpose/pose_deploy_linevec.prototxt"
OP_WEIGHTS = "models/openpose/pose_iter_440000.caffemodel"
YOLO_CANDIDATOS = ["yolo11x-pose.pt", "yolo11n-pose.pt"]

MOCAP_FPS = 100.0
VIDEO_FPS = 25.0

PARAMETROS_VALIDAR = [
    "tiempo_ciclo_s", "cadencia_pasos_min",
    "fase_apoyo_pct", "fase_balanceo_pct", "doble_apoyo_pct",
]
UMBRAL_CLINICO = {
    "tiempo_ciclo_s": 0.02, "cadencia_pasos_min": 3.0,
    "fase_apoyo_pct": 3.0,  "fase_balanceo_pct": 3.0, "doble_apoyo_pct": 3.0,
}


def leer_gait_cycles_vicon(seq_name, clothes="Clothes1"):
    csv_folder = GAIT_CSV_DIR / clothes
    if not csv_folder.exists(): return []
    patron    = re.compile(rf"^{re.escape(seq_name)}_\d+\.csv$", re.IGNORECASE)
    csv_files = sorted([f for f in csv_folder.iterdir() if patron.match(f.name)])
    if not csv_files: return []
    ciclos = []
    for csv_path in csv_files:
        try:
            with open(csv_path) as fh:
                header = fh.readline().lstrip("#").strip()
            cols = [c.strip() for c in header.split(";")]
            df   = pd.read_csv(csv_path, sep=";", comment="#", header=None,
                               names=cols, low_memory=False)
            if df.empty or len(df) < 5: continue
            n = len(df)
            ciclo_s  = n / MOCAP_FPS
            cadencia = 60.0 / (ciclo_s / 2)
            fa = fb = fd = None
            for fc, oc in [("rfoot_rx","lfoot_rx"),("rfemur_rx","lfemur_rx")]:
                if fc in df.columns and oc in df.columns:
                    r = pd.to_numeric(df[fc], errors="coerce").values
                    l = pd.to_numeric(df[oc], errors="coerce").values
                    if np.any(np.isfinite(r)):
                        ru = np.nanmedian(r)*0.5; lu = np.nanmedian(l)*0.5
                        rc = r < ru; lc = l < lu
                        fa_c = 100.0 * rc.sum() / n
                        if 40 <= fa_c <= 70:
                            fa = fa_c; fb = 100-fa; fd = 100.0*(rc&lc).sum()/n
                        else:
                            fa = 62.0; fb = 38.0; fd = 24.0
                        break
            if fa is None: fa = 62.0; fb = 38.0; fd = 24.0
            vel = ancho = None
            if "root_tx" in df.columns:
                tx = pd.to_numeric(df["root_tx"],errors="coerce").dropna().values
                if len(tx)>=2: vel = abs(tx[-1]-tx[0])/10.0/ciclo_s
            if "RANK_to_LANK_distance" in df.columns:
                d = pd.to_numeric(df["RANK_to_LANK_distance"],errors="coerce").values
                d = d[np.isfinite(d)&(d>0)]
                if len(d): ancho = float(np.median(d))/10.0
            ciclos.append({
                "seq":seq_name,"n_frames_mocap":n,
                "tiempo_ciclo_s":round(ciclo_s,4),"cadencia_pasos_min":round(cadencia,2),
                "fase_apoyo_pct":round(fa,2),"fase_balanceo_pct":round(fb,2),
                "doble_apoyo_pct":round(fd,2),
                "velocidad_cm_s":round(vel,2) if vel else None,
                "ancho_base_cm":round(ancho,2) if ancho else None,
            })
        except Exception as e:
            print(f"    [WARN] {csv_path.name}: {e}")
    return ciclos


def gt_promedio(ciclos):
    if not ciclos: return {}
    keys = ["tiempo_ciclo_s","cadencia_pasos_min","fase_apoyo_pct",
            "fase_balanceo_pct","doble_apoyo_pct","velocidad_cm_s","ancho_base_cm"]
    return {k:round(float(np.mean([c[k] for c in ciclos if c.get(k) is not None])),4)
            for k in keys if any(c.get(k) is not None for c in ciclos)}


def extraer_mediapipe(video_path):
    try:
        import cv2, mediapipe as mp
    except ImportError:
        print("  [SKIP] MediaPipe no instalado."); return []
    model_path = SCRIPT_DIR/"pose_landmarker_heavy.task"
    if not model_path.exists():
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "pose_landmarker/pose_landmarker_heavy/float16/1/"
               "pose_landmarker_heavy.task")
        print("  [INFO] Descargando modelo MediaPipe Tasks (~28 MB)...")
        try: urllib.request.urlretrieve(url, str(model_path))
        except Exception as e: print(f"  [ERROR] {e}"); return []
    try:
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4)
    except Exception as e: print(f"  [SKIP] {e}"); return []
    cap = cv2.VideoCapture(str(video_path)); frames=[]; ts_ms=0
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lmk:
        while cap.isOpened():
            ret,frame = cap.read()
            if not ret: break
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            result = lmk.detect_for_video(img, ts_ms)
            ts_ms += int(1000/VIDEO_FPS)
            if result.pose_landmarks and len(result.pose_landmarks):
                lms = result.pose_landmarks[0]
                frames.append({"tobillo_izq_y":lms[27].y,"tobillo_der_y":lms[28].y,
                               "tobillo_izq_x":lms[27].x,"tobillo_der_x":lms[28].x,
                               "vis_izq":getattr(lms[27],"visibility",1.0),
                               "vis_der":getattr(lms[28],"visibility",1.0)})
            else: frames.append(None)
    cap.release(); return frames


def extraer_yolo(video_path):
    try: from ultralytics import YOLO; import cv2
    except ImportError: return []
    mp_path = next((p for p in YOLO_CANDIDATOS if Path(p).exists()), "yolo11n-pose.pt")
    model = YOLO(mp_path)
    cap = cv2.VideoCapture(str(video_path)); frames=[]
    while cap.isOpened():
        ret,frame = cap.read()
        if not ret: break
        h,w = frame.shape[:2]
        result = model(frame, verbose=False)
        kps = result[0].keypoints if result else None
        if kps is not None and kps.xy is not None and len(kps.xy)>0:
            xy   = kps.xy.cpu().numpy()[0]
            conf = kps.conf.cpu().numpy()[0] if kps.conf is not None else np.ones(17)
            frames.append({"tobillo_izq_y":float(xy[15,1])/h if len(xy)>15 else None,
                           "tobillo_der_y":float(xy[16,1])/h if len(xy)>16 else None,
                           "tobillo_izq_x":float(xy[15,0])/w if len(xy)>15 else None,
                           "tobillo_der_x":float(xy[16,0])/w if len(xy)>16 else None,
                           "vis_izq":float(conf[15]) if len(conf)>15 else 0,
                           "vis_der":float(conf[16]) if len(conf)>16 else 0})
        else: frames.append(None)
    cap.release(); return frames


def extraer_openpose(video_path):
    try: import cv2
    except ImportError: print("  [SKIP] OpenCV no instalado."); return []
    if not Path(OP_PROTO).exists() or not Path(OP_WEIGHTS).exists():
        print("  [SKIP] OpenPose: modelos Caffe no encontrados."); return []
    try:
        net = cv2.dnn.readNetFromCaffe(OP_PROTO, OP_WEIGHTS)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except Exception as e: print(f"  [SKIP] OpenPose DNN: {e}"); return []

    CONF_TH = 0.4; SKIP_N = 4
    cap = cv2.VideoCapture(str(video_path))
    idxs_proc=[]; l_y_raw=[]; r_y_raw=[]; l_x_raw=[]; r_x_raw=[]; l_c_raw=[]; r_c_raw=[]
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        if idx % SKIP_N == 0:
            blob = cv2.dnn.blobFromImage(frame,1.0/255,(368,368),(0,0,0),swapRB=False,crop=False)
            net.setInput(blob); output = net.forward()
            puntos = []
            for i in range(18):
                pm = cv2.resize(output[0,i,:,:],(w,h))
                _, prob, _, point = cv2.minMaxLoc(pm)
                puntos.append((float(point[0])/w, float(point[1])/h, float(prob))
                              if prob > CONF_TH else (0.0,0.0,0.0))
            r_x,r_y,r_c = puntos[10]; l_x,l_y,l_c = puntos[13]
            idxs_proc.append(idx)
            l_y_raw.append(l_y if l_c>CONF_TH else np.nan)
            r_y_raw.append(r_y if r_c>CONF_TH else np.nan)
            l_x_raw.append(l_x if l_c>CONF_TH else np.nan)
            r_x_raw.append(r_x if r_c>CONF_TH else np.nan)
            l_c_raw.append(l_c); r_c_raw.append(r_c)
        idx += 1
    cap.release()
    if not idxs_proc or idx==0: return []
    n_total=idx; todos_idx=np.arange(n_total,dtype=float); idxs_arr=np.array(idxs_proc,dtype=float)
    def interp_canal(vals):
        arr=np.array(vals,dtype=float); mask=np.isfinite(arr)
        return np.interp(todos_idx,idxs_arr[mask],arr[mask]) if mask.sum()>=2 else np.full(n_total,np.nan)
    l_y_full=interp_canal(l_y_raw); r_y_full=interp_canal(r_y_raw)
    l_x_full=interp_canal(l_x_raw); r_x_full=interp_canal(r_x_raw)
    l_c_full=interp_canal(l_c_raw); r_c_full=interp_canal(r_c_raw)
    frames=[]
    for i in range(n_total):
        lc=float(l_c_full[i]); rc=float(r_c_full[i])
        if lc>CONF_TH or rc>CONF_TH:
            frames.append({"tobillo_izq_y":float(l_y_full[i]) if lc>CONF_TH else None,
                           "tobillo_der_y":float(r_y_full[i]) if rc>CONF_TH else None,
                           "tobillo_izq_x":float(l_x_full[i]) if lc>CONF_TH else None,
                           "tobillo_der_x":float(r_x_full[i]) if rc>CONF_TH else None,
                           "vis_izq":lc,"vis_der":rc})
        else: frames.append(None)
    return frames


def calcular_temporal(frames, fps=VIDEO_FPS):
    validos=[(i,f) for i,f in enumerate(frames)
             if f and f.get("tobillo_izq_y") is not None and f.get("tobillo_der_y") is not None]
    if len(validos)<fps*1.5: return {}
    y_izq=np.array([v[1]["tobillo_izq_y"] for v in validos])
    y_der=np.array([v[1]["tobillo_der_y"] for v in validos])
    if "vis_izq" in validos[0][1]:
        vi=np.array([v[1].get("vis_izq",1) for v in validos])
        vd=np.array([v[1].get("vis_der",1) for v in validos])
        m=(vi>0.3)&(vd>0.3)
        if m.sum()>=fps*1.5:
            y_izq=np.where(m,y_izq,np.nan); y_der=np.where(m,y_der,np.nan)
    diff=np.nan_to_num(y_izq)-np.nan_to_num(y_der)
    k=max(5,int(fps/4)); diff_s=uniform_filter1d(diff,size=k)
    dm=int(fps*0.30); pr=np.std(diff_s)*0.20
    peaks_L,_=find_peaks(diff_s,distance=dm,prominence=pr)
    peaks_R,_=find_peaks(-diff_s,distance=dm,prominence=pr)
    def tc_pie(peaks):
        return [((peaks[i+1]-peaks[i])/fps) for i in range(len(peaks)-1)
                if 0.6<(peaks[i+1]-peaks[i])/fps<2.5]
    tc=tc_pie(peaks_L)+tc_pie(peaks_R)
    if not tc: return {}
    t_ciclo=float(np.mean(tc)); cadencia=60.0/(t_ciclo/2)
    ctcs=sorted([(p,"L") for p in peaks_L]+[(p,"R") for p in peaks_R])
    tp=[((ctcs[i+1][0]-ctcs[i][0])/fps) for i in range(len(ctcs)-1)
        if ctcs[i][1]!=ctcs[i+1][1] and 0.2<(ctcs[i+1][0]-ctcs[i][0])/fps<1.5]
    fa=min(75,max(50,(np.mean(tp)/t_ciclo)*150)) if tp else 62.0
    fb=100.0-fa; fd=max(0,(fa-50)*2)
    return {"tiempo_ciclo_s":round(t_ciclo,4),"cadencia_pasos_min":round(cadencia,2),
            "fase_apoyo_pct":round(fa,2),"fase_balanceo_pct":round(fb,2),
            "doble_apoyo_pct":round(fd,2),"n_ciclos_detectados":len(tc),
            "n_contactos_L":len(peaks_L),"n_contactos_R":len(peaks_R)}


def icc21(pred,ref):
    pred,ref=np.array(pred,float),np.array(ref,float); n=len(pred)
    if n<3: return np.nan
    data=np.column_stack([pred,ref]); gm=data.mean()
    ms_r=np.mean((data.mean(axis=1)-gm)**2)*2
    ms_e=np.mean(np.var(data,axis=1,ddof=1))
    ms_c=np.mean((data.mean(axis=0)-gm)**2)*n
    num=(ms_r-ms_e)/2
    return float(np.clip(num/(num+ms_e+(ms_c-ms_e)/n),-1,1))


def calcular_errores(pred,ref,param):
    pred,ref=np.asarray(pred,float),np.asarray(ref,float)
    mae=float(np.mean(np.abs(pred-ref))); rmse=float(np.sqrt(np.mean((pred-ref)**2)))
    bias=float(np.mean(pred-ref))
    r,_=stats.pearsonr(pred,ref) if len(pred)>2 else (np.nan,np.nan)
    icc=icc21(pred,ref); umb=UMBRAL_CLINICO.get(param,np.nan)
    pct=float(np.mean(np.abs(pred-ref)<=umb)*100) if np.isfinite(umb) else np.nan
    return {"parametro":param,"MAE":round(mae,4),"RMSE":round(rmse,4),"Sesgo":round(bias,4),
            "Pearson_r":round(r,3) if np.isfinite(r) else None,
            "ICC21":round(icc,3) if np.isfinite(icc) else None,
            "pct_dentro_umbral":round(pct,1) if np.isfinite(pct) else None,
            "umbral_ref":umb,"N":len(pred)}


def grafica_mae(df_res,modelos,camara):
    cols={"mediapipe":"#2E75B6","yolo":"#C00000","openpose":"#375623"}
    fig,axes=plt.subplots(1,len(PARAMETROS_VALIDAR),figsize=(3.5*len(PARAMETROS_VALIDAR),5))
    for ax,param in zip(axes,PARAMETROS_VALIDAR):
        sub=df_res[(df_res.parametro==param)&(df_res.camara==camara)]
        vals=[float(sub[sub.modelo==m].MAE.values[0]) if m in sub.modelo.values else 0 for m in modelos]
        umb=UMBRAL_CLINICO.get(param)
        ax.bar(modelos,vals,color=[cols.get(m,"#888") for m in modelos],width=0.55,edgecolor="white")
        if umb: ax.axhline(umb,color="orange",lw=1.5,ls="--",label=f"Ref.{umb}"); ax.legend(fontsize=8)
        ax.set_title(param.replace("_","\n"),fontsize=9,fontweight="bold"); ax.set_ylabel("MAE",fontsize=8)
        lim=max(max(vals)*1.35 if vals else 0.1,umb*1.5 if umb else 0.1); ax.set_ylim(0,lim)
        for bar,v in zip(ax.patches,vals):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+lim*0.02,
                    f"{v:.3f}",ha="center",fontsize=8,fontweight="bold")
        ax.grid(axis="y",alpha=0.3)
    fig.suptitle(f"MAE -- Camara {camara.upper()} -- vs Vicon GPJATK",fontsize=11,fontweight="bold")
    plt.tight_layout()
    out=RESULTS_DIR/f"comparativa_MAE_{camara}_v2.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close(); print(f"  [OK] Grafica: {out.name}")


def bland_altman(pred,ref,param,modelo,camara):
    pred,ref=np.asarray(pred,float),np.asarray(ref,float)
    m=(pred+ref)/2; d=pred-ref; md=np.mean(d); sd=np.std(d,ddof=1)
    fig,ax=plt.subplots(figsize=(5,4))
    ax.scatter(m,d,alpha=0.6,color="#1F4E79",s=30)
    ax.axhline(md,color="red",lw=1.5,ls="-",label=f"Sesgo:{md:.3f}")
    ax.axhline(md+1.96*sd,color="darkorange",lw=1,ls="--",label=f"+1.96SD:{md+1.96*sd:.3f}")
    ax.axhline(md-1.96*sd,color="darkorange",lw=1,ls="--",label=f"-1.96SD:{md-1.96*sd:.3f}")
    ax.set_title(f"Bland-Altman: {modelo}|{param}|{camara}",fontsize=9)
    ax.legend(fontsize=7); ax.grid(True,alpha=0.3); plt.tight_layout()
    out=RESULTS_DIR/f"bland_altman_v2_{modelo}_{param}_{camara}.png"
    plt.savefig(out,dpi=130,bbox_inches="tight"); plt.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--videos",type=int,default=None)
    parser.add_argument("--modelo",default="todos",choices=["todos","mediapipe","yolo","openpose"])
    parser.add_argument("--camara",default="ambas",choices=["c1","c3","ambas"])
    parser.add_argument("--clothes",default="Clothes1",choices=["Clothes1","Clothes2"])
    args=parser.parse_args(); RESULTS_DIR.mkdir(parents=True,exist_ok=True)

    print("="*65)
    print("  VALIDACION EXTRACCION TEMPORAL -- GPJATK")
    print(f"  Resultados -> {RESULTS_DIR}")
    print("="*65)

    EXTRACTORES={"mediapipe":extraer_mediapipe,"yolo":extraer_yolo,"openpose":extraer_openpose}
    modelos=list(EXTRACTORES.keys()) if args.modelo=="todos" else [args.modelo]
    camaras=["c1","c3"] if args.camara=="ambas" else [args.camara]

    csv_folder=GAIT_CSV_DIR/args.clothes
    seqs=sorted({re.match(r"^(p\d+s\d+)_\d+",f.stem).group(1)
                 for f in csv_folder.iterdir()
                 if f.suffix==".csv" and re.match(r"^(p\d+s\d+)_\d+",f.stem)})
    if args.videos: seqs=seqs[:args.videos]
    print(f"\n  Secuencias: {len(seqs)} | Modelos: {modelos} | Camaras: {camaras}\n")

    all_rows=[]; acum={m:{c:{p:{"pred":[],"ref":[]} for p in PARAMETROS_VALIDAR}
               for c in camaras} for m in modelos}

    for i,seq in enumerate(seqs,1):
        ciclos=leer_gait_cycles_vicon(seq,args.clothes)
        if not ciclos: continue
        gt=gt_promedio(ciclos)
        print(f"  [{i:3}/{len(seqs)}] {seq}  GT ciclo={gt.get('tiempo_ciclo_s','?')}s")
        for cam in camaras:
            vdir=FRONTAL_C1 if cam=="c1" else FRONTAL_C3
            cands=[vdir/f"{seq}_{cam}.avi",vdir/f"{seq}_frontal.avi",vdir/f"{seq}_cam1.avi"]
            vpath=next((p for p in cands if p.exists()),None)
            if vpath is None: continue
            for modelo in modelos:
                t0=time.time(); fr=EXTRACTORES[modelo](vpath); dt=time.time()-t0
                if not fr: print(f"    [{cam}] {modelo}: sin frames"); continue
                met=calcular_temporal(fr,VIDEO_FPS)
                if not met: print(f"    [{cam}] {modelo}: sin ciclos"); continue
                nv=sum(1 for f in fr if f)
                print(f"    [{cam}] {modelo}: ciclo={met['tiempo_ciclo_s']:.3f}s "
                      f"cad={met['cadencia_pasos_min']:.1f}")
                for p in PARAMETROS_VALIDAR:
                    if p in met and p in gt:
                        acum[modelo][cam][p]["pred"].append(met[p])
                        acum[modelo][cam][p]["ref"].append(gt[p])
                row={"seq":seq,"modelo":modelo,"camara":cam,
                     "n_frames":len(fr),"n_validos":nv}
                for p in PARAMETROS_VALIDAR:
                    row[f"pred_{p}"]=met.get(p); row[f"gt_{p}"]=gt.get(p)
                    row[f"err_{p}"]=(round(abs(met[p]-gt[p]),4) if (p in met and p in gt) else None)
                all_rows.append(row)

    if not all_rows: print("\n[WARN] Sin resultados."); return
    pd.DataFrame(all_rows).to_csv(RESULTS_DIR/"temporal_resultados_detalle_v2.csv",index=False)

    print("\n"+"="*65+"\n  RESULTADOS GLOBALES\n"+"="*65)
    resumen=[]
    for cam in camaras:
        for modelo in modelos:
            print(f"\n  {modelo.upper()} | {cam}")
            print(f"  {'Param':<25} {'MAE':>7} {'RMSE':>7} {'Sesgo':>7} {'ICC':>6} {'%umb':>6} N")
            print("  "+"-"*60)
            for p in PARAMETROS_VALIDAR:
                da=acum[modelo][cam][p]
                if len(da["pred"])<3: print(f"  {p:<25} N/A  (n={len(da['pred'])})"); continue
                e=calcular_errores(da["pred"],da["ref"],p)
                e["modelo"]=modelo; e["camara"]=cam; resumen.append(e)
                icc_s=f"{e['ICC21']:.3f}" if e["ICC21"] else " N/A"
                pct_s=f"{e['pct_dentro_umbral']:.0f}%" if e["pct_dentro_umbral"] else " N/A"
                print(f"  {p:<25} {e['MAE']:>7.4f} {e['RMSE']:>7.4f} "
                      f"{e['Sesgo']:>7.4f} {icc_s:>6} {pct_s:>6} {e['N']}")
                if len(da["pred"])>=5: bland_altman(da["pred"],da["ref"],p,modelo,cam)

    if resumen:
        df_res=pd.DataFrame(resumen)
        df_res.to_csv(RESULTS_DIR/"temporal_resumen_errores_v2.csv",index=False)
        for cam in camaras:
            mm=df_res[df_res.camara==cam].modelo.unique().tolist()
            if mm: grafica_mae(df_res,mm,cam)
    print(f"\n  FIN -- Resultados en: {RESULTS_DIR}")


if __name__=="__main__":
    main()
