"""
generar_graficas_clinicas.py
================================
Genera las graficas clinicas del TFG a partir del CSV maestro de
parametros y de las senales 3D del tobillo.

Para cada paciente pareado genera:
  - Dashboard individual: barras de velocidad, base, cadencia, ciclo y
    fase de apoyo por momento clinico.
  - Senal 3D del tobillo superpuesta por momento.

Ademas genera las graficas resumen del TFG:
  - Boxplots por momento (un parametro por figura).

Rutas relativas al directorio del script (portable). Espera encontrar:
  ./resultados/parametros_clinicos_hnti.csv   (CSV maestro de parametros)
  ./pkls_paciente/<nombre>/frame_XXXX_0.pkl   (esqueletos 3D)
  ./etiquetas/<nombre>_labels.csv             (fases etiquetadas) o
  ./resultados/fases_predichas/pred_<nombre>.csv (fases predichas)

NOTA: los datos de pacientes no se distribuyen con el repositorio por
motivos de proteccion de datos.

USO:
  python generar_graficas_clinicas.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from pathlib import Path

BASE       = Path(__file__).resolve().parent
PKL_DIR    = BASE / "pkls_paciente"
LABEL_DIR  = BASE / "etiquetas"
PRED_DIR   = BASE / "resultados" / "fases_predichas"
RESULT_DIR = BASE / "resultados"
FIG_PAC    = RESULT_DIR / "graficas_pacientes"
FIG_PAC.mkdir(parents=True, exist_ok=True)
# Directorio donde copiar las figuras finales del TFG (ajustar si se desea)
FIGURAS    = RESULT_DIR / "figuras_tfg"
FIGURAS.mkdir(parents=True, exist_ok=True)

R_ANKLE = 11; L_ANKLE = 14; FPS_3D = 10.0

MOMENTOS = ["pre","postap","postiq6","postiq12","postiq24","postiq36"]
MOM_LABEL = {"pre":"Pre","postap":"Post-tap","postiq6":"6 meses","postiq12":"12 meses","postiq24":"24 meses","postiq36":"36 meses"}
MOM_COLOR = {"pre":"#C00000","postap":"#E36C09","postiq6":"#375623","postiq12":"#2E75B6","postiq24":"#7F7F7F","postiq36":"#534AB7"}


def cargar_datos():
    df = pd.read_csv(RESULT_DIR / "parametros_clinicos_hnti.csv")
    df.loc[df.velocidad_cm_s > 200, "velocidad_cm_s"] = np.nan
    return df

def cargar_fases(nombre):
    lp = LABEL_DIR / f"{nombre}_labels.csv"
    if lp.exists(): return pd.read_csv(lp)["fase"].values
    pp = PRED_DIR / f"pred_{nombre}.csv"
    if pp.exists(): return pd.read_csv(pp)["fase_pred"].values
    return None

def cargar_tobillo_3d(nombre):
    pkl_dir = PKL_DIR / nombre
    if not pkl_dir.exists(): return None, None
    pkls = sorted(pkl_dir.glob("frame_*_0.pkl"))
    if len(pkls) < 10: return None, None
    r_y, l_y = [], []
    for p in pkls:
        with open(p, "rb") as f:
            d = pickle.load(f)
        kp = d["pred_keypoints_3d"]
        r_y.append(kp[R_ANKLE, 1]); l_y.append(kp[L_ANKLE, 1])
    return np.array(r_y), np.array(l_y)


# ===========================================================================
# DASHBOARD INDIVIDUAL POR PACIENTE
# ===========================================================================

def fig_dashboard_paciente(pac, dp):
    """Un dashboard con barras + senal tobillo para un paciente."""
    dp = dp.sort_values("momento", key=lambda x: x.map({m:i for i,m in enumerate(MOMENTOS)}))
    moms = dp.momento.tolist()
    n_moms = len(moms)
    colors = [MOM_COLOR.get(m, "#888") for m in moms]
    labels = [MOM_LABEL.get(m, m) for m in moms]

    fig = plt.figure(figsize=(14, 8))

    params = [
        ("velocidad_cm_s", "Velocidad\n(cm/s)", None),
        ("base_cm", "Base apoyo\n(cm)", 20),
        ("cadencia_pasos_min", "Cadencia\n(pasos/min)", None),
        ("ciclo_s", "Ciclo\n(s)", None),
        ("fase_apoyo_pct", "Fase apoyo\n(%)", 65),
    ]

    for i, (col, ylabel, umbral) in enumerate(params):
        ax = fig.add_subplot(2, 5, i+1)
        vals = dp[col].values
        valid = ~pd.isna(vals)

        if valid.any():
            ax.bar(range(n_moms), [v if not np.isnan(v) else 0 for v in vals],
                   color=colors, alpha=0.8, edgecolor="white", linewidth=1.2)
            for j, v in enumerate(vals):
                if not np.isnan(v):
                    ax.text(j, v + (ax.get_ylim()[1]-ax.get_ylim()[0])*0.02,
                            f"{v:.1f}" if v < 100 else f"{v:.0f}",
                            ha="center", fontsize=8, fontweight="bold")
                else:
                    ax.text(j, 0.5, "N/A", ha="center", fontsize=7, color="gray")

            if umbral:
                ax.axhline(umbral, color="red", ls="--", lw=1, alpha=0.5)

        ax.set_xticks(range(n_moms))
        ax.set_xticklabels(labels, fontsize=7, rotation=30)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)

    ax_sig = fig.add_subplot(2, 1, 2)

    for idx, (_, row) in enumerate(dp.iterrows()):
        nombre = row.video
        r_y, l_y = cargar_tobillo_3d(nombre)
        fases = cargar_fases(nombre)
        if r_y is None or fases is None: continue

        n = min(len(fases), len(r_y))
        r_y = r_y[:n]; l_y = l_y[:n]; fases_n = fases[:n]

        mask_cam = fases_n == 2
        if mask_cam.sum() < 5: continue

        idx_cam = np.where(mask_cam)[0]
        ini, fin = idx_cam[0], idx_cam[-1]+1
        r_cam = r_y[ini:fin]; l_cam = l_y[ini:fin]

        gmin = min(r_cam.min(), l_cam.min())
        r_cam = r_cam - gmin; l_cam = l_cam - gmin

        r_s = uniform_filter1d(r_cam, size=3)
        l_s = uniform_filter1d(l_cam, size=3)

        t = np.arange(len(r_s)) / FPS_3D
        color = MOM_COLOR.get(row.momento, "#888")
        label = MOM_LABEL.get(row.momento, row.momento)

        ax_sig.plot(t, r_s, color=color, lw=1.8, alpha=0.8, label=f"{label} (D)", ls="-")
        ax_sig.plot(t, l_s, color=color, lw=1.2, alpha=0.5, ls="--")

    ax_sig.set_xlabel("Tiempo durante fase 'Caminando' (s)", fontsize=10)
    ax_sig.set_ylabel("Altura tobillo (m)", fontsize=10)
    ax_sig.legend(fontsize=8, ncol=max(n_moms,1), loc="upper right")
    ax_sig.yaxis.grid(True, alpha=0.3); ax_sig.set_axisbelow(True)
    ax_sig.set_title("Senal 3D del tobillo durante la marcha -- comparacion entre momentos",
                     fontsize=10, fontweight="bold")

    fig.suptitle(f"Paciente {pac} -- Evolucion clinica",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()

    dst = FIG_PAC / f"dashboard_{pac}.png"
    plt.savefig(dst, dpi=180, bbox_inches="tight")
    plt.close()
    return dst


# ===========================================================================
# SENAL DE TOBILLO DETALLADA (solo marcha, por momento)
# ===========================================================================

def fig_tobillo_detalle(pac, dp):
    """Senal de tobillo ampliada con HS marcados por momento."""
    dp = dp.sort_values("momento", key=lambda x: x.map({m:i for i,m in enumerate(MOMENTOS)}))
    n_moms = len(dp)

    fig, axes = plt.subplots(n_moms, 1, figsize=(14, 3*n_moms), sharex=False)
    if n_moms == 1: axes = [axes]

    for idx, ((_, row), ax) in enumerate(zip(dp.iterrows(), axes)):
        nombre = row.video
        r_y, l_y = cargar_tobillo_3d(nombre)
        fases = cargar_fases(nombre)
        if r_y is None or fases is None:
            ax.text(0.5, 0.5, "Sin datos 3D", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="gray")
            continue

        n = min(len(fases), len(r_y))
        r_y = r_y[:n]; fases_n = fases[:n]

        mask_cam = fases_n == 2
        if mask_cam.sum() < 5: continue

        idx_cam = np.where(mask_cam)[0]
        ini, fin = idx_cam[0], idx_cam[-1]+1
        r_cam = r_y[ini:fin]

        gmin = r_cam.min()
        r_cam = r_cam - gmin
        r_s = uniform_filter1d(r_cam, size=3)
        t = np.arange(len(r_s)) / FPS_3D

        color = MOM_COLOR.get(row.momento, "#888")
        ax.plot(t, r_s, color=color, lw=2)
        ax.fill_between(t, 0, r_s, color=color, alpha=0.1)

        dist_min = int(FPS_3D * 0.45)
        prom = max(np.std(r_s) * 0.15, 0.005)
        peaks, _ = find_peaks(r_s, distance=dist_min, prominence=prom)
        if len(peaks) > 0:
            ax.scatter(t[peaks], r_s[peaks], marker="v", s=100, c="black",
                       zorder=5, label=f"HS (n={len(peaks)})")
            for i in range(len(peaks)-1):
                ciclo = (peaks[i+1]-peaks[i])/FPS_3D
                mid_t = t[(peaks[i]+peaks[i+1])//2]
                mid_y = r_s.max() * 1.05
                ax.text(mid_t, mid_y, f"{ciclo:.2f}s", ha="center",
                        fontsize=7, color="#555")

        mom_label = MOM_LABEL.get(row.momento, row.momento)
        info = ""
        if pd.notna(row.velocidad_cm_s): info += f"  v={row.velocidad_cm_s:.0f} cm/s"
        if pd.notna(row.cadencia_pasos_min): info += f"  cad={row.cadencia_pasos_min:.0f} p/min"
        if pd.notna(row.base_cm): info += f"  base={row.base_cm:.1f} cm"

        ax.set_title(f"{mom_label}{info}", fontsize=10, fontweight="bold",
                     color=color, loc="left")
        ax.set_ylabel("Altura (m)", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)

    axes[-1].set_xlabel("Tiempo durante marcha (s)", fontsize=10)

    fig.suptitle(f"Paciente {pac} -- Patron de marcha por momento clinico",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()

    dst = FIG_PAC / f"tobillo_{pac}.png"
    plt.savefig(dst, dpi=180, bbox_inches="tight")
    plt.close()
    return dst


# ===========================================================================
# BOXPLOTS POR MOMENTO (resumen general -- un parametro por figura)
# ===========================================================================

def fig_boxplot_individual(df, col, ylabel, titulo, nombre_fig, umbral=None):
    fig, ax = plt.subplots(figsize=(8, 5))

    moms_con_datos = []; data = []
    for m in MOMENTOS:
        vals = df[df.momento==m][col].dropna().values
        if len(vals) > 0:
            data.append(vals); moms_con_datos.append(m)

    if not data:
        plt.close(); return

    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", linewidth=2))
    for patch, m in zip(bp["boxes"], moms_con_datos):
        patch.set_facecolor(MOM_COLOR.get(m,"#888")); patch.set_alpha(0.75)

    for i, (d, m) in enumerate(zip(data, moms_con_datos), 1):
        x = np.random.normal(i, 0.08, size=len(d))
        ax.scatter(x, d, s=25, alpha=0.6, color=MOM_COLOR.get(m,"#888"),
                   edgecolors="white", linewidths=0.5, zorder=3)

    ax.set_xticklabels([f"{MOM_LABEL[m]}\n(n={len(d)})"
                        for m, d in zip(moms_con_datos, data)], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(titulo, fontsize=12, fontweight="bold")

    if umbral:
        ax.axhline(umbral, color="red", ls="--", lw=1.5, alpha=0.5,
                   label=f"Umbral: {umbral}")
        ax.legend(fontsize=9)

    ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
    plt.tight_layout()

    for dst in [RESULT_DIR / nombre_fig, FIGURAS / nombre_fig]:
        plt.savefig(dst, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  OK  {nombre_fig}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    df = cargar_datos()

    pacs_pre = set(df[df.momento=="pre"].paciente_id)
    pacs_post = set(df[df.momento!="pre"].paciente_id)
    pareados = sorted(pacs_pre & pacs_post)

    print(f"\n{'='*60}")
    print(f"  GENERANDO GRAFICAS CLINICAS")
    print(f"  {len(pareados)} pacientes pareados")
    print(f"{'='*60}\n")

    print("  --- Dashboards por paciente ---")
    for pac in pareados:
        dp = df[df.paciente_id == pac]
        fig_dashboard_paciente(pac, dp)
        print(f"  OK  dashboard_{pac}.png  ({len(dp)} momentos)")

    print("\n  --- Senal tobillo por paciente ---")
    for pac in pareados:
        dp = df[df.paciente_id == pac]
        if len(dp) >= 2:
            fig_tobillo_detalle(pac, dp)
            print(f"  OK  tobillo_{pac}.png  ({len(dp)} momentos)")

    print("\n  --- Boxplots por parametro ---")
    fig_boxplot_individual(df, "velocidad_cm_s", "Velocidad (cm/s)",
        "Velocidad de marcha por momento clinico", "boxplot_velocidad.png")
    fig_boxplot_individual(df, "base_cm", "Base de apoyo (cm)",
        "Base de sustentacion por momento clinico", "boxplot_base.png", umbral=20)
    fig_boxplot_individual(df, "cadencia_pasos_min", "Cadencia (pasos/min)",
        "Cadencia por momento clinico", "boxplot_cadencia.png")
    fig_boxplot_individual(df, "ciclo_s", "Tiempo de ciclo (s)",
        "Tiempo de ciclo por momento clinico", "boxplot_ciclo.png")
    fig_boxplot_individual(df, "fase_apoyo_pct", "Fase de apoyo (%)",
        "Fase de apoyo por momento clinico", "boxplot_fase_apoyo.png", umbral=65)

    print(f"\n{'='*60}")
    print(f"  COMPLETADO")
    print(f"  Dashboards:   {FIG_PAC}")
    print(f"  Boxplots:     {FIGURAS}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
