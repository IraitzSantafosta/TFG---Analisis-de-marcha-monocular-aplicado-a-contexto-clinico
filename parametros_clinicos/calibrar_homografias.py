"""
calibrar_homografias.py
========================
Calibracion manual por lotes de las homografias de los videos, para
convertir pixeles a centimetros reales sobre el plano del suelo.

Para cada video con keypoints JSON disponible:
  1. Muestra el frame inicial (navegable con flechas)
  2. El usuario hace 4 clics en las esquinas del perimetro de marcha:
       1: FONDO-IZQUIERDA   2: FONDO-DERECHA
       3: CERCA-DERECHA     4: CERCA-IZQUIERDA
       (FONDO = lejos de la camara, CERCA = junto a la camara)
  3. Introduce el tamano de las baldosas en cm
  4. Guarda la homografia (matriz H 3x3) en un JSON

TECLAS:
  Clic izquierdo   -> anadir punto (hasta 4)
  Z                -> deshacer ultimo punto
  <- / ->          -> frame anterior / siguiente
  ENTER            -> confirmar calibracion (con 4 puntos)
  N                -> marcar como NO APLICABLE (suelo no visible, etc.)
  S                -> saltar este video
  Q / ESC          -> guardar lo hecho y salir

NOTA: las rutas de datos apuntan a datos de pacientes que NO se distribuyen
con el repositorio. Ajustar al entorno propio.
"""

import cv2
import json
import numpy as np
from pathlib import Path

# ── CONFIG (ajustar al entorno propio) ─────────────────────────────────────
BASE            = Path(__file__).resolve().parent
KEYPOINTS_DIR   = BASE / "datos" / "yolo" / "keypoints_json"
FRAMES_DIR      = BASE / "datos" / "frames"
HOMOGRAFIAS_DIR = BASE / "datos" / "homografias"
HOMOGRAFIAS_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_SCALE = 0.35
# ───────────────────────────────────────────────────────────────────────────

puntos_clic  = []
img_display  = None
frame_actual = None


def json_a_carpeta(nombre_base):
    """Convierte el nombre del JSON al nombre de carpeta de frames."""
    return nombre_base.replace("_anonimizado", "").replace("_", "")


def cargar_frames(nombre_base):
    carpeta = FRAMES_DIR / json_a_carpeta(nombre_base)
    if not carpeta.exists():
        return []
    return sorted(carpeta.glob("frame_*.png"))


def redibujar(frame_img, puntos, instrucciones, escala):
    h0, w0 = frame_img.shape[:2]
    canvas = cv2.resize(frame_img, (int(w0*escala), int(h0*escala)))
    for i, txt in enumerate(instrucciones):
        y = 22 + i * 22
        cv2.putText(canvas, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(canvas, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,255), 1, cv2.LINE_AA)
    colores   = [(0,220,0), (0,200,255), (255,100,0), (200,0,255)]
    etiquetas = ["1:FONDO-IZQ", "2:FONDO-DER", "3:CERCA-DER", "4:CERCA-IZQ"]
    for j, p in enumerate(puntos):
        px, py = int(p[0]*escala), int(p[1]*escala)
        cv2.circle(canvas, (px, py), 8, colores[j], -1)
        cv2.putText(canvas, etiquetas[j], (px+10, py-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colores[j], 2)
        if j > 0:
            prev = (int(puntos[j-1][0]*escala), int(puntos[j-1][1]*escala))
            cv2.line(canvas, prev, (px, py), colores[j], 2)
    if len(puntos) == 4:
        p0 = (int(puntos[0][0]*escala), int(puntos[0][1]*escala))
        p3 = (int(puntos[3][0]*escala), int(puntos[3][1]*escala))
        cv2.line(canvas, p3, p0, colores[0], 2)
        cv2.putText(canvas, "ENTER=confirmar  Z=deshacer  N=no aplicable",
                    (10, canvas.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,220,0), 1)
    return canvas


def callback_raton(event, x, y, flags, param):
    global img_display, puntos_clic, frame_actual
    if event == cv2.EVENT_LBUTTONDOWN and len(puntos_clic) < 4:
        rx, ry = int(x/DISPLAY_SCALE), int(y/DISPLAY_SCALE)
        puntos_clic.append([rx, ry])
        img_display = redibujar(frame_actual, puntos_clic, param["instrucciones"], DISPLAY_SCALE)
        cv2.imshow("CALIBRACION", img_display)


def calibrar_video(nombre_base):
    global puntos_clic, img_display, frame_actual
    puntos_clic = []

    frames = cargar_frames(nombre_base)
    if not frames:
        print(f"  [AVISO] Sin frames en: {FRAMES_DIR / json_a_carpeta(nombre_base)}")
        return None

    idx_frame = 0
    frame_actual = cv2.imread(str(frames[idx_frame]))
    if frame_actual is None:
        print(f"  [ERROR] No se puede leer: {frames[idx_frame]}")
        return None

    instrucciones = [
        "Clic en 4 esquinas del PERIMETRO DE MARCHA:",
        "  1:FONDO-IZQ  2:FONDO-DER  3:CERCA-DER  4:CERCA-IZQ",
        "  (FONDO=lejos de camara  CERCA=junto a camara)",
        "  <-/-> frame  Z=deshacer  N=no aplicable  S=saltar  Q=salir",
    ]

    img_display = redibujar(frame_actual, puntos_clic, instrucciones, DISPLAY_SCALE)
    h_disp, w_disp = img_display.shape[:2]

    cv2.namedWindow("CALIBRACION", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("CALIBRACION", w_disp, h_disp)
    cv2.setMouseCallback("CALIBRACION", callback_raton, {"instrucciones": instrucciones})
    cv2.imshow("CALIBRACION", img_display)

    resultado = None
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord('z') and puntos_clic:
            puntos_clic.pop()
            img_display = redibujar(frame_actual, puntos_clic, instrucciones, DISPLAY_SCALE)
            cv2.imshow("CALIBRACION", img_display)
        elif k == 81 or k == (2424832 % 256):
            idx_frame = max(0, idx_frame - 1)
            frame_actual = cv2.imread(str(frames[idx_frame]))
            img_display = redibujar(frame_actual, puntos_clic, instrucciones, DISPLAY_SCALE)
            cv2.imshow("CALIBRACION", img_display)
        elif k == 83 or k == (2555904 % 256):
            idx_frame = min(len(frames)-1, idx_frame + 1)
            frame_actual = cv2.imread(str(frames[idx_frame]))
            img_display = redibujar(frame_actual, puntos_clic, instrucciones, DISPLAY_SCALE)
            cv2.imshow("CALIBRACION", img_display)
        elif k == 13 and len(puntos_clic) == 4:
            cv2.destroyWindow("CALIBRACION")
            print(f"\n  Video: {nombre_base}  frame: {frames[idx_frame].name}")
            try:
                ancho_cm = float(input("    Ancho de baldosa (cm): "))
                largo_cm = float(input("    Largo de baldosa (cm): "))
                n_ancho  = float(input("    Numero de baldosas de ANCHO (lateral): "))
                n_largo  = float(input("    Numero de baldosas de LARGO (profundidad): "))
            except ValueError:
                print("  [ERROR] Valor no numerico, saltando.")
                return None

            width_cm  = n_ancho * ancho_cm
            height_cm = n_largo * largo_cm
            src = np.array(puntos_clic, dtype='float32')
            dst = np.array([[0,0],[width_cm,0],[width_cm,height_cm],[0,height_cm]], dtype='float32')
            H, _ = cv2.findHomography(src, dst)
            if H is None:
                print("  [ERROR] No se pudo calcular la homografia.")
                return None
            resultado = {
                "video": nombre_base, "frame_usado": frames[idx_frame].name,
                "puntos_imagen": puntos_clic,
                "baldosa_ancho_cm": ancho_cm, "baldosa_largo_cm": largo_cm,
                "n_baldosas_ancho": n_ancho, "n_baldosas_largo": n_largo,
                "width_cm": width_cm, "height_cm": height_cm,
                "homografia_aplicable": True, "H": H.tolist(),
            }
            print(f"  OK  {width_cm:.0f} x {height_cm:.0f} cm")
            break
        elif k in (ord('n'), ord('N')):
            print("  -> Marcado como NO APLICABLE.")
            cv2.destroyWindow("CALIBRACION")
            return "NO_APLICABLE"
        elif k in (ord('s'), ord('S')):
            print("  -> Saltado.")
            cv2.destroyWindow("CALIBRACION")
            break
        elif k in (ord('q'), ord('Q'), 27):
            cv2.destroyWindow("CALIBRACION")
            return "SALIR"

    return resultado


def main():
    json_files = sorted(KEYPOINTS_DIR.glob("*_keypoints.json"))
    if not json_files:
        print(f"[ERROR] No se encontraron JSONs en: {KEYPOINTS_DIR}")
        return

    pendientes = []; ya_hechos = 0; no_aplicables = 0
    for jf in json_files:
        nombre_base = jf.stem.replace("_keypoints", "")
        out_json = HOMOGRAFIAS_DIR / (nombre_base + "_homografia.json")
        if out_json.exists():
            try:
                with open(out_json) as f:
                    data = json.load(f)
                if data.get("homografia_aplicable") == False:
                    no_aplicables += 1
                else:
                    ya_hechos += 1
            except Exception:
                ya_hechos += 1
        else:
            pendientes.append((jf, nombre_base))

    print(f"\n{'='*60}")
    print(f"  Calibracion de homografias")
    print(f"{'='*60}")
    print(f"  Total: {len(json_files)}  Ya calibrados: {ya_hechos}  "
          f"No aplicables: {no_aplicables}  Pendientes: {len(pendientes)}")
    print(f"{'='*60}\n")

    if not pendientes:
        print("  No hay videos pendientes.")
        return

    calibrados = 0; marcados_na = 0
    for i, (jf, nombre_base) in enumerate(pendientes):
        carpeta = json_a_carpeta(nombre_base)
        n_frames = len(list((FRAMES_DIR / carpeta).glob("frame_*.png"))) \
                   if (FRAMES_DIR / carpeta).exists() else 0
        print(f"  [{i+1}/{len(pendientes)}] {nombre_base}  ({n_frames} frames)")
        if n_frames == 0:
            print("  [AVISO] Sin frames -- saltando")
            continue

        resultado = calibrar_video(nombre_base)
        out_path = HOMOGRAFIAS_DIR / (nombre_base + "_homografia.json")

        if resultado == "SALIR":
            print(f"\n  Saliendo. {calibrados} calibrados esta sesion.")
            break
        elif resultado == "NO_APLICABLE":
            with open(out_path, "w") as f:
                json.dump({"video": nombre_base, "homografia_aplicable": False,
                           "motivo": "Suelo no visible o angulo inadecuado"}, f, indent=2)
            marcados_na += 1
        elif resultado is not None:
            with open(out_path, "w") as f:
                json.dump(resultado, f, indent=2)
            calibrados += 1
            print(f"  Guardado: {out_path.name}\n")

    print(f"\n  Sesion completada: {calibrados} nuevas, {marcados_na} no aplicables")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
