"""
rutas_resultados.py
===================
Centraliza las rutas de salida de la validacion.

ESTRUCTURA:
  resultados_validacion/
  |- C1C3_sagital/                  <- camaras sagitales (C1/C3)
  |  |- 01_extraccion_temporal/        (comparable con Stenum et al.)
  |  |  |- v1_sin_fix/
  |  |  \- v2_con_fix/
  |  \- 02_deteccion_keypoints/
  |
  |- C2C4_frontal/                  <- camaras frontales (C2/C4)
  |  |- 01_extraccion_temporal/
  |  |- 02_extraccion_espacial/
  |  |- 03_deteccion_keypoints/
  |  |- 04_comparativa_c2_vs_c4/
  |  \- 05_comparativa_modelos/
  |
  \- 06_videos_nph/                 <- aplicacion clinica
"""

from pathlib import Path

BASE = Path(__file__).resolve().parent / "resultados_validacion"

SAG = BASE / "C1C3_sagital"
FRO = BASE / "C2C4_frontal"

RUTAS = {
    "sagital_extraccion_v1":      SAG / "01_extraccion_temporal" / "v1_sin_fix",
    "sagital_extraccion_v2":      SAG / "01_extraccion_temporal" / "v2_con_fix",
    "sagital_deteccion":          SAG / "02_deteccion_keypoints",

    "frontal_extraccion_temporal": FRO / "01_extraccion_temporal",
    "frontal_extraccion_espacial": FRO / "02_extraccion_espacial",
    "frontal_deteccion":           FRO / "03_deteccion_keypoints",
    "frontal_c2_vs_c4":            FRO / "04_comparativa_c2_vs_c4",
    "frontal_comparativa_modelos": FRO / "05_comparativa_modelos",

    "videos_nph":                  BASE / "06_videos_nph",

    "extraccion_temporal_v1":     SAG / "01_extraccion_temporal" / "v1_sin_fix",
    "extraccion_temporal_v2":     SAG / "01_extraccion_temporal" / "v2_con_fix",
    "deteccion_keypoints":        SAG / "02_deteccion_keypoints",
}


def get_ruta(tipo: str) -> Path:
    """Devuelve la ruta de salida para un tipo de validacion y la crea si no existe."""
    if tipo not in RUTAS:
        raise ValueError(f"Tipo desconocido: '{tipo}'\nOpciones: {list(RUTAS.keys())}")
    ruta = RUTAS[tipo]
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta
