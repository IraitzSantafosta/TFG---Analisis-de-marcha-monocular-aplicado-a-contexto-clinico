"""
inspeccionar_pkl.py
===================
Muestra la estructura de un PKL de esqueleto 3D (salida de HMR2 /
4D-Humans) para inspeccionar que campos contiene: keypoints 3D,
parametros SMPL, traslacion de camara, etc.

Uso:
  python inspeccionar_pkl.py --pkl ruta/al/frame_0050_0.pkl
"""
import pickle
import argparse
import numpy as np
from pathlib import Path


def inspeccionar(pkl_path):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)

    print("="*60)
    print("CLAVES DEL PKL:")
    print("="*60)
    for k in d.keys():
        v = d[k]
        if hasattr(v, "shape"):
            print(f"  {k:30s} -> array shape {v.shape}, dtype {v.dtype}")
        elif isinstance(v, (int, float)):
            print(f"  {k:30s} -> {v}")
        elif isinstance(v, (list, tuple)):
            print(f"  {k:30s} -> {type(v).__name__} len {len(v)}")
        else:
            print(f"  {k:30s} -> {type(v).__name__}")

    print("\n" + "="*60)
    print("CAMPOS RELEVANTES PARA POSICION GLOBAL:")
    print("="*60)
    for campo in ["pred_cam_t", "pred_cam_t_full", "camera_translation",
                  "pred_cam", "transl", "global_orient", "pred_vertices",
                  "pred_keypoints_3d", "pred_smpl_params"]:
        if campo in d:
            v = d[campo]
            if hasattr(v, "shape"):
                print(f"  {campo}: shape {v.shape}")
                if v.size <= 12:
                    print(f"     valores: {np.array(v).flatten()}")
            else:
                print(f"  {campo}: {type(v).__name__} -> {v}")

    if "pred_smpl_params" in d:
        print("\n  pred_smpl_params contiene:")
        for k2, v2 in d["pred_smpl_params"].items():
            if hasattr(v2, "shape"):
                print(f"     {k2}: shape {v2.shape}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pkl", required=True, help="Ruta al fichero .pkl a inspeccionar")
    args = p.parse_args()
    inspeccionar(Path(args.pkl))
