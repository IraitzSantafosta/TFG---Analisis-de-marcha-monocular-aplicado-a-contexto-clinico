"""
descargar_gpjatk.py
================================
Descarga y organiza el dataset publico GPJATK desde Zenodo, separando los
videos por camara segun el README del dataset:
  "the actor walks along a line joining cameras C2 and C4"
  => C2 y C4 son las camaras FRONTALES (el sujeto camina hacia/desde ellas)
  => C1 y C3 son las camaras SAGITALES (el sujeto pasa de lado)

Carpetas de salida:
  sagital_c1/   vista lateral izquierda  (comparable con Stenum et al.)
  sagital_c3/   vista lateral derecha
  frontal_c2/   sujeto camina HACIA la camara
  frontal_c4/   sujeto camina ALEJANDOSE de la camara

Requiere 7-Zip instalado para descomprimir.

USO:
  python descargar_gpjatk.py                   # descarga + organiza
  python descargar_gpjatk.py --solo-organizar  # solo reorganiza lo ya bajado
"""

import sys, shutil, argparse, requests, subprocess
from pathlib import Path
from tqdm import tqdm

ZENODO_RECORD_ID = "15130800"
ZENODO_API_URL   = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

SCRIPT_DIR   = Path(__file__).resolve().parent
DEST_DIR     = SCRIPT_DIR / "gpjatk"
RAW_DIR      = DEST_DIR / "raw_download"
DATASET_DIR  = DEST_DIR / "dataset"

SAGITAL_C1   = DEST_DIR / "sagital_c1"
SAGITAL_C3   = DEST_DIR / "sagital_c3"
FRONTAL_C2   = DEST_DIR / "frontal_c2"
FRONTAL_C4   = DEST_DIR / "frontal_c4"
MOCAP_DIR    = DEST_DIR / "mocap"

SEVENZIP_PATHS = [
    r"C:\Program Files\7-Zip\7z.exe",
    r"C:\Program Files (x86)\7-Zip\7z.exe",
]


def find_7zip():
    for p in SEVENZIP_PATHS:
        if Path(p).exists(): return p
    return shutil.which("7z")


def download_file(url, dest, desc):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [OK] Ya existe: {dest.name}"); return
    print(f"\n  Descargando: {desc}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc[:50]) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk); bar.update(len(chunk))
    print(f"  [OK] Descargado: {dest.name}")


def extract_7z(archive, dest, sevenzip):
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n  Extrayendo: {archive.name} -> {dest}")
    result = subprocess.run([sevenzip, "x", str(archive), f"-o{dest}", "-y"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] 7-Zip fallo:\n{result.stderr}"); sys.exit(1)
    print(f"  [OK] Extraido.")


def organizar_dataset():
    """Organiza los videos por camara (c1/c3 sagital, c2/c4 frontal)."""
    print("\n[3/4] Organizando videos por camara...")
    print("  C1/C3 = sagitales | C2/C4 = frontales (segun README dataset)")

    for d in [SAGITAL_C1, SAGITAL_C3, FRONTAL_C2, FRONTAL_C4, MOCAP_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    sequences_dir = DATASET_DIR / "Sequences"
    seq_dirs      = sorted([d for d in sequences_dir.iterdir() if d.is_dir()])
    print(f"  Secuencias encontradas: {len(seq_dirs)}")

    contadores = {"c1": 0, "c2": 0, "c3": 0, "c4": 0, "mocap": 0}
    destinos   = {"c1": SAGITAL_C1, "c2": FRONTAL_C2, "c3": SAGITAL_C3, "c4": FRONTAL_C4}

    for seq in seq_dirs:
        seq_name   = seq.name
        images_dir = seq / "Images"
        if images_dir.exists():
            for avi in images_dir.glob("*.avi"):
                stem = avi.stem.lower()
                for cam in ["c1", "c2", "c3", "c4"]:
                    if stem.startswith(cam):
                        dest = destinos[cam] / f"{seq_name}_{cam}.avi"
                        if not dest.exists():
                            shutil.copy2(avi, dest)
                        contadores[cam] += 1
                        break
        mocap_dir = seq / "MoCap"
        if mocap_dir.exists():
            dest_m = MOCAP_DIR / seq_name
            dest_m.mkdir(exist_ok=True)
            for f in mocap_dir.iterdir():
                dst = dest_m / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
            contadores["mocap"] += 1

    print(f"\n  Sagitales C1: {contadores['c1']} videos -> sagital_c1/")
    print(f"  FRONTALES C2: {contadores['c2']} videos -> frontal_c2/")
    print(f"  Sagitales C3: {contadores['c3']} videos -> sagital_c3/")
    print(f"  FRONTALES C4: {contadores['c4']} videos -> frontal_c4/")
    print(f"  MoCap:        {contadores['mocap']} secuencias -> mocap/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solo-organizar", action="store_true")
    args = parser.parse_args()

    print("="*65)
    print("  DESCARGA Y ORGANIZACION -- DATASET GPJATK")
    print("  C2 y C4 = FRONTALES | C1 y C3 = SAGITALES")
    print("="*65)

    if args.solo_organizar:
        organizar_dataset()
    else:
        sevenzip = find_7zip()
        if not sevenzip:
            print("[ERROR] 7-Zip no encontrado. winget install 7zip.7zip"); sys.exit(1)
        print(f"\n  7-Zip: {sevenzip}")

        print(f"\n[1/4] Consultando Zenodo {ZENODO_RECORD_ID}...")
        try:
            r     = requests.get(ZENODO_API_URL, timeout=30); r.raise_for_status()
            files = [{"key":f["key"],"url":f["links"]["self"],"size":f["size"]}
                     for f in r.json().get("files", [])]
        except Exception as e:
            print(f"[ERROR] Zenodo no accesible: {e}"); sys.exit(1)

        print(f"  {len(files)} archivos ({sum(f['size'] for f in files)/1024/1024/1024:.2f} GB)")
        print("\n[2/4] Descargando...")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for f in files:
            download_file(f["url"], RAW_DIR / f["key"], f["key"])

        archives = list(RAW_DIR.glob("*.7z")) + list(RAW_DIR.glob("*.zip"))
        if archives:
            print(f"\n  Extrayendo {len(archives)} archivo(s)...")
            for archive in sorted(archives):
                if not DATASET_DIR.exists() or not any(DATASET_DIR.iterdir()):
                    extract_7z(archive, DATASET_DIR, sevenzip)
                else:
                    print(f"  [OK] Dataset ya extraido.")

        organizar_dataset()

    print("\n" + "="*65 + "\n  LISTO\n" + "="*65)


if __name__ == "__main__":
    main()
