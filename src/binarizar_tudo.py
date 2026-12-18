import cv2
from pathlib import Path
from preprocessamento import abrir, salvar, binarizar

RAIZ = Path(__file__).resolve().parent.parent
ORIGEM = RAIZ / "data" / "resized"
DESTINO = RAIZ / "data" / "processed"
DESTINO.mkdir(parents=True, exist_ok=True)

for caminho in sorted(ORIGEM.glob("*.jpg")):
    img = abrir(caminho)
    if img is None:
        print("nao consegui abrir:", caminho.name)
        continue

    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binaria = binarizar(cinza)

    salvar(DESTINO / (caminho.stem + "_bin.png"), binaria)
    print("ok:", caminho.name)