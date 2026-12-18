import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ORIGEM = RAIZ / "data" / "raw"
DESTINO = RAIZ / "data" / "resized"
LADO_MAX = 2500

# Rotacao manual, so para fotos que ainda saiam deitadas.
# Exemplo: "impresso_01": cv2.ROTATE_90_CLOCKWISE
ROTACOES = {
     "impresso1": cv2.ROTATE_90_CLOCKWISE,
     "impresso2": cv2.ROTATE_90_CLOCKWISE,
     "impresso3": cv2.ROTATE_90_CLOCKWISE,
}

DESTINO.mkdir(parents=True, exist_ok=True)

for caminho in sorted(ORIGEM.rglob("*")):
    if caminho.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue

    # Pillow le a foto e aplica a rotacao do EXIF automaticamente
    pil = Image.open(caminho)
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # rotacao manual, se voce pediu uma para esta foto
    if caminho.stem in ROTACOES:
        img = cv2.rotate(img, ROTACOES[caminho.stem])

    h, w = img.shape[:2]
    escala = LADO_MAX / max(h, w)
    if escala < 1:
        img = cv2.resize(img, (int(w * escala), int(h * escala)),
                         interpolation=cv2.INTER_AREA)

    saida = DESTINO / (caminho.stem + ".jpg")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    buf.tofile(str(saida))

    print(f"{caminho.name}: {w}x{h} -> {img.shape[1]}x{img.shape[0]}")