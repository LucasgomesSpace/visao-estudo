import cv2
import numpy as np


def abrir(caminho):
    """Abre uma imagem (funciona mesmo com acento no caminho)."""
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def salvar(caminho, img):
    """Salva uma imagem (funciona mesmo com acento no caminho)."""
    ext = ".png"
    ok, buf = cv2.imencode(ext, img)
    buf.tofile(str(caminho))


def remover_sombra(cinza):
    """Estima o 'fundo' (papel + sombra) e divide a foto por ele.
    Resultado: papel uniformemente branco, tinta escura."""
    fundo = cv2.GaussianBlur(cinza, (0, 0), sigmaX=40)
    fundo = np.maximum(fundo, 1)  # evita dividir por zero
    normal = cinza.astype(np.float32) / fundo.astype(np.float32)
    normal = np.clip(normal * 255, 0, 255).astype(np.uint8)
    return normal


def binarizar(cinza):
    """Foto em cinza -> preto e branco (tinta = 0, papel = 255)."""
    normal = remover_sombra(cinza)
    # o 'metodo de Otsu' do OpenCV escolhe o numero de corte sozinho
    _, binaria = cv2.threshold(normal, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binaria