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

def girar(img, angulo, valor_borda=255):
    """Gira a imagem em torno do centro. Angulo positivo = anti-horario."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    return cv2.warpAffine(img, M, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=valor_borda)


def estimar_inclinacao(binaria, faixa=5.0, passo=0.25):
    """Testa angulos e devolve o que deixa as linhas de texto mais retas."""
    h, w = binaria.shape
    # usa so o miolo da pagina (ignora a borda preta e a pagina vizinha)
    miolo = binaria[:, int(w * 0.15):int(w * 0.93)]
    tinta = (miolo == 0).astype(np.float32)
    # reduz para testar rapido
    pequeno = cv2.resize(tinta, None, fx=0.25, fy=0.25,
                         interpolation=cv2.INTER_AREA)

    melhor_angulo, melhor_nota = 0.0, -1.0
    for angulo in np.arange(-faixa, faixa + passo, passo):
        rodado = girar(pequeno, angulo, valor_borda=0)
        perfil = rodado.sum(axis=1)
        nota = np.var(perfil)          # picos altos e vales fundos = variancia alta
        if nota > melhor_nota:
            melhor_nota, melhor_angulo = nota, angulo
    return float(melhor_angulo)