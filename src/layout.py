import numpy as np
from scipy.signal import find_peaks
import cv2

def estimar_passo(perfil, minimo=15, maximo=150):
    """Distancia tipica entre linhas de texto (em pixels)."""
    p = perfil - perfil.mean()
    n = len(p)
    f = np.fft.rfft(p, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    maximo = min(maximo, n - 1)
    return int(minimo + np.argmax(ac[minimo:maximo]))


def achar_linhas(binaria, margem_esq=0.15, margem_dir=0.07, folga=3):
    """Devolve (linhas, perfil, (x0, x1), passo).
    Cada linha e um par (y_inicio, y_fim)."""
    h, w = binaria.shape
    x0 = int(w * margem_esq)
    x1 = int(w * (1 - margem_dir))

    perfil = (binaria[:, x0:x1] == 0).sum(axis=1).astype(np.float32)

    passo = estimar_passo(perfil)
    janela = max(3, passo // 6)
    suave = np.convolve(perfil, np.ones(janela) / janela, mode="same")

    # um pico por linha de texto
    picos, _ = find_peaks(suave,
                          distance=int(passo * 0.7),
                          height=suave.max() * 0.15)
    if len(picos) == 0:
        return [], perfil, (x0, x1), passo

    # corta no ponto mais baixo entre dois picos vizinhos
    cortes = [0]
    for a, b in zip(picos[:-1], picos[1:]):
        cortes.append(a + int(np.argmin(suave[a:b])))
    cortes.append(h)

    linhas = []
    for y0, y1 in zip(cortes[:-1], cortes[1:]):
        trecho = perfil[y0:y1]
        if trecho.max() < perfil.max() * 0.05:
            continue                      # faixa vazia
        # encolhe a faixa ate onde ha tinta de verdade
        ativo = np.where(trecho > trecho.max() * 0.05)[0]
        linhas.append((max(0, y0 + ativo[0] - folga),
                       min(h, y0 + ativo[-1] + folga)))

    return linhas, perfil, (x0, x1), passo

def achar_palavras(binaria, linhas, x0, x1, passo, fator_espaco=0.3):
    """Para cada linha, devolve a lista de palavras como (x, y, largura, altura)."""
    tinta = (binaria[:, x0:x1] == 0).astype(np.uint8) * 255

    # borra na horizontal: letras da mesma palavra grudam
    L = max(3, int(passo * fator_espaco))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))
    borrada = cv2.dilate(tinta, kernel)

    n, _, stats, _ = cv2.connectedComponentsWithStats(borrada, connectivity=8)

    centros = [(a + b) / 2 for a, b in linhas]
    palavras = [[] for _ in linhas]

    for i in range(1, n):                 # 0 e o fundo
        x, y, w, h, area = stats[i]
        if area < 30 or h < 6:            # sujeirinha, ignora
            continue
        # tira a folga que o borrado colocou nas pontas
        x += L // 2
        w = max(1, w - 2 * (L // 2))

        cy = y + h / 2
        k = int(np.argmin([abs(cy - c) for c in centros]))
        palavras[k].append((int(x + x0), int(y), int(w), int(h)))

    for lista in palavras:
        lista.sort()                      # da esquerda para a direita
    return palavras