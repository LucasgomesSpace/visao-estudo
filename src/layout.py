def achar_linhas(binaria, margem_esq=0.15, margem_dir=0.05,
                 fracao_minima=0.02, altura_minima=12):
    """Devolve a lista de linhas de texto como pares (y_inicio, y_fim)."""
    h, w = binaria.shape
    x0 = int(w * margem_esq)
    x1 = int(w * (1 - margem_dir))

    tinta = (binaria[:, x0:x1] == 0)      # True onde tem tinta
    perfil = tinta.sum(axis=1)            # tinta por linha da imagem
    limiar = perfil.max() * fracao_minima
    tem_texto = perfil > limiar

    linhas = []
    inicio = None
    for y, ativo in enumerate(tem_texto):
        if ativo and inicio is None:
            inicio = y                    # comecou um monte
        elif not ativo and inicio is not None:
            if y - inicio >= altura_minima:
                linhas.append((inicio, y))
            inicio = None                 # terminou o monte
    if inicio is not None and h - inicio >= altura_minima:
        linhas.append((inicio, h))

    return linhas, perfil, (x0, x1)