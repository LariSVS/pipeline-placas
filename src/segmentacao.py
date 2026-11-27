"""Etapa 1: detecção e segmentação da placa veicular.

Estratégia (placas Mercosul):
  1. Converter para HSV e isolar a faixa AZUL do topo da placa
     (é o elemento de cor mais distintivo e raro na cena).
  2. Fechamento morfológico para unir a faixa (o texto "BRASIL" a fragmenta).
  3. Entre os contornos, escolher o retângulo alongado com maior "pontuação"
     (área + presença de região clara/branca logo abaixo = corpo da placa).
  4. Com a faixa localizada, estimar o retângulo completo da placa usando a
     proporção real (40 cm x 13 cm) e aplicar transformada de perspectiva,
     o que também corrige a rotação/inclinação.
"""
import cv2
import numpy as np

PROPORCAO_PLACA = 400 / 130      # largura / altura da placa Mercosul
LARGURA_SAIDA = 600              # largura padronizada da placa recortada (px)
ALTURA_SAIDA = int(LARGURA_SAIDA / PROPORCAO_PLACA)


def mascara_azul(img_bgr, sat_min=110):
    """Binariza os pixels azuis (faixa superior da placa)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # H do azul no OpenCV fica entre ~100 e ~130; exigimos saturação alta
    # para não confundir com carros cinza-azulados.
    mask = cv2.inRange(hsv, (100, sat_min, 40), (130, 255, 255))
    # Fecha buracos (letras brancas "BRASIL") e remove ruído pequeno.
    k_fecha = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_fecha)
    k_abre = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_abre)


def _ordenar_pontos(pts):
    """Ordena 4 pontos em: topo-esq, topo-dir, base-dir, base-esq."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _pontuar_candidato(gray, quad_faixa):
    """Quanto mais clara a região logo abaixo da faixa, mais provável ser placa."""
    tl, tr, br, bl = quad_faixa
    baixo = np.array([(bl - tl), (br - tr)])
    altura_faixa = np.linalg.norm(bl - tl)
    pts = np.array([bl, br, br + baixo[1] * 2.0, bl + baixo[0] * 2.0], dtype=np.int32)
    m = np.zeros_like(gray)
    cv2.fillConvexPoly(m, pts, 255)
    if m.sum() == 0 or altura_faixa < 2:
        return 0.0
    return float(np.mean(gray[m > 0]) / 255.0)


def localizar_faixa(img_bgr):
    """Retorna os 4 vértices (ordenados) da faixa azul da placa, ou None.

    Testa dois limiares de saturação: o mais alto separa melhor a faixa de
    carros azulados/cinza; o mais baixo captura faixas desbotadas.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    melhor, melhor_score = None, 0.0
    for sat_min in (110, 160):
        contornos, _ = cv2.findContours(mascara_azul(img_bgr, sat_min),
                                        cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        for c in contornos:
            area = cv2.contourArea(c)
            if area < 0.0008 * h * w:           # muito pequeno
                continue
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
            longo, curto = max(rw, rh), min(rw, rh)
            if curto == 0:
                continue
            razao = longo / curto
            if not (3.0 <= razao <= 35.0):      # faixa é alongada e fina
                continue
            # Faixa real é um retângulo "cheio"; reflexos e carroceria azulada
            # geram manchas irregulares (baixa razão área/retângulo).
            preenchimento = area / (rw * rh)
            if preenchimento < 0.6:
                continue
            quad = _ordenar_pontos(cv2.boxPoints(((cx, cy), (rw, rh), ang)))
            # Faixa é aproximadamente horizontal.
            dx, dy = quad[1] - quad[0]
            if abs(np.degrees(np.arctan2(dy, dx))) > 30:
                continue
            # Faixa real é fina (razão tipicamente 10-30): manchas mais
            # "gordas" recebem pontuação menor.
            fator_forma = min(1.0, razao / 10.0) ** 2
            score = (np.sqrt(area) * preenchimento ** 3 * fator_forma
                     * (0.3 + _pontuar_candidato(gray, quad)))
            if score > melhor_score:
                melhor, melhor_score = quad, score
    return melhor


def extrair_placa(img_bgr):
    """Segmenta a placa e devolve (recorte_retificado, quad_placa) ou (None, None)."""
    quad_faixa = localizar_faixa(img_bgr)
    if quad_faixa is None:
        return None, None
    tl, tr, br, bl = quad_faixa
    # Vetor "para baixo" no referencial da placa (perpendicular à faixa).
    baixo = ((bl - tl) + (br - tr)) / 2.0
    baixo /= (np.linalg.norm(baixo) + 1e-6)
    largura = np.linalg.norm(tr - tl)
    altura = largura / PROPORCAO_PLACA
    quad_placa = np.array([tl, tr, tr + baixo * altura, tl + baixo * altura],
                          dtype=np.float32)
    destino = np.array([[0, 0], [LARGURA_SAIDA, 0],
                        [LARGURA_SAIDA, ALTURA_SAIDA], [0, ALTURA_SAIDA]],
                       dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad_placa, destino)
    placa = cv2.warpPerspective(img_bgr, M, (LARGURA_SAIDA, ALTURA_SAIDA))
    return placa, quad_placa


def desenhar_deteccao(img_bgr, quad):
    """Imagem de depuração com a placa detectada marcada."""
    saida = img_bgr.copy()
    if quad is not None:
        cv2.polylines(saida, [quad.astype(np.int32)], True, (0, 255, 0), 3)
    return saida
