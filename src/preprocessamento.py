"""Etapa 2: pré-processamento da placa recortada para OCR.

Cada função recebe a placa retificada (BGR, 600x~195) e devolve uma imagem
pronta para o OCR. Várias técnicas são testadas e comparadas no pipeline,
pois a iluminação varia bastante entre as imagens do dataset.
"""
import cv2
import numpy as np


def recortar_caracteres(placa):
    """Isola a região dos caracteres.

    Remove a faixa azul superior (texto "BRASIL"/bandeira), o "BR" do canto
    esquerdo e o excesso inferior (para-choque), que só atrapalham o OCR.
    """
    h, w = placa.shape[:2]
    roi = placa[int(0.17 * h):int(0.88 * h), int(0.08 * w):int(0.98 * w)]
    return roi


def _ampliar_com_borda(img, fator=2):
    """Amplia e adiciona borda branca (Tesseract lê melhor com margem)."""
    img = cv2.resize(img, None, fx=fator, fy=fator, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _texto_escuro_sobre_claro(binaria):
    """Garante letras pretas em fundo branco (inverte se o fundo for escuro)."""
    return cv2.bitwise_not(binaria) if np.mean(binaria) < 127 else binaria


def tecnica_cinza(placa):
    """Apenas escala de cinza (baseline, sem binarização)."""
    gray = cv2.cvtColor(recortar_caracteres(placa), cv2.COLOR_BGR2GRAY)
    return _ampliar_com_borda(gray)


def tecnica_otsu(placa):
    """Cinza + suavização gaussiana + limiarização global de Otsu."""
    gray = cv2.cvtColor(recortar_caracteres(placa), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bin_ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _ampliar_com_borda(_texto_escuro_sobre_claro(bin_))


def tecnica_clahe_otsu(placa):
    """CLAHE (equalização local de contraste) antes do Otsu.

    Ajuda em placas desbotadas ou com sombra/reflexo parcial.
    """
    gray = cv2.cvtColor(recortar_caracteres(placa), cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bin_ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _ampliar_com_borda(_texto_escuro_sobre_claro(bin_))


def tecnica_adaptativa(placa):
    """Limiarização adaptativa (gaussiana) + abertura morfológica leve.

    Lida melhor com iluminação desigual dentro da própria placa.
    """
    gray = cv2.cvtColor(recortar_caracteres(placa), cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)   # suaviza preservando bordas
    bin_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 12)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, kernel)
    return _ampliar_com_borda(_texto_escuro_sobre_claro(bin_))


TECNICAS = {
    "cinza": tecnica_cinza,
    "otsu": tecnica_otsu,
    "clahe_otsu": tecnica_clahe_otsu,
    "adaptativa": tecnica_adaptativa,
}
