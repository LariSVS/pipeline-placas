"""Pipeline completo com Tesseract OCR.

Uso (a partir da raiz do repositório):
    python src/pipeline_tesseract.py
"""
import os
import shutil
import sys

import pytesseract
from pytesseract import Output

from comum import ALFABETO, executar_pipeline

# --oem 3: motor padrão (LSTM) | whitelist: só A-Z e 0-9
# psm 7 = linha única de texto; psm 8 = palavra única. Testamos os dois e
# ficamos com o de maior confiança.
CONFIGS = [f"--oem 3 --psm {psm} -c tessedit_char_whitelist={ALFABETO}"
           for psm in (7, 8)]


def _ler(imagem, config):
    dados = pytesseract.image_to_data(imagem, config=config, output_type=Output.DICT)
    textos, confs = [], []
    for t, c in zip(dados["text"], dados["conf"]):
        if t.strip() and float(c) >= 0:
            textos.append(t.strip())
            confs.append(float(c) / 100.0)
    if not textos:
        return "", 0.0
    return "".join(textos), sum(confs) / len(confs)


def ocr_tesseract(imagem):
    return max((_ler(imagem, cfg) for cfg in CONFIGS), key=lambda r: r[1])


def configurar_tesseract():
    """Localiza o executável do Tesseract (PATH ou pastas padrão do Windows)
    e interrompe com mensagem clara se não encontrar."""
    if not shutil.which("tesseract"):
        candidatos = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                      os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
        for c in candidatos:
            if os.path.exists(c):
                pytesseract.pytesseract.tesseract_cmd = c
                break
    try:
        print("Tesseract encontrado, versão:", pytesseract.get_tesseract_version())
    except Exception:
        sys.exit("ERRO: Tesseract não encontrado. Instale o Tesseract (UB Mannheim) "
                 "ou ajuste pytesseract.pytesseract.tesseract_cmd com o caminho do tesseract.exe.")


if __name__ == "__main__":
    configurar_tesseract()
    executar_pipeline("tesseract", ocr_tesseract)
