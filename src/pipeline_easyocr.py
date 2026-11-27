"""Pipeline completo com EasyOCR.

Uso (a partir da raiz do repositório):
    python src/pipeline_easyocr.py
Na primeira execução o EasyOCR baixa os modelos (precisa de internet).
"""
import easyocr

from comum import ALFABETO, executar_pipeline

# gpu=False para funcionar em qualquer máquina; use True se houver CUDA.
leitor = easyocr.Reader(["en"], gpu=False)


def ocr_easyocr(imagem):
    resultados = leitor.readtext(imagem, allowlist=ALFABETO, detail=1,
                                 paragraph=False)
    if not resultados:
        return "", 0.0
    # Junta os trechos lidos da esquerda para a direita.
    resultados.sort(key=lambda r: r[0][0][0])
    texto = "".join(r[1] for r in resultados)
    conf = sum(r[2] for r in resultados) / len(resultados)
    return texto, float(conf)


if __name__ == "__main__":
    executar_pipeline("easyocr", ocr_easyocr)
