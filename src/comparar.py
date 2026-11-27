"""Compara os resultados dos dois OCRs (rode depois dos dois pipelines).

Gera results/comparacao.txt com: placas com formato válido, concordância
entre os OCRs e tempo médio por leitura.
"""
import csv
from pathlib import Path

from comum import RESULTADOS, placa_valida


def ler_txt(nome):
    caminho = RESULTADOS / nome / f"resultados_{nome}.txt"
    pares = {}
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        img, _, texto = linha.partition(": ")
        pares[img] = texto.strip()
    return pares


def tempo_medio(nome):
    with open(RESULTADOS / nome / f"detalhes_{nome}.csv", encoding="utf-8") as f:
        tempos = [float(l["tempo_s"]) for l in csv.DictReader(f)]
    return sum(tempos) / len(tempos)


def main():
    tess, easy = ler_txt("tesseract"), ler_txt("easyocr")
    imagens = list(tess)
    linhas = [f"{'Imagem':<8}{'Tesseract':<12}{'EasyOCR':<12}Iguais", "-" * 40]
    iguais = 0
    for img in imagens:
        t, e = tess[img], easy.get(img, "")
        igual = t == e
        iguais += igual
        linhas.append(f"{img:<8}{t:<12}{e:<12}{'sim' if igual else 'nao'}")
    n = len(imagens)
    linhas += ["", "RESUMO", "-" * 40]
    for nome, res in (("Tesseract", tess), ("EasyOCR", easy)):
        validas = sum(placa_valida(v) for v in res.values())
        linhas.append(f"{nome}: {validas}/{n} placas com formato válido "
                      f"({100 * validas / n:.0f}%) | "
                      f"tempo médio por leitura: {tempo_medio(nome.lower()):.3f}s")
    linhas.append(f"Concordância entre os dois OCRs: {iguais}/{n}")
    texto = "\n".join(linhas)
    (RESULTADOS / "comparacao.txt").write_text(texto + "\n", encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
