"""Funções compartilhadas pelos dois pipelines (Tesseract e EasyOCR).

Garante que os dois OCRs sejam comparados nas MESMAS imagens e com o MESMO
pré-processamento e pós-processamento.
"""
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np

from segmentacao import extrair_placa, desenhar_deteccao
from preprocessamento import TECNICAS

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "dataset"
RESULTADOS = RAIZ / "results"

ALFABETO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# Padrões brasileiros: Mercosul (LLLNLNN) e antigo (LLLNNNN).
REGEX_PLACA = re.compile(r"^[A-Z]{3}[0-9][A-Z0-9][0-9]{2}$")

# Confusões típicas de OCR entre letras e números.
PARA_NUMERO = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
               "S": "5", "B": "8", "G": "6", "T": "7"}
PARA_LETRA = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "7": "T"}
# Classe esperada por posição: L = letra, N = número, * = qualquer.
CLASSES = "LLLN*NN"


def ler_imagem(caminho):
    """Lê imagem via numpy: o cv2.imread falha no Windows com acentos no caminho."""
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def salvar_imagem(caminho, img):
    """Salva imagem via numpy (mesmo motivo do ler_imagem)."""
    ext = Path(caminho).suffix
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(caminho))


def listar_imagens():
    imgs = [p for p in DATASET.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return sorted(imgs, key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))


def limpar_texto(texto):
    """Mantém só A-Z e 0-9 em maiúsculas."""
    return "".join(c for c in texto.upper() if c in ALFABETO)


def corrigir_por_posicao(texto):
    """Pós-processamento: corrige confusões letra/número conforme a posição.

    Se o texto tiver mais de 7 caracteres, usa a janela de 7 que mais se
    ajusta ao padrão de placa.
    """
    texto = limpar_texto(texto)
    if len(texto) < 7:
        return texto

    def ajusta(janela):
        return sum((c.isalpha() and k == "L") or (c.isdigit() and k == "N")
                   for c, k in zip(janela, CLASSES))

    inicio = max(range(len(texto) - 6), key=lambda i: ajusta(texto[i:i + 7]))
    janela = texto[inicio:inicio + 7]
    saida = []
    for c, k in zip(janela, CLASSES):
        if k == "L" and c.isdigit():
            c = PARA_LETRA.get(c, c)
        elif k == "N" and c.isalpha():
            c = PARA_NUMERO.get(c, c)
        saida.append(c)
    return "".join(saida)


def placa_valida(texto):
    return bool(REGEX_PLACA.match(texto))


def escolher_melhor(candidatos):
    """Escolhe o resultado final entre as técnicas de pré-processamento.

    candidatos: lista de (tecnica, texto_corrigido, confianca).
    Regra: entre os textos com formato de placa válido, vence o que mais se
    repete entre as técnicas (votação); empate -> maior soma de confiança.
    Se nenhum for válido, usa o de maior confiança.
    """
    validos = [c for c in candidatos if placa_valida(c[1])]
    if not validos:
        return max(candidatos, key=lambda c: (c[2], len(c[1])))
    votos = {}
    for _, texto, conf in validos:
        n, soma = votos.get(texto, (0, 0.0))
        votos[texto] = (n + 1, soma + conf)
    melhor_texto = max(votos, key=lambda t: votos[t])
    return max((c for c in validos if c[1] == melhor_texto), key=lambda c: c[2])


def executar_pipeline(nome_ocr, funcao_ocr):
    """Roda segmentação + pré-processamento + OCR em todo o dataset.

    funcao_ocr(imagem_preprocessada) -> (texto_bruto, confianca 0-1)

    Gera em results/<nome_ocr>/:
      - resultados_<nome_ocr>.txt : "<imagem>: <placa>" (entrega principal)
      - detalhes_<nome_ocr>.csv   : saída de cada técnica de pré-processamento
    e, em results/placas_recortadas e results/deteccoes, as imagens de apoio.
    """
    saida = RESULTADOS / nome_ocr
    (RESULTADOS / "placas_recortadas").mkdir(parents=True, exist_ok=True)
    (RESULTADOS / "deteccoes").mkdir(parents=True, exist_ok=True)
    saida.mkdir(parents=True, exist_ok=True)

    linhas_txt, linhas_csv = [], []
    inicio_total = time.time()
    for caminho in listar_imagens():
        img = ler_imagem(caminho)
        placa, quad = extrair_placa(img)
        salvar_imagem(RESULTADOS / "deteccoes" / f"{caminho.stem}.jpg",
                      desenhar_deteccao(img, quad))
        if placa is None:
            linhas_txt.append(f"{caminho.name}: NAO_DETECTADA")
            continue
        salvar_imagem(RESULTADOS / "placas_recortadas" / f"{caminho.stem}.png", placa)

        candidatos = []
        for tecnica, funcao in TECNICAS.items():
            t0 = time.time()
            try:
                bruto, conf = funcao_ocr(funcao(placa))
            except Exception as erro:          # um erro não derruba o dataset
                bruto, conf = "", 0.0
                print(f"[aviso] {caminho.name}/{tecnica}: {erro}")
            texto = corrigir_por_posicao(bruto)
            candidatos.append((tecnica, texto, conf))
            linhas_csv.append([caminho.name, tecnica, bruto, texto,
                               f"{conf:.3f}", placa_valida(texto),
                               f"{time.time() - t0:.3f}"])
        tecnica, texto, _ = escolher_melhor(candidatos)
        linhas_txt.append(f"{caminho.name}: {texto}")
        print(f"{caminho.name:>8} -> {texto:<8} (técnica: {tecnica})")

    (saida / f"resultados_{nome_ocr}.txt").write_text("\n".join(linhas_txt) + "\n",
                                                      encoding="utf-8")
    with open(saida / f"detalhes_{nome_ocr}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "tecnica", "texto_bruto", "texto_corrigido",
                    "confianca", "formato_valido", "tempo_s"])
        w.writerows(linhas_csv)
    print(f"\nTempo total {nome_ocr}: {time.time() - inicio_total:.1f}s")
