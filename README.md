# Pipeline de Processamento de Imagens e OCR de Placas Veiculares

Atividade de Processamento de Imagens: segmentar e extrair placas veiculares
(padrão Mercosul) e comparar dois motores de OCR, **Tesseract** e **EasyOCR**,
aplicados ao mesmo pipeline de visão computacional.

## Estrutura

```
.
├── dataset/                  # imagens fornecidas (20 fotos de veículos)
├── src/
│   ├── segmentacao.py        # detecção e extração da placa
│   ├── preprocessamento.py   # técnicas de pré-processamento para OCR
│   ├── comum.py              # pós-processamento e laço do pipeline (compartilhado)
│   ├── pipeline_tesseract.py # pipeline completo com Tesseract
│   ├── pipeline_easyocr.py   # pipeline completo com EasyOCR
│   └── comparar.py           # tabela comparativa dos dois OCRs
├── results/
│   ├── tesseract/resultados_tesseract.txt   # textos extraídos (Tesseract)
│   ├── easyocr/resultados_easyocr.txt       # textos extraídos (EasyOCR)
│   ├── */detalhes_*.csv      # saída de cada técnica de pré-processamento
│   ├── placas_recortadas/    # placas segmentadas e retificadas
│   ├── deteccoes/            # imagens originais com a placa marcada
│   └── comparacao.txt        # comparação final
└── requirements.txt
```

## Como executar

Requer Python 3.9+ e o **Tesseract instalado no sistema**
(Windows: instalador UB Mannheim, lembrando de adicionar ao PATH;
Linux: `sudo apt install tesseract-ocr`; macOS: `brew install tesseract`).

```bash
pip install -r requirements.txt
python src/pipeline_tesseract.py
python src/pipeline_easyocr.py     # 1ª execução baixa os modelos (internet)
python src/comparar.py
```

## O pipeline

1. **Segmentação** (`segmentacao.py`)
   - Conversão para HSV e máscara da **faixa azul** do topo da placa Mercosul
     (elemento mais distintivo da placa).
   - Operações morfológicas (fechamento/abertura) para unir a faixa e remover ruído.
   - Entre os contornos, escolhe-se o melhor candidato por: formato alongado e
     fino, preenchimento do retângulo, inclinação pequena e presença de
     região clara abaixo (corpo da placa). Isso descarta carrocerias azuladas
     e reflexos.
   - A partir da faixa e da proporção real da placa (40 x 13 cm), calcula-se o
     quadrilátero completo e aplica-se **transformada de perspectiva**, que
     recorta e corrige rotação/inclinação, padronizando a placa em 600 px de largura.
2. **Pré-processamento** (`preprocessamento.py`): recorte da região dos
   caracteres (sem faixa azul e sem o "BR"), ampliação e quatro técnicas
   comparadas: escala de cinza, Otsu, CLAHE + Otsu e limiarização adaptativa.
3. **OCR**: Tesseract (`--psm 7` e `8`, whitelist A-Z/0-9) e EasyOCR (allowlist
   A-Z/0-9), cada um sobre as quatro versões da imagem.
4. **Pós-processamento** (`comum.py`): correção de confusões letra/número por
   posição (ex.: `0`↔`O`, `1`↔`I`, `5`↔`S`) usando o padrão `LLLNLNN`, e escolha
   do resultado final por votação entre as técnicas, considerando só textos com
   formato válido de placa (desempate por confiança).

## Resultados e análise

Os textos finais estão em `results/*/resultados_*.txt` e a comparação em
`results/comparacao.txt`.

> **Observação:** "formato válido" indica que o texto lido tem a estrutura de
> uma placa, não que a leitura esteja correta. Compare os `.txt` com as imagens
> em `results/placas_recortadas/` para avaliar a acurácia real.

**Segmentação:** a placa foi localizada nas 20 imagens. A imagem 4 (placa
pequena em carro azulado) exigiu testar dois limiares de saturação.

**Tesseract:** teve dificuldade em placas com baixo contraste, desbotadas ou
sobre fundo vermelho/escuro (imagens 2, 5, 7 e 20), e confundiu caracteres
parecidos da fonte da placa. A binarização (Otsu/CLAHE) foi decisiva: a mesma
placa falha em uma técnica e acerta em outra.

**EasyOCR:** _(preencher após rodar: acurácia, tempo, onde errou e comparação
com o Tesseract)_

**Conclusão:** _(escrever com suas palavras após ver os resultados)_
