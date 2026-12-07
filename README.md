# Previsão da Taxa de Câmbio (USD/BRL) com Redes Neurais Recorrentes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/augustocsar/previsao-dolar-rnn/blob/main/Projeto_Final_RNA_Dolar_LSTM.ipynb)

Projeto de Aprendizado Profundo aplicado ao setor financeiro para previsão do preço de fechamento do Dólar Americano em Reais (`USD/BRL`) no pregão seguinte ($t+1$), utilizando uma janela móvel dos últimos **10 dias úteis**.

O estudo compara quatro arquiteturas de Redes Neurais Recorrentes (**SimpleRNN**, **GRU**, **LSTM Padrão** e **LSTM Empilhada**) em séries temporais multivariadas com prevenção estrita contra *Data Leakage*.

---

## Dados e Engenharia de Atributos

* **Fonte:** Yahoo Finance (`BRL=X`) via API `yfinance`.
* **Período:** Janeiro de 2020 a Novembro de 2026 (**1.772 pregões úteis válidos** após limpeza).
* **Variáveis de Entrada (6 features):**
  * `Abertura`, `Maxima`, `Minima`, `Fechamento` (preços OHLC).
  * `Amplitude_Dia` (`Maxima - Minima`): captura a volatilidade intradiária e choques de mercado.
  * `Media_Movel_7d`: suaviza o ruído diário e fornece a tendência semanal.

---

## Pré-processamento (Zero Data Leakage)

1. **Manutenção de Outliers Reais:** Choques cambiais extremos foram preservados para que os modelos aprendam a lidar com períodos de estresse financeiro.
2. **Divisão Cronológica Estrita (sem embaralhamento):**
   * **Treino (70%):** 09/01/2020 a 09/10/2024 (`1.230` janelas)
   * **Validação (15%):** 10/10/2024 a 21/10/2025 (`256` janelas)
   * **Teste (15%):** 22/10/2025 a 30/10/2026 (`256` janelas)
3. **Normalização:** `MinMaxScaler` no intervalo `[0, 1]` ajustado (`.fit()`) **exclusivamente no conjunto de treino**.
4. **Tensores 3D:** Estruturação em janelas deslizantes no formato `(amostras, 10, 6)`.

---

## Resultados no Conjunto de Teste (256 Pregões)

Todos os modelos foram treinados com otimizador `Adam`, função de perda `MSE`, regularização `Dropout`, `EarlyStopping` (paciência de 12 épocas) e semente fixa (`SEED = 42`).

| Experimento / Arquitetura | Parâmetros | RMSE (R$) | MAE (R$) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Exp 1: SimpleRNN (50 un.)** | 3.683 | **R$ 0,0358** | **R$ 0,0247** | **0,476%** |
| **Exp 3: GRU Padrão (50 un.)** | 9.533 | R$ 0,0379 | R$ 0,0273 | 0,525% |
| **Exp 2: LSTM Padrão (50 un.)** | 12.233 | R$ 0,0489 | R$ 0,0361 | 0,693% |
| **Exp 4: LSTM Empilhada (64 → 32 un.)** | 31.137 | R$ 0,0645 | R$ 0,0473 | 0,906% |

### Principais Conclusões
* **Parcimônia em Janelas Curtas:** Como o horizonte temporal é curto (10 dias) e a base de treino é moderada (1.230 amostras), arquiteturas mais enxutas (`SimpleRNN` e `GRU`) generalizaram melhor e alcançaram erros médios abaixo de 3 centavos por dia.
* **Complexidade vs. Volume de Dados:** A `LSTM Empilhada` (31 mil parâmetros) apresentou maior erro de validação, reforçando que maior profundidade não garante melhor desempenho sem um volume proporcional de dados.

---

## Tecnologias Utilizadas

* **Python 3**
* **TensorFlow / Keras** (`SimpleRNN`, `LSTM`, `GRU`, `Dropout`, `EarlyStopping`)
* **Scikit-Learn** (`MinMaxScaler`, `RMSE`, `MAE`, `MAPE`)
* **Pandas & NumPy**
* **yfinance**
* **Matplotlib & Seaborn**

---

## Como Executar

1. Clique no botão **Open in Colab** no topo deste README.
2. No Google Colab, acesse **Ambiente de execução → Executar tudo**.
3. O notebook instala o `yfinance`, baixa os dados atualizados, treina os 4 modelos e gera todos os gráficos comparativos automaticamente.

---

## Autores

* **Augusto César**
* **Rikelme Roma**
* **João Kaio**
