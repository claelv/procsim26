# Processamento de Sinais I

Repositório contendo os códigos e arquivos utilizados nas aulas práticas da disciplina de Processamento de Sinais I (**GELE7317**).

---

## Conteúdo

- **Aula 01** — *Sinais e Sistemas no Domínio do Tempo*
- **Aula 02** — *Amostragem, Reconstrução e Aliasing no Domínio da Frequência*
- **Aula 03** — *Transformada z, Estabilidade, Filtros Inversos e Aproximações FIR*
- **Aula 04** — *DFT e DCT: Resolução Espectral, Zero-Padding e Compressão de Sinais 1-D e 2-D*
- **Aula 05** — *Transformada de Cossenos Discreta (DCT): Compressão de Áudio 1-D e Imagens 2-D em Blocos*
- **Aula 06** — *Transformada Wavelet Discreta: Códigos de Hadamard, DWT Multirresolução e Denoising*
- **Aula 07** — *Projeto de Filtros IIR: Biquads, Cascata, Paralelo, Quantização e Filtragem de Áudio*
- **Aula 08** — *Projeto de Filtros FIR: Método das Janelas, Derivação Analítica e Comparação com IIR*

---

## Requisitos

Para executar os códigos e reproduzir todos os experimentos, são necessários:

- Python 3.11 ou superior
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook / JupyterLab
- SoundFile
- PyWavelets (pywt)

As dependências com versões testadas estão descritas no arquivo `requirements.txt`.

---

## Instalação

1. Clone o repositório:
```bash
git clone https://github.com/claelv/procsim26.git
```

2. Entre na pasta do projeto:
```bash
cd procsim26
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

---

## Como Utilizar

Cada aula possui uma pasta própria contendo seus códigos, dados de entrada e figuras geradas.

### Execução da Aula 02 (Amostragem)

#### Opção A: Execução direta via script Python
```bash
cd aula-02
python codigo/pratica2.py
```
O script executará todos os 10 blocos de experimentos e salvará automaticamente todos os gráficos na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-02
jupyter notebook codigo/pratica2.ipynb
```

---

### Execução da Aula 03 (Transformada z)

#### Opção A: Execução direta via script Python
```bash
cd aula-03
python codigo/pratica3.py
```
O script executará todos os blocos das 7 questões e salvará automaticamente todos os gráficos na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-03
jupyter notebook codigo/pratica3.ipynb
```
O notebook contém os gráficos integrados, formulações matemáticas completas, reprodutores de áudio para cada sinal processado e discussões aprofundadas dos resultados.

---

### Execução da Aula 04 (DFT e DCT)

#### Opção A: Execução direta via script Python
```bash
cd aula-04
python codigo/pratica4.py
```
O script executará todos os blocos das 5 questões e salvará automaticamente todos os gráficos na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-04
jupyter notebook codigo/pratica4.ipynb
```
O notebook contém os gráficos integrados, formulações matemáticas completas, reprodutores de áudio para cada sinal comprimido e discussões aprofundadas dos resultados.

---

### Execução da Aula 05 (Transformada de Cossenos Discreta — DCT)

#### Opção A: Execução direta via script Python
```bash
cd aula-05
python codigo/pratica5.py
```
O script executará todos os experimentos das 3 questões (compressão 1-D de `handel.wav`, análise de energia 2-D e compressão em blocos de `sosias.jpg`) e salvará automaticamente todas as figuras na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-05
jupyter notebook codigo/pratica5.ipynb
```
O notebook contém os gráficos integrados, formulações matemáticas completas, reprodutores interativos de áudio para avaliação subjetiva e discussões detalhadas das métricas de compressão.

---

### Execução da Aula 06 (Transformadas de Wavelets)

#### Opção A: Execução direta via script Python
```bash
cd aula-06
python codigo/pratica6.py
```
O script executará todos os blocos das 4 questões e salvará automaticamente todas as 13 figuras na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-06
jupyter notebook codigo/pratica6.ipynb
```
O notebook contém os gráficos integrados, formulações matemáticas completas em notação vetorial (CDMA com códigos de Hadamard e degradação por distorção), coeficientes e respostas dos bancos de filtros (`bior4.4` e `db4`), decomposições multiescala e análises de denoising.

---

### Execução da Aula 07 (Projeto de Filtros IIR)

#### Opção A: Execução direta via script Python
```bash
cd aula-07
python codigo/pratica7.py
```
O script executará todos os blocos das 5 questões e salvará automaticamente todas as 12 figuras na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-07
jupyter notebook codigo/pratica7.ipynb
```
O notebook contém os gráficos integrados, funções de transferência completas, diagramas de polos e zeros sob quantização em ponto fixo (Forma Direta vs. SOS), reprodutores interativos de áudio e discussões aprofundadas.

---

### Execução da Aula 08 (Projeto de Filtros FIR)

#### Opção A: Execução direta via script Python
```bash
cd aula-08
python codigo/pratica8.py
```
O script executará todas as implementações próprias de projeto FIR das 3 questões e salvará automaticamente todas as 16 figuras na pasta `resultados/`.

#### Opção B: Execução interativa via Jupyter Notebook
```bash
cd aula-08
jupyter notebook codigo/pratica8.ipynb
```
O notebook contém todas as rotinas implementadas do zero, derivações analíticas pela IDTFT, gráficos integrados, reprodutores de áudio e comparações diretas com os filtros IIR.

---

## Organização das Pastas

A estrutura do repositório segue rigorosamente a recomendação do Guia de Aulas Práticas:

```
procsim26/
├── .gitignore
├── README.md
├── requirements.txt
├── aula-01/
│   └── codigo/
│       └── pratica1.ipynb
├── aula-02/
│   ├── codigo/
│   │   ├── pratica2.ipynb            # Notebook documentado e executado
│   │   └── pratica2.py               # Script modular de execução direta
│   ├── dados/
│   │   ├── handel.wav                # Trecho do coro 'Messiah' de Handel
│   │   ├── h_banheiro.wav            # Resposta ao impulso acústica de um banheiro
│   │   └── sinal_taca.wav            # Sinal de ressonância acústica de uma taça
│   └── resultados/
│       ├── q1_espectros.png          # Aliasing em senoides de alta frequência
│       ├── q2_chirp_espectros.png    # Densidade espectral em chirps lineares, quadráticos e logarítmicos
│       ├── q3_handel_espectro.png    # Espectro de magnitude do sinal handel.wav
│       ├── q4_subamostragem.png      # Subamostragem direta (ocorrência de aliasing)
│       ├── q5_resample_down.png      # Reamostragem com scipy.signal.resample
│       ├── q6_sobreamostragem.png    # Sobreamostragem por inserção de zeros (imagens espectrais)
│       ├── q7_resample_up.png        # Sobreamostragem interpolada com scipy.signal.resample
│       ├── q8_tempo_amostragem.png   # Amostragem na taxa de Nyquist
│       ├── q8_espectros.png          # Espectro e cancelamento da componente senoidal crítica
│       ├── q8_reconstrucao.png       # Comparação de reconstrução: Sinc vs. ZOH
│       ├── q9_espectros_h_taca.png   # Espectros da resposta ao impulso e da taça
│       └── q10_espectros_respostas.png # Espectros das respostas por convolução acústica
├── aula-03/
│   ├── codigo/
│   │   ├── pratica3.ipynb            # Notebook documentado e executado
│   │   └── pratica3.py               # Script modular de execução direta
│   ├── dados/
│   │   └── handel.wav                # Trecho do coro 'Messiah' de Handel
│   └── resultados/
│       ├── q1_freq_pz.png            # Polos, zeros e resposta em frequência de H1(z)
│       ├── q2_audio_espectro.png     # Efeito temporal e espectral da filtragem de áudio
│       ├── q3_recuperacao.png        # Projeto do filtro inverso e recuperação de áudio
│       ├── q4_sistemas_comb.png      # Respostas em frequência e polos/zeros de filtros pente
│       ├── q5_audio_filtrado.png     # Espectros do áudio processado com filtros pente
│       ├── q6_recuperacao_q4.png     # Filtros inversos com polos sobre o círculo unitário
│       └── q7_fir_aproximacao.png    # Análise de SNR vs. ordem N em aproximações FIR
├── aula-04/
│   ├── codigo/
│   │   ├── pratica4.ipynb            # Notebook documentado e executado
│   │   └── pratica4.py               # Script modular de execução direta
│   ├── dados/
│   │   ├── handel.wav                # Áudio para análise de compressão 1-D
│   │   └── sosias.jpg                # Imagem para análise e compressão 2-D
│   └── resultados/
│       ├── q1_dtft_dft.png           # Amostragem espectral da DTFT via DFT
│       ├── q2_resolucao_zeropadding.png # Resolução espectral física vs. zero-padding
│       ├── q3_compressao_1d.png      # Compactação de energia e compressão 1-D (DCT vs. DFT)
│       ├── q4_energia_dct_2d.png     # Análise de energia 2-D da DCT na imagem sosias.jpg
│       └── q5_compressao_blocos.png  # Compressão de imagens em blocos L x L (padrão JPEG)
├── aula-05/
│   ├── codigo/
│   │   ├── pratica5.ipynb            # Notebook documentado e executado
│   │   └── pratica5.py               # Script modular de execução direta
│   ├── dados/
│   │   ├── handel.wav                # Áudio para compressão 1-D (DFT vs. DCT)
│   │   └── sosias.jpg                # Imagem para análise de energia e compressão em blocos
│   └── resultados/
│       ├── q1_metricas_compressao_1d.png # Coeficientes retidos, MSE vs. CR, SNR vs. CR e compactação 1-D
│       ├── q1_comparacao_sinais_1d.png   # Formas de onda e erros para r in {99.5%, 99%, 90%, 75%, 50%}
│       ├── q2_energia_dct_2d.png         # Espectro DCT 2-D e curva de concentração de energia
│       ├── q3_imagens_comprimidas_blocos.png # Compressão em blocos 8x8 e 64x64 vs. imagem inteira
│       ├── q3_zoom_artefatos_erros.png   # Zoom de blocagem vs. borramento e mapas de erro absoluto
│       └── q3_metricas_blocos_mse_cr.png # Coeficientes necessários, MSE e PSNR vs. taxa de compressão
├── aula-06/
│   ├── codigo/
│   │   ├── pratica6.ipynb            # Notebook documentado e executado
│   │   └── pratica6.py               # Script modular de execução direta
│   ├── dados/
│   │   └── leleccum.mat              # Sinal real de consumo de energia elétrica
│   └── resultados/
│       ├── q1a_cdma_tempo_espectro.png   # Sinais originais, códigos de Hadamard, sinais espalhados e espectros
│       ├── q1b_sinal_recebido_tempo_espectro.png # Sinal recebido y[n] no tempo e espectro sob AWGN
│       ├── q1d_recuperacao_ber_awgn.png  # Recuperação vetorial e curva BER vs. sigma^2 no canal AWGN
│       ├── q1f_recuperacao_ber_distorcao.png # Recuperação e curva BER sob distorção C_hat = C + W
│       ├── q3a_sinal_nao_estacionario.png # Sinal não estacionário com 5 regimes e 5 pulsos transitórios
│       ├── q3b_filtros_bior44.png        # Coeficientes e respostas dos filtros de análise/síntese bior4.4
│       ├── q3c_dwt_5niveis_bior44.png    # Decomposição DWT de 5 estágios com escala normalizada
│       ├── q4a_leleccum_tempo_espectro.png # Sinal leleccum.mat no domínio do tempo e espectro DFT
│       ├── q4b_filtros_db4.png           # Coeficientes e respostas QMF da wavelet Daubechies-4 (db4)
│       ├── q4c_dwt_detalhes_aproximacoes_db4.png # Detalhes D1..D5 e aproximações A1..A5 em cada escala
│       ├── q4d_subfaixas_originais_vs_limiar.png # Comparação das subfaixas antes e após limiarização
│       ├── q4d_variacao_limiar_reconstrucao.png # Variação do limiar de remoção de ruído na reconstrução
│       └── q4e_denoising_wavelet_vs_dft.png # Comparação direta de denoising: Wavelet db4 vs. DFT
├── aula-07/
│   ├── codigo/
│   │   ├── pratica7.ipynb            # Notebook documentado e executado
│   │   └── pratica7.py               # Script modular de execução direta
│   ├── dados/
│   │   └── handel.wav                # Áudio para modelagem e recuperação com filtros IIR
│   └── resultados/
│       ├── q1_biquads_respostas_polos.png # Magnitude, fase e polos/zeros dos blocos básicos de 2ª ordem
│       ├── q1_efeito_r_seletividade.png   # Variação de r, trajetória radial dos polos e resposta ao impulso
│       ├── q2_passa_faixas_cascata.png    # Passa-faixas em cascata (6k a 8k Hz) vs. ressonador simples
│       ├── q3_rejeita_faixas_paralelo.png # Rejeita-faixas em paralelo (1k a 4k Hz) vs. notch
│       ├── q4_quantizacao_direta_vs_sos.png # Resposta em frequência sob quantização (Direta vs. SOS)
│       ├── q4_quantizacao_polos_zeros.png # Diagramas de polos e zeros sob quantização (32 a 2 bits)
│       ├── q5a_sinal_contaminado_espectro.png # Sinal de áudio contaminado no tempo e na frequência
│       ├── q5b_analise_espectral_interferencias.png # PSD de Welch e energia acumulada de handel.wav
│       ├── q5c_filtros_recuperacao.png    # Funções individuais e cascata total do sistema restaurador
│       ├── q5d_audio_recuperado_comparacao.png # Comparação temporal e espectral de x(t), y(t) e x_hat(t)
│       ├── q5e_metricas_desempenho.png    # SNR e potência do ruído residual (MSE) por variância
│       └── q5g_quantizacao_audio_sos.png  # Quantização de coeficientes (16 a 2 bits) e polos/zeros no áudio
└── aula-08/
    ├── codigo/
    │   ├── pratica8.ipynb            # Notebook documentado e executado
    │   └── pratica8.py               # Implementação própria de filtros FIR (sem funções prontas)
    ├── dados/
    │   └── handel.wav                # Áudio para modelagem, filtragem FIR e comparação com IIR
    └── resultados/
        ├── q1_janelas_tempo_freq.png      # Comparação das 6 janelas no tempo e na frequência
        ├── q1a_passa_baixas_completo.png  # Respostas em frequência (dB, linear e fase) - Passa-baixas
        ├── q1a_passa_baixas_impulso_pz.png# Respostas ao impulso e polos/zeros - Passa-baixas
        ├── q1b_passa_altas_completo.png   # Respostas em frequência (dB, linear e fase) - Passa-altas
        ├── q1b_passa_altas_impulso_pz.png # Respostas ao impulso e polos/zeros - Passa-altas
        ├── q1c_passa_faixas_completo.png  # Respostas em frequência (dB, linear e fase) - Passa-faixas
        ├── q1c_passa_faixas_impulso_pz.png# Respostas ao impulso e polos/zeros - Passa-faixas
        ├── q1d_rejeita_faixas_completo.png# Respostas em frequência (dB, linear e fase) - Rejeita-faixas
        ├── q1d_rejeita_faixas_impulso_pz.png # Respostas ao impulso e polos/zeros - Rejeita-faixas
        ├── q2a_escada_completo.png        # Síntese FIR para módulo ideal em escada de dois níveis
        ├── q2b_triangular_completo.png    # Síntese FIR para módulo ideal triangular
        ├── q2c_rampa_patamar_completo.png # Síntese FIR para módulo ideal rampa + patamar
        ├── q3a_projeto_fir_vs_iir.png     # Sistema FIR projetado vs. cascata IIR
        ├── q3b_tempo_espectro_comparacao.png # Sinais original, contaminado e recuperados (FIR vs. IIR)
        ├── q3c_metricas_fir_vs_iir.png    # Comparação de SNR e potência do ruído residual (MSE)
        └── q3e_quantizacao_fir_vs_iir.png # Quantização de coeficientes (2 a 16 bits): FIR vs. IIR
```

---

## Resultados e Discussão Teórica

### Aula 02 — Amostragem e Aliasing
1. **Aliasing em Senoides ($f > f_s/2$):** A amostragem de uma senoide de $50\text{ kHz}$ com $f_s = 44.1\text{ kHz}$ provoca o rebatimento da componente para $|50000 - 44100| = 5900\text{ Hz}$, gerando uma frequência espúria na banda base.
2. **Distribuição Espectral em Chirps:** O chirp linear exibe densidade espectral uniforme. Nos chirps quadrático e logarítmico, a maior permanência nas baixas frequências concentra maior magnitude espectral no início da faixa.
3. **Subamostragem Direta vs. Interpolação:** A decimação manual sem filtragem antialiasing prévia gera sobreposição espectral destrutiva. O método `scipy.signal.resample` limita o conteúdo espectral na transformada de Fourier, preservando a coerência na nova taxa de amostragem.
4. **Sobreamostragem e Imagens Espectrais:** A inserção de zeros introduz réplicas periódicas do espectro original ao longo da nova banda de Nyquist. A interpolação por Fourier via `resample` reconstrói valores contínuos sem réplicas.
5. **A Limitação Crítica da Taxa Exata de Nyquist:** No sinal $x(t) = \cos(2000\pi t) + \sin(5000\pi t)$, a taxa de Nyquist é exatamente $5\text{ kHz}$. Como a componente senoidal de $2.5\text{ kHz}$ é amostrada em seus cruzamentos por zero ($\sin(\pi n) = 0$), ela desaparece das amostras discretas, impedindo sua recuperação por interpolação Sinc. Isso comprova a necessidade de sobreamostragem ($f_s > 2 f_{\text{max}}$) em sistemas práticos.
6. **Convolução Acústica:** A reverberação do ambiente age como uma filtragem linear invariante no tempo cuja resposta em frequência multiplica a transformada do sinal de entrada, necessitando de taxas de amostragem compatibilizadas antes do processamento.

### Aula 03 — Transformada z e Filtros Inversos
1. **Estabilidade e Fase Mínima ($H_1(z)$):** Sistema FIR de ordem 12 com todos os 12 polos na origem ($z=0$) e zeros com raio máximo $|z_{max}| \approx 0.9336 < 1$. Por possuir todos os zeros estritamente contidos no interior do círculo unitário, o sistema é de fase mínima, o que garante a existência de um filtro inverso causal e estável.
2. **Filtragem de Áudio e Efeitos Acústicos:** A presença dos múltiplos termos de atraso age como um modelo de múltiplos caminhos de propagação acústica (ecos discretos). No espectro de magnitude surgem vales e picos periódicos decorrentes de interferências construtivas e destrutivas.
3. **Projeto de Filtro Inverso Ideal:** Como $H_1(z)$ é de fase mínima, o filtro inverso $H_{inv1}(z) = 1/H_1(z)$ é um sistema IIR cujos polos coincidem com os zeros de $H_1(z)$. Sendo todos os polos internos ao círculo unitário, a filtragem de recuperação é estável e reproduz o áudio original com precisão de ponto flutuante ($\text{MSE} \approx 1.75 \times 10^{-34}$ e $\text{SNR} > 300\text{ dB}$).
4. **Filtros Pente Paramétricos:** Para $H(z) = \frac{1 - z^{-L}}{1 - a z^{-L}}$, os $L$ zeros situam-se exatamente sobre o círculo unitário ($z_k = e^{j 2\pi k/L}$) e os polos em $p_k = a^{1/L} e^{j 2\pi k/L}$. O atraso $L$ determina a quantidade de nulos na banda base, enquanto $a \to 1$ aproxima os polos dos zeros, estreitando os vales de atenuação (*notches*).
5. **Inversão com Polos no Círculo Unitário:** O filtro inverso $H_{inv}(z) = \frac{1 - a z^{-L}}{1 - z^{-L}}$ possui polos sobre o círculo unitário ($|p|=1$), sendo marginalmente estável. Em simulação matemática livre de ruído, o cancelamento analítico polo-zero permite recuperação quase exata ($\text{SNR} > 280\text{ dB}$). Todavia, em condições reais com ruído de quantização ou ruído aditivo, o ganho infinito nas frequências nulas causaria instabilidade severa.
6. **Aproximações FIR Truncadas:** A truncagem temporal da resposta ao impulso de $H_{inv1}(z)$ (polos estáveis) decai geometricamente para zero, garantindo aumento linear da SNR em dB com o aumento de $N$ (superando $68\text{ dB}$ em $N=100$). Para o filtro pente (polos no círculo unitário), a resposta ao impulso teórica não decai, de modo que o truncamento FIR retém erro residual constante e a SNR permanece estagnada ($\approx 11.8\text{ dB}$), demonstrando a dificuldade intrínseca de equalização FIR para sistemas com nulos no círculo unitário.

### Aula 04 — DFT e DCT
1. **Amostragem Espectral da DTFT via DFT:** A DFT avalia a DTFT contínua em $N$ pontos uniformemente distribuídos em $[-\pi, \pi)$. O aumento de $N$ via preenchimento com zeros (*zero-padding*) no tempo atua como uma interpolação por funções Sinc no domínio da frequência, delineando com alta fidelidade o formato analítico da DTFT sem adicionar nova informação temporal.
2. **Resolução Física vs. Zero-Padding:** Para distinguir duas componentes senoidais próximas separadas por $\Delta f = 0.1\text{ Hz}$ com $f_s = 10\text{ Hz}$, é necessária uma duração de observação temporal de no mínimo $10\text{ s}$ ($N \ge 100$ amostras). Com 64 amostras ($6.4\text{ s}$), as senoides caem no mesmo lobo espectral e o *zero-padding* apenas suaviza o lobo sem separá-las. Com 128 amostras reais ($12.8\text{ s}$), os dois picos em $1.0\text{ Hz}$ e $1.1\text{ Hz}$ são resolvidos com nitidez.
3. **Compressão 1-D (DCT vs. DFT):** A extensão par implícita da DCT elimina as descontinuidades de borda periódica que degradam a DFT, resultando em compactação de energia superior. Para reter $90\%$ da energia de `handel.wav`, a DCT requer apenas $12.36\%$ dos coeficientes (taxa de compressão $8.09\times$), enquanto a DFT necessita de $15.95\%$ dos coeficientes (e exige o dobro de memória devido à representação em números complexos).
4. **Concentração de Energia da DCT 2-D:** Em imagens naturais como `sosias.jpg`, a alta correlação espacial faz com que o coeficiente DC sozinho concentre mais de $50\%$ da energia total e apenas $30$ coeficientes ($0.004\%$ de $804.000$ pixels) concentrem $90\%$ da energia.
5. **Compressão em Blocos (Modelo JPEG):** A subdivisão em blocos de $8 \times 8$ preserva detalhes locais e bordas com $\text{PSNR} \approx 26.92\text{ dB}$ retendo apenas $2.57\%$ dos coeficientes ($38.9\times$ de compressão). Aumentar o bloco para $64 \times 64$ gera borramento (*blurring*) e oscilações ao redor de contornos (*ringing*), enquanto compressões extremas com $r=50\%$ em $8 \times 8$ evidenciam artefatos de blocagem (*blocking artifacts*).

### Aula 05 — Transformada de Cossenos Discreta (DCT)
1. **Compactação de Energia 1-D (DCT-II vs. DFT Hermitiana):** Em `handel.wav` ($N = 73.113$), preservando estritamente os pares conjugados Hermitianos $(k, N-k)$ na DFT, a extensão par implícita da DCT-II elimina descontinuidades de fronteira e exige menos escalares reais em todos os fatores $r \in \{99.5\%, 99.0\%, 90.0\%, 75.0\%, 50.0\%\}$ (por exemplo, $12.36\%$ dos coeficientes e $CR = 8.09\times$ na DCT contra $15.95\%$ e $CR = 6.27\times$ na DFT em $r = 90\%$), mantendo curva de MSE consistentemente inferior para uma mesma taxa de compressão.
2. **Concentração de Energia da DCT 2-D em `sosias.jpg`:** Devido à forte correlação espacial entre pixels adjacentes, o coeficiente DC $X(0,0)$ concentra sozinho $71.15\%$ da energia total da imagem ($670 \times 1200$), enquanto apenas $30$ coeficientes ($0.004\%$) retêm $90\%$ da energia e $221$ coeficientes ($0.027\%$) retêm $95\%$.
3. **Compressão em Blocos ($8 \times 8$ vs. $64 \times 64$) vs. Imagem Inteira:** Na imagem inteira, reter $50\%$ da energia preserva apenas o único coeficiente DC ($\text{PSNR} = 9.41\text{ dB}$), destruindo toda a informação espacial. A subdivisão em blocos de $8 \times 8$ (padrão JPEG) adapta a retenção à variância local, alcançando $\text{PSNR} = 27.06\text{ dB}$ com $2.52\%$ dos coeficientes ($CR = 39.7\times$) em $r = 95\%$. Em compressão severa ($r = 50\%$), blocos de $8 \times 8$ exibem efeito de blocagem (*blocking*, $\text{PSNR} = 22.00\text{ dB}$), porém preservam muito melhor a fisionomia do que blocos de $64 \times 64$, que sofrem borramento intenso e *ringing* ($\text{PSNR} = 14.39\text{ dB}$).

### Aula 06 — Transformadas de Wavelets e CDMA
1. **Multiplexação CDMA e Ortogonalidade de Hadamard:** A utilização de sequências ortogonais de Hadamard de comprimento $N_c = 8$ espalha o espectro do sinal banda-base por um fator de $8$ e permite a transmissão síncrona de múltiplos usuários com interferência de múltiplo acesso (MAI) nula. O ganho de processamento $G_p = 8$ ($9.03\text{ dB}$) reduz a variância do ruído AWGN pós-correlação para $\sigma^2/8$, resultando em $P_e = Q(\sqrt{8/\sigma^2})$.
2. **Degradação por Distorção de Código ($\hat{\mathbf{C}} = \mathbf{C} + \mathbf{W}$):** A perturbação estocástica nos códigos do receptor quebra a ortogonalidade mútua e acopla a energia dos $K = 3$ usuários ativos ($\|\mathbf{y}_n\|^2 = 24$), elevando a variância na variável de decisão para $\frac{3}{8}\sigma^2$ e deslocando a BER para $P_e = Q(\sqrt{8/(3\sigma^2)})$.
3. **Localização Tempo-Frequência em Sinais Não Estacionários (`bior4.4`):** O banco biorretogonal de fase linear CDF 9/7 (`bior4.4`, filtros de $9$ e $7$ coeficientes não-nulos) em $5$ estágios isola os pulsos impulsivos estreitos em $D_1$ nos instantes exatos de ocorrência, separa o pulso largo ($n = 372$) em $D_3$ e distribui os cinco regimes senoidais progressivamente entre $D_2, D_3, D_4, D_5$ e $A_5$ com reconstrução perfeita ($\text{MSE} \approx 4.3 \times 10^{-24}$).
4. **Denoising Multiescala em `leleccum.mat` (`db4` vs. DFT):** A decomposição em $5$ níveis com Daubechies-4 (`db4`) evidencia a suavização progressiva nos canais passa-baixas $A_1..A_5$ e o isolamento de bordas e ruído em $D_1..D_5$. A limiarização de Donoho-Johnstone ($\lambda_U = 7.64$) anula $88.96\%$ dos coeficientes ruidosos de detalhe preservando integralmente picos e degraus abruptos de carga, ao passo que a limiarização na DFT amortece picos reais e introduz severas oscilações de Gibbs.

### Aula 07 — Projeto de Filtros IIR
1. **Blocos Básicos de 2ª Ordem e Efeito de $r$:** Os filtros biquad projetados por posicionamento de polos e zeros permitem controle direto da frequência central $\theta_c = 2\pi f_c/f_s$ e da largura de banda $BW_{3\text{dB}} \approx \frac{f_s}{\pi}(1-r)$. À medida que $r \to 1$, a seletividade $Q$ cresce vertiginosamente, estreitando a banda de transição às custas de menor margem de estabilidade ($1-r$) e maior tempo de amortecimento ($\tau \approx -1/\ln r$).
2. **Síntese de Passa-Faixas em Cascata e Rejeita-Faixas em Paralelo:** A cascata de 4ª ordem ($\text{HP}_{6\text{k}} \cdot \text{LP}_{8\text{k}}$) delimita uma faixa passante bem definida superior ao ressonador simples de 2ª ordem, enquanto a associação em paralelo ($\text{LP}_{1\text{k}} + \text{HP}_{4\text{k}}$) posiciona zeros de transmissão na faixa intermediária para rejeitar $3\text{ kHz}$ de largura, ao contrário do filtro *notch* pontual.
3. **Sensibilidade Numérica e Polos sob Quantização:** Os diagramas de polos e zeros para $b \in \{32, 16, 8, 4, 2\}\text{ bits}$ comprovam a hipersensibilidade algébrica de polinômios de ordem mais alta (efeito de Wilkinson) na Forma Direta em comparação à fatoração modular em seções de 2ª ordem (SOS).
4. **Recuperação de Áudio em Cascata SOS:** A cascata de 3 seções SOS (Notch em $100\text{ Hz}$, Notch em $2000\text{ Hz}$ e Passa-Baixas em $3400\text{ Hz}$) elimina as raias tonais e atenua o ruído fora da banda vocal, elevando a SNR para $+5.24\text{ dB}$ em $\sigma^2 = 0.01$, limitada fundamentalmente pela parcela de ruído branco sobreposta ao espectro da voz.

### Aula 08 — Projeto de Filtros FIR
1. **Síntese pelo Método das Janelas e Fenômeno de Gibbs:** A multiplicação temporal $h[n] = h_d[n] w[n]$ corresponde à convolução periódica entre o módulo ideal e o espectro da janela. A ordem $M \in \{20, 50, 100\}$ governa inversamente a largura de transição ($\Delta\omega \propto 1/M$), enquanto o formato da janela determina a atenuação na faixa de rejeição: da janela retangular ($A_s \approx -21\text{ dB}$, com *overshoot* constante de Gibbs de $\approx 9\%$) até Hamming ($-53\text{ dB}$) e Blackman ($-74\text{ dB}$), distinguindo-se também as janelas Triangular (bordas não-nulas) e Bartlett ($w[0]=w[M]=0$).
2. **Fase Linear Tipo I e Respostas Ideais em Partes:** Com $M$ par e simetria $h[n] = h[M-n]$, todos os filtros possuem atraso de grupo constante $\tau_g = M/2$, polos exclusivos em $z=0$ e zeros recíprocos conjugados. Enquanto respostas com descontinuidades de salto (Q2a e corte em $\pi/2$ na Q2c) exibem oscilações de Gibbs na janela retangular, o módulo triangular contínuo (Q2b) possui $h_d[n] \propto \text{sinc}^2$ com decaimento $\mathcal{O}(1/n^2)$, eliminando o fenômeno de Gibbs ($\text{RMSE} = 0.00057$ em $M=100$).
3. **Restauração de Áudio FIR vs. IIR e Imunidade sob Quantização:** A cascata de 3 filtros FIR de ordem $100$ (Hamming) elevou a SNR de $+4.36\text{ dB}$ para $+7.96\text{ dB}$ ($\Delta\text{SNR} = +3.60\text{ dB}$ em $\sigma^2 = 0.01$), superando os $+5.24\text{ dB}$ da cascata IIR graças à preservação exata da fase linear e ao ganho plano sem ressonância, além de manter estabilidade BIBO incondicional (polos fixos em $z=0$) em todas as resoluções $b \in \{2, 4, 8, 16\}\text{ bits}$.

---

## Autores

- **Clael Vítor** — [claelv](https://github.com/claelv) — [claelvitor@gmail.com](mailto:claelvitor@gmail.com)
- **Arthur Machado**
- **Leonardo Martins**

**Disciplina:** Processamento de Sinais I (**GELE7317**)  
**Curso:** Engenharia de Telecomunicações
