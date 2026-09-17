# Processamento de Sinais I

Repositório contendo os códigos e arquivos utilizados nas aulas práticas da disciplina de Processamento de Sinais I (**GELE7317**).

---

## Conteúdo

- **Aula 01** — *Sinais e Sistemas no Domínio do Tempo*
- **Aula 02** — *Amostragem, Reconstrução e Aliasing no Domínio da Frequência*
- **Aula 03** — *Transformada z, Estabilidade, Filtros Inversos e Aproximações FIR*

---

## Requisitos

Para executar os códigos e reproduzir todos os experimentos, são necessários:

- Python 3.11 ou superior
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook / JupyterLab
- SoundFile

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
└── aula-03/
    ├── codigo/
    │   ├── pratica3.ipynb            # Notebook documentado e executado
    │   └── pratica3.py               # Script modular de execução direta
    ├── dados/
    │   └── handel.wav                # Trecho do coro 'Messiah' de Handel
    └── resultados/
        ├── q1_freq_pz.png            # Polos, zeros e resposta em frequência de H1(z)
        ├── q2_audio_espectro.png     # Efeito temporal e espectral da filtragem de áudio
        ├── q3_recuperacao.png        # Projeto do filtro inverso e recuperação de áudio
        ├── q4_sistemas_comb.png      # Respostas em frequência e polos/zeros de filtros pente
        ├── q5_audio_filtrado.png     # Espectros do áudio processado com filtros pente
        ├── q6_recuperacao_q4.png     # Filtros inversos com polos sobre o círculo unitário
        └── q7_fir_aproximacao.png    # Análise de SNR vs. ordem N em aproximações FIR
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

---

## Autores

- **Clael Vítor** — [claelv](https://github.com/claelv) — [claelvitor@gmail.com](mailto:claelvitor@gmail.com)
- **Arthur Machado**
- **Leonardo Martins**

**Disciplina:** Processamento de Sinais I (**GELE7317**)  
**Curso:** Engenharia de Telecomunicações
