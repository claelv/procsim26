# Processamento de Sinais I

Repositório contendo os códigos e arquivos utilizados nas aulas práticas da disciplina de Processamento de Sinais I (**GELE7317**).

---

## Conteúdo

- **Aula 01** — *Sinais e Sistemas no Domínio do Tempo*
- **Aula 02** — *Amostragem, Reconstrução e Aliasing no Domínio da Frequência*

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

Você pode reproduzir os experimentos de duas formas:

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
O notebook contém os gráficos integrados, formatação matemática dos conceitos, reprodutores de áudio para cada sinal processado e discussões dos resultados.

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
└── aula-02/
    ├── codigo/
    │   ├── pratica2.ipynb            # Notebook documentado e executado
    │   └── pratica2.py               # Script modular de execução direta
    ├── dados/
    │   ├── handel.wav                # Trecho do coro 'Messiah' de Handel
    │   ├── h_banheiro.wav            # Resposta ao impulso acústica de um banheiro
    │   └── sinal_taca.wav            # Sinal de ressonância acústica de uma taça
    └── resultados/
        ├── q1_espectros.png          # Aliasing em senoides de alta frequência
        ├── q2_chirp_espectros.png    # Densidade espectral em chirps lineares, quadráticos e logarítmicos
        ├── q3_handel_espectro.png    # Espectro de magnitude do sinal handel.wav
        ├── q4_subamostragem.png      # Subamostragem direta (ocorrência de aliasing)
        ├── q5_resample_down.png      # Reamostragem com scipy.signal.resample
        ├── q6_sobreamostragem.png    # Sobreamostragem por inserção de zeros (imagens espectrais)
        ├── q7_resample_up.png        # Sobreamostragem interpolada com scipy.signal.resample
        ├── q8_tempo_amostragem.png   # Amostragem na taxa de Nyquist
        ├── q8_espectros.png          # Espectro e cancelamento da componente senoidal crítica
        ├── q8_reconstrucao.png       # Comparação de reconstrução: Sinc vs. ZOH
        ├── q9_espectros_h_taca.png   # Espectros da resposta ao impulso e da taça
        └── q10_espectros_respostas.png # Espectros das respostas por convolução acústica
```

---

## Resultados e Discussão Teórica (Aula 02)

Os resultados obtidos confirmam princípios fundamentais da teoria de amostragem de sinais:

1. **Aliasing em Senoides ($f > f_s/2$):** A amostragem de uma senoide de $50\text{ kHz}$ com $f_s = 44.1\text{ kHz}$ provoca o rebatimento da componente para $|50000 - 44100| = 5900\text{ Hz}$, gerando uma frequência espúria na banda base.
2. **Distribuição Espectral em Chirps:** O chirp linear exibe densidade espectral uniforme. Nos chirps quadrático e logarítmico, a maior permanência nas baixas frequências concentra maior magnitude espectral no início da faixa.
3. **Subamostragem Direta vs. Interpolação:** A decimação manual sem filtragem antialiasing prévia gera sobreposição espectral destrutiva. O método `scipy.signal.resample` limita o conteúdo espectral na transformada de Fourier, preservando a coerência na nova taxa de amostragem.
4. **Sobreamostragem e Imagens Espectrais:** A inserção de zeros introduz réplicas periódicas do espectro original ao longo da nova banda de Nyquist. A interpolação por Fourier via `resample` reconstrói valores contínuos sem réplicas.
5. **A Limitação Crítica da Taxa Exata de Nyquist:** No sinal $x(t) = \cos(2000\pi t) + \sin(5000\pi t)$, a taxa de Nyquist é exatamente $5\text{ kHz}$. Como a componente senoidal de $2.5\text{ kHz}$ é amostrada em seus cruzamentos por zero ($\sin(\pi n) = 0$), ela desaparece das amostras discretas, impedindo sua recuperação por interpolação Sinc. Isso comprova a necessidade de sobreamostragem ($f_s > 2 f_{\text{max}}$) em sistemas práticos.
6. **Convolução Acústica:** A reverberação do ambiente age como uma filtragem linear invariante no tempo cuja resposta em frequência multiplica a transformada do sinal de entrada, necessitando de taxas de amostragem compatibilizadas antes do processamento.

---

## Autores

- **Clael Vítor** — [claelv](https://github.com/claelv) — [claelvitor@gmail.com](mailto:claelvitor@gmail.com)
- **Arthur Machado**
- **Leonardo Martins**

**Disciplina:** Processamento de Sinais I (**GELE7317**)  
**Curso:** Engenharia de Telecomunicações
