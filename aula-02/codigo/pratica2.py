# GELE7317 - Processamento de Sinais I
# Aula Prática 2 (AP2) - Amostragem
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são analisados os efeitos da amostragem no domínio da frequência, incluindo aliasing, subamostragem, sobreamostragem, reamostragem e reconstrução de sinais. Também são avaliados os espectros de sinais de áudio e das respostas obtidas por convolução com uma resposta ao impulso acústica.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import chirp, resample, convolve
from IPython.display import Audio, display
import os

# Criação da pasta de resultados para seguir o guia de reprodutibilidade
pasta_res = "resultados" if os.path.exists("resultados") or not os.path.exists("../resultados") else "../resultados"
os.makedirs(pasta_res, exist_ok=True)

def calculate_spectrum(x, fs):
    """
    Calcula o espectro de magnitude bilateral normalizado de um sinal discreto.
    Retorna:
        freq_shift: vetor de frequências centradas [-fs/2, fs/2) [Hz]
        magnitude: magnitude normalizada da DFT
    """
    N = len(x)
    X = np.fft.fft(x)
    freq = np.fft.fftfreq(N, d=1/fs)

    X_shift = np.fft.fftshift(X)
    freq_shift = np.fft.fftshift(freq)
    magnitude = np.abs(X_shift) / N
    return freq_shift, magnitude


# Questão 1: Sinais Senoidais e Efeito de Aliasing
# O objetivo é observar como frequências acima do limite de Nyquist são interpretadas erroneamente pelo sistema digital.

print("--- EXECUTANDO QUESTÃO 1 ---")
fs_q1 = 44100
duracao_q1 = 1.0
t_q1 = np.arange(0, duracao_q1, 1/fs_q1)
frequencias_q1 = [500, 5000, 10000, 50000]

plt.figure(figsize=(14, 10))
for idx, f in enumerate(frequencias_q1, 1):
    x = np.cos(2 * np.pi * f * t_q1)
    f_axis, mag = calculate_spectrum(x, fs_q1)

    plt.subplot(4, 1, idx)
    plt.plot(f_axis, mag, color='tab:blue')
    plt.title(f"Espectro de cos(2π·{f}·t) com fs = {fs_q1} Hz")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(-fs_q1/2, fs_q1/2)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q1_espectros.png", dpi=300)
plt.show()


# Comentário Q1(b):
# Para f = 500, 5000 e 10000 Hz, a frequência está abaixo do limite de Nyquist (fs/2 = 22050 Hz), logo os picos no espectro aparecem exatamente em ±f com magnitude 0.5. Para f = 50000 Hz, o critério de Nyquist é violado (50000 > 22050 Hz), ocorrendo o fenômeno de ALIASING (rebatimento espectral). O pico aparente ocorre em |50000 - 44100| = 5900 Hz, gerando uma frequência espúria audível/visível.

# Questão 2: Chirps (Linear, Quadrático e Logarítmico)
# Estudo da concentração de energia em sinais com varredura de frequência.

fs_q2 = 44100
duracao_q2 = 5.0
f0, f1 = 500, 10000
t_q2 = np.arange(0, duracao_q2, 1/fs_q2)

chirp_lin = chirp(t_q2, f0=f0, f1=f1, t1=duracao_q2, method="linear")
chirp_quad = chirp(t_q2, f0=f0, f1=f1, t1=duracao_q2, method="quadratic")
chirp_log = chirp(t_q2, f0=f0, f1=f1, t1=duracao_q2, method="logarithmic")

chirps = {"Linear": chirp_lin, "Quadrático": chirp_quad, "Logarítmico": chirp_log}

plt.figure(figsize=(14, 8))
for idx, (nome, sig) in enumerate(chirps.items(), 1):
    f_axis, mag = calculate_spectrum(sig, fs_q2)
    plt.subplot(3, 1, idx)
    plt.plot(f_axis, mag, color='tab:orange')
    plt.title(f"Espectro do Chirp com Varredura {nome} (500 Hz a 10000 Hz)")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(0, 12000)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q2_chirp_espectros.png", dpi=300)
plt.show()


# Comentário Q2(b):
# Todos os chirps concentram energia na faixa de 500 Hz a 10 kHz. No linear, o patamar espectral é plano. No quadrático e logarítmico, o sinal permanece mais tempo nas baixas frequências, concentrando maior magnitude espectral no início.

# Questão 3: Espectro de handel.wav

caminho_handel = "dados/handel.wav" if os.path.exists("dados/handel.wav") else ("../dados/handel.wav" if os.path.exists("../dados/handel.wav") else "handel.wav")
fs_handel, handel = wavfile.read(caminho_handel)

if handel.ndim > 1:
    handel = handel.mean(axis=1)
handel = handel.astype(float) / np.max(np.abs(handel))

f_handel, mag_handel = calculate_spectrum(handel, fs_handel)

plt.figure(figsize=(14, 4))
plt.plot(f_handel, mag_handel, color='tab:green')
plt.title("Espectro de Magnitude - handel.wav")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_handel/2)
plt.grid(True)
plt.savefig(f"{pasta_res}/q3_handel_espectro.png", dpi=300)
plt.show()


# Comentário Q3(b):
# O espectro de handel.wav é mais complexo do que o de uma senoide isolada, pois o áudio contém várias componentes de frequência simultâneas. Como a frequência de amostragem do arquivo é 8.192 Hz, o maior valor de frequência representável sem aliasing é 4.096 Hz.

# Questões 4 e 5: Subamostragem manual e scipy.signal.resample
# A subamostragem manual seleciona uma amostra a cada M sem realizar filtragem prévia. Em seguida, o resultado é comparado com a reamostragem realizada por scipy.signal.resample, que trabalha no domínio da Fourier e limita o conteúdo espectral à nova taxa de amostragem.

def downsample(x, M):
    """Subamostragem direta: seleciona 1 a cada M amostras, y[n] = x[nM]."""
    return x[::M]

fatores_M = [2, 4, 8]

plt.figure(figsize=(14, 9))
plt.subplot(4, 1, 1)
plt.plot(f_handel, mag_handel, color="black")
plt.title("Original handel.wav")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_handel/2)
plt.grid(True)

sinais_sub = {}
for idx, M in enumerate(fatores_M, 2):
    fs_sub = fs_handel / M
    y_sub = downsample(handel, M)
    sinais_sub[M] = (y_sub, fs_sub)
    f_sub, m_sub = calculate_spectrum(y_sub, fs_sub)

    plt.subplot(4, 1, idx)
    plt.plot(f_sub, m_sub)
    plt.title(f"Subamostragem manual M={M} (fs_nova = {fs_sub:.1f} Hz)")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(0, fs_sub/2)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q4_subamostragem.png", dpi=300)
plt.show()

print("Áudios subamostrados manualmente:")
for M in fatores_M:
    y_sub, fs_sub = sinais_sub[M]
    print(f"M={M} | fs={fs_sub:.1f} Hz")
    display(Audio(y_sub, rate=int(fs_sub)))


# Questão 5: comparação com scipy.signal.resample
plt.figure(figsize=(14, 8))
sinais_sub_scipy = {}

for idx, M in enumerate(fatores_M, 1):
    num_amostras_resample = round(len(handel) / M)
    y_scipy = resample(handel, num_amostras_resample)
    fs_sub = fs_handel / M
    sinais_sub_scipy[M] = (y_scipy, fs_sub)
    f_res, m_res = calculate_spectrum(y_scipy, fs_sub)

    plt.subplot(3, 1, idx)
    plt.plot(f_res, m_res, color="purple")
    plt.title(f"scipy.signal.resample - M={M} (fs_nova = {fs_sub:.1f} Hz)")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(0, fs_sub/2)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q5_resample_down.png", dpi=300)
plt.show()

print("Áudios reamostrados com scipy.signal.resample:")
for M in fatores_M:
    y_scipy, fs_sub = sinais_sub_scipy[M]
    print(f"M={M} | fs={fs_sub:.1f} Hz")
    display(Audio(y_scipy, rate=int(fs_sub)))


# Comentário Q4(e) e Q5:
# Na subamostragem manual, a nova frequência de amostragem é reduzida sem retirar previamente as componentes acima do novo limite de Nyquist. Essas componentes se sobrepõem à faixa útil e aparecem como aliasing. Já scipy.signal.resample realiza a reamostragem no domínio da Fourier, reduzindo o conteúdo que não pode ser representado na nova taxa. Por isso, o espectro obtido é mais coerente com a nova banda disponível e apresenta menos distorção por aliasing.

# Questões 6 e 7: Sobreamostragem por inserção de zeros e scipy.signal.resample
# Na sobreamostragem manual são inseridos L-1 zeros entre amostras consecutivas. Esse procedimento aumenta a taxa de amostragem, mas cria réplicas do espectro. Depois, o resultado é comparado com a interpolação obtida por scipy.signal.resample.

def upsample(x, L):
    """Sobreamostragem por inserção de L-1 zeros entre amostras consecutivas."""
    y = np.zeros(len(x) * L, dtype=x.dtype)
    y[::L] = x
    return y

fatores_L = [2, 4, 8]

plt.figure(figsize=(14, 9))
sinais_up = {}
for idx, L in enumerate(fatores_L, 1):
    fs_up = fs_handel * L
    y_up = upsample(handel, L)
    sinais_up[L] = (y_up, fs_up)
    f_up, m_up = calculate_spectrum(y_up, fs_up)

    plt.subplot(3, 1, idx)
    plt.plot(f_up, m_up, color="teal")
    plt.title(f"Sobreamostragem manual L={L} (fs_nova = {fs_up:.0f} Hz)")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(0, fs_up/2)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q6_sobreamostragem.png", dpi=300)
plt.show()

print("Áudios sobreamostrados por inserção de zeros:")
for L in fatores_L:
    y_up, fs_up = sinais_up[L]
    print(f"L={L} | fs={fs_up:.0f} Hz")
    display(Audio(y_up, rate=int(fs_up)))


# Questão 7: sobreamostragem com scipy.signal.resample
plt.figure(figsize=(14, 8))
sinais_up_scipy = {}

for idx, L in enumerate(fatores_L, 1):
    num_amostras_up = len(handel) * L
    y_scipy_up = resample(handel, num_amostras_up)
    fs_up = fs_handel * L
    sinais_up_scipy[L] = (y_scipy_up, fs_up)
    f_res_up, m_res_up = calculate_spectrum(y_scipy_up, fs_up)

    plt.subplot(3, 1, idx)
    plt.plot(f_res_up, m_res_up, color="crimson")
    plt.title(f"scipy.signal.resample - L={L} (fs_nova = {fs_up:.0f} Hz)")
    plt.xlabel("Frequência [Hz]")
    plt.ylabel("Magnitude")
    plt.xlim(0, fs_up/2)
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q7_resample_up.png", dpi=300)
plt.show()

print("Áudios sobreamostrados com scipy.signal.resample:")
for L in fatores_L:
    y_scipy_up, fs_up = sinais_up_scipy[L]
    print(f"L={L} | fs={fs_up:.0f} Hz")
    display(Audio(y_scipy_up, rate=int(fs_up)))


# Comentário Q6(e) e Q7:
# A inserção de zeros aumenta a frequência de amostragem, mas não cria novas informações entre as amostras originais. No espectro surgem réplicas periódicas, chamadas imagens espectrais. Já scipy.signal.resample calcula novas amostras por interpolação no domínio da Fourier, mantendo o conteúdo principal do sinal sem as mesmas réplicas produzidas pelo zero-stuffing.

# Questão 8: Amostragem Contínua, Nyquist e Reconstrução

fs_cont = 10e6
duracao_q8 = 0.01
t_cont = np.arange(0, duracao_q8, 1/fs_cont)
x_cont = np.cos(2000 * np.pi * t_cont) + np.sin(5000 * np.pi * t_cont)

# Componentes: 1 kHz e 2,5 kHz. A taxa de Nyquist é 5 kHz.
fs_nyq = 5000
t_nyq = np.arange(0, duracao_q8, 1/fs_nyq)
x_n = np.cos(2000 * np.pi * t_nyq) + np.sin(5000 * np.pi * t_nyq)

# Espectros do sinal de alta resolução e do sinal amostrado
f_cont, mag_cont = calculate_spectrum(x_cont, fs_cont)
f_nyq, mag_nyq = calculate_spectrum(x_n, fs_nyq)

plt.figure(figsize=(14, 8))
plt.subplot(2, 1, 1)
plt.plot(t_cont * 1e3, x_cont, color="black")
plt.title("Sinal x(t) no domínio do tempo")
plt.xlabel("Tempo [ms]")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(t_cont * 1e3, x_cont, label="x(t)", color="black", alpha=0.7)
plt.stem(t_nyq * 1e3, x_n, linefmt="r-", markerfmt="ro", basefmt="k-", label="Amostras x[n]")
plt.title("Amostragem com fs = 5 kHz")
plt.xlabel("Tempo [ms]")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q8_tempo_amostragem.png", dpi=300)
plt.show()

plt.figure(figsize=(14, 7))
plt.subplot(2, 1, 1)
plt.plot(f_cont, mag_cont, color="navy")
plt.title("Espectro de x(t) aproximado com fs = 10 MHz")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(-4000, 4000)
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(f_nyq, mag_nyq, color="darkorange")
plt.title("Espectro de x[n] amostrado com fs = 5 kHz")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(-fs_nyq/2, fs_nyq/2)
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q8_espectros.png", dpi=300)
plt.show()

# Reconstrução por sinc
t_grid, n_grid = np.meshgrid(t_cont, t_nyq)
x_rec_sinc = np.dot(x_n, np.sinc(fs_nyq * (t_grid - n_grid)))

# Reconstrução por pulso retangular (retenção de ordem zero)
indices_zoh = np.searchsorted(t_nyq, t_cont, side="right") - 1
indices_zoh = np.clip(indices_zoh, 0, len(x_n) - 1)
x_rec_zoh = x_n[indices_zoh]

plt.figure(figsize=(14, 5))
plt.plot(t_cont * 1e3, x_cont, "k--", label="Original", alpha=0.7)
plt.plot(t_cont * 1e3, x_rec_sinc, "g-", label="Sinc")
plt.plot(t_cont * 1e3, x_rec_zoh, "r:", label="Pulso retangular (ZOH)")
plt.title("Reconstrução a partir das amostras obtidas em fs = 5 kHz")
plt.xlabel("Tempo [ms]")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{pasta_res}/q8_reconstrucao.png", dpi=300)
plt.show()


# Comentário Q8(f):
# O sinal possui componentes em 1 kHz e 2,5 kHz, portanto a taxa de Nyquist calculada é 5 kHz. Entretanto, neste exemplo a componente senoidal de 2,5 kHz é amostrada exatamente em seus cruzamentos por zero, pois sin(5000π·n/5000) = sin(πn) = 0. Assim, essa componente desaparece das amostras e não pode ser recuperada pela interpolação sinc. O resultado mostra uma limitação importante de operar exatamente no limite de Nyquist; na prática, utiliza-se uma taxa superior a duas vezes a maior frequência. A reconstrução por pulso retangular ainda apresenta o formato em degraus esperado de uma retenção de ordem zero.

# Questões 9 e 10: Espectros da resposta ao impulso, da taça e das respostas por convolução

# Localização dos arquivos
opcoes_h = ["dados/h_banheiro.wav", "../dados/h_banheiro.wav", "h_banheiro.wav", "data_h_banheiro.wav"]
caminho_h = next((p for p in opcoes_h if os.path.exists(p)), None)
caminho_taca = "dados/sinal_taca.wav" if os.path.exists("dados/sinal_taca.wav") else ("../dados/sinal_taca.wav" if os.path.exists("../dados/sinal_taca.wav") else "sinal_taca.wav")

if caminho_h is None or not os.path.exists(caminho_taca):
    raise FileNotFoundError("Não foi possível localizar h_banheiro.wav e/ou sinal_taca.wav.")

fs_h, h_ban = wavfile.read(caminho_h)
fs_taca, s_taca = wavfile.read(caminho_taca)

if h_ban.ndim > 1:
    h_ban = h_ban.mean(axis=1)
if s_taca.ndim > 1:
    s_taca = s_taca.mean(axis=1)

h_ban = h_ban.astype(float)
s_taca = s_taca.astype(float)
h_ban = h_ban / np.max(np.abs(h_ban))
s_taca = s_taca / np.max(np.abs(s_taca))

# Questão 9: espectros de h_banheiro.wav e sinal_taca.wav
f_h, mag_h = calculate_spectrum(h_ban, fs_h)
f_taca, mag_taca = calculate_spectrum(s_taca, fs_taca)

plt.figure(figsize=(14, 7))
plt.subplot(2, 1, 1)
plt.plot(f_h, mag_h, color="steelblue")
plt.title("Espectro de h_banheiro.wav")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_h/2)
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(f_taca, mag_taca, color="darkgreen")
plt.title("Espectro de sinal_taca.wav")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_taca/2)
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q9_espectros_h_taca.png", dpi=300)
plt.show()

# Questão 10: colocar as entradas na mesma taxa da resposta ao impulso
num_handel = round(len(handel) * fs_h / fs_handel)
handel_ajustado = resample(handel, num_handel)

if fs_taca != fs_h:
    num_taca = round(len(s_taca) * fs_h / fs_taca)
    taca_ajustada = resample(s_taca, num_taca)
else:
    taca_ajustada = s_taca

y_handel = convolve(handel_ajustado, h_ban, mode="full")
y_taca = convolve(taca_ajustada, h_ban, mode="full")

# Normalização apenas para facilitar comparação e reprodução
y_handel = y_handel / np.max(np.abs(y_handel))
y_taca = y_taca / np.max(np.abs(y_taca))

f_y_handel, mag_y_handel = calculate_spectrum(y_handel, fs_h)
f_y_taca, mag_y_taca = calculate_spectrum(y_taca, fs_h)

plt.figure(figsize=(14, 7))
plt.subplot(2, 1, 1)
plt.plot(f_y_handel, mag_y_handel, color="purple")
plt.title("Espectro da resposta do banheiro ao handel.wav")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_h/2)
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(f_y_taca, mag_y_taca, color="firebrick")
plt.title("Espectro da resposta do banheiro ao sinal da taça")
plt.xlabel("Frequência [Hz]")
plt.ylabel("Magnitude")
plt.xlim(0, fs_h/2)
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{pasta_res}/q10_espectros_respostas.png", dpi=300)
plt.show()

print(f"fs handel original: {fs_handel} Hz")
print(f"fs resposta ao impulso: {fs_h} Hz")
print(f"fs taça: {fs_taca} Hz")
print(f"Amostras handel após ajuste: {len(handel_ajustado)}")
print(f"Amostras resposta handel: {len(y_handel)}")
print(f"Amostras resposta taça: {len(y_taca)}")


# Comentário Q9(b) e Q10(b):
# A resposta ao impulso apresenta conteúdo distribuído por uma faixa ampla de frequências, pois representa as diferentes contribuições do ambiente. O sinal da taça possui regiões espectrais mais concentradas, relacionadas às frequências de ressonância do objeto. Nas respostas por convolução, o espectro da entrada é modificado pelas características espectrais da resposta ao impulso. Para o handel.wav foi necessário ajustar a frequência de amostragem de 8.192 Hz para 22.050 Hz antes da convolução; o sinal da taça já possuía a mesma taxa de h_banheiro.wav.
