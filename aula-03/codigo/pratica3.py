# GELE7317 - Processamento de Sinais I
# Aula Prática 3 (AP3) - Transformada z
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são analisados os conceitos fundamentais da transformada z:
# diagramas de polos e zeros, resposta em frequência, filtragem de sinais de áudio,
# projeto e estabilidade de filtros inversos e aproximações FIR de sistemas IIR.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import freqz, tf2zpk, lfilter

# Diretórios de dados e resultados seguindo a estrutura padrão
pasta_dados = "dados" if os.path.exists("dados") else "../dados"
pasta_res = "resultados" if os.path.exists("resultados") else "../resultados"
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

def plot_zplane_ax(b, a, ax, title="Polos e Zeros"):
    """
    Desenha o diagrama de polos e zeros em um eixo (ax) do Matplotlib.
    """
    z, p, k = tf2zpk(b, a)
    theta = np.linspace(0, 2 * np.pi, 500)
    ax.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5, label='Círculo unitário')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.6)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.6)

    if len(z) > 0:
        ax.plot(np.real(z), np.imag(z), 'o', markersize=7, markeredgewidth=1.5,
                markerfacecolor='none', markeredgecolor='tab:blue', label=f'Zeros ({len(z)})')
    if len(p) > 0:
        ax.plot(np.real(p), np.imag(p), 'x', markersize=7, markeredgewidth=1.8,
                color='tab:red', label=f'Polos ({len(p)})')

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Re{z}")
    ax.set_ylabel("Im{z}")
    ax.set_aspect('equal', 'box')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.legend(loc='upper right', fontsize=8)


# =====================================================================
# Questão 1: Resposta em Frequência e Diagrama de Polos e Zeros de H1(z)
# =====================================================================
print("--- EXECUTANDO QUESTÃO 1 ---")
# H(z) = 1 + 0.49*z^-2 + 0.2401*z^-6 - 0.0576*z^-8 - 0.0282*z^-10 - 0.0138*z^-12
b1 = np.zeros(13)
b1[0] = 1.0
b1[2] = 0.49
b1[6] = 0.2401
b1[8] = -0.0576
b1[10] = -0.0282
b1[12] = -0.0138
a1 = np.array([1.0])

# Resposta em frequência
w1, H1 = freqz(b1, a1, worN=2048)
zeros_1, polos_1, _ = tf2zpk(b1, a1)

print(f"Número de zeros de H1(z): {len(zeros_1)}")
print(f"Módulo máximo dos zeros: {np.max(np.abs(zeros_1)):.4f}")
print("Como todos os zeros têm módulo < 1, o sistema H1(z) é de FASE MÍNIMA.")
print("Como todos os 12 polos estão na origem (z = 0), o sistema FIR é estritamente ESTÁVEL.")

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

# Diagrama de polos e zeros
plot_zplane_ax(b1, a1, axs[0], title="Diagrama de Polos e Zeros de H1(z)")

# Magnitude em dB
axs[1].plot(w1 / np.pi, 20 * np.log10(np.maximum(np.abs(H1), 1e-6)), color='tab:blue', linewidth=1.5)
axs[1].set_title("Resposta em Magnitude de H1(z)", fontsize=11)
axs[1].set_xlabel("Frequência Normalizada [× π rad/amostra]")
axs[1].set_ylabel("Magnitude [dB]")
axs[1].grid(True, linestyle='--', alpha=0.5)

# Fase em radianos
axs[2].plot(w1 / np.pi, np.unwrap(np.angle(H1)), color='tab:orange', linewidth=1.5)
axs[2].set_title("Resposta em Fase de H1(z)", fontsize=11)
axs[2].set_xlabel("Frequência Normalizada [× π rad/amostra]")
axs[2].set_ylabel("Fase Desenrolada [rad]")
axs[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_freq_pz.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 2: Filtragem do Arquivo handel.wav com H1(z)
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 2 ---")
caminho_handel = os.path.join(pasta_dados, "handel.wav")
fs_audio, audio_raw = wavfile.read(caminho_handel)

# Normalização para ponto flutuante em [-1, 1]
if audio_raw.dtype == np.int16:
    audio = audio_raw.astype(np.float64) / 32768.0
else:
    audio = audio_raw.astype(np.float64)

# Filtragem com H1(z)
y1 = lfilter(b1, a1, audio)

# Cálculo dos espectros
f_audio, mag_audio = calculate_spectrum(audio, fs_audio)
f_y1, mag_y1 = calculate_spectrum(y1, fs_audio)

fig, axs = plt.subplots(2, 1, figsize=(14, 8))

# Forma de onda no tempo (trecho de 500 amostras)
n_amostras = 500
t_axis = np.arange(n_amostras) / fs_audio * 1000  # em ms
axs[0].plot(t_axis, audio[:n_amostras], label="Original (handel.wav)", color='tab:blue', alpha=0.8)
axs[0].plot(t_axis, y1[:n_amostras], label="Filtrado y1[n]", color='tab:red', linestyle='--', alpha=0.8)
axs[0].set_title("Comparação Temporal dos Sinais (Primeiras 500 Amostras)", fontsize=11)
axs[0].set_xlabel("Tempo [ms]")
axs[0].set_ylabel("Amplitude")
axs[0].legend()
axs[0].grid(True, linestyle='--', alpha=0.5)

# Espectro de magnitude
axs[1].plot(f_audio, mag_audio, label="Espectro Original", color='tab:blue', alpha=0.7)
axs[1].plot(f_y1, mag_y1, label="Espectro Filtrado y1[n]", color='tab:red', alpha=0.7)
axs[1].set_title("Comparação dos Espectros de Magnitude", fontsize=11)
axs[1].set_xlabel("Frequência [Hz]")
axs[1].set_ylabel("Magnitude Normalizada")
axs[1].set_xlim(0, fs_audio / 2)
axs[1].legend()
axs[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q2_audio_espectro.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 3: Projeto do Filtro Inverso e Recuperação do Áudio Original
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 3 ---")
# Filtro inverso: H_inv1(z) = 1 / H1(z) -> b_inv = [1], a_inv = b1
b_inv1 = np.array([1.0])
a_inv1 = b1.copy()

# Como H1(z) é de fase mínima (todos os zeros no interior do círculo unitário),
# os polos de H_inv1(z) estão estritamente dentro do círculo unitário.
z_inv1, p_inv1, _ = tf2zpk(b_inv1, a_inv1)
w_inv1, H_inv1 = freqz(b_inv1, a_inv1, worN=2048)

print(f"Módulo máximo dos polos de H_inv1(z): {np.max(np.abs(p_inv1)):.4f}")
print("Como todos os polos estão dentro do círculo unitário, o filtro inverso causal é ESTÁVEL.")

# Recuperação do sinal de áudio
x_rec1 = lfilter(b_inv1, a_inv1, y1)

# Avaliação métrica de erro
erro1 = audio - x_rec1
mse1 = np.mean(erro1**2)
snr1 = 10 * np.log10(np.sum(audio**2) / np.sum(erro1**2))
print(f"MSE de recuperação: {mse1:.3e}")
print(f"SNR de recuperação: {snr1:.2f} dB")

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

# Polos e zeros do inverso
plot_zplane_ax(b_inv1, a_inv1, axs[0], title="Diagrama P/Z de H_inv1(z)")

# Resposta em magnitude do inverso
axs[1].plot(w_inv1 / np.pi, 20 * np.log10(np.maximum(np.abs(H_inv1), 1e-6)), color='tab:purple', linewidth=1.5)
axs[1].set_title("Magnitude de H_inv1(z)", fontsize=11)
axs[1].set_xlabel("Frequência Normalizada [× π rad/amostra]")
axs[1].set_ylabel("Magnitude [dB]")
axs[1].grid(True, linestyle='--', alpha=0.5)

# Comparação no tempo e sinal de erro residual
axs[2].plot(t_axis, audio[:n_amostras], label="Original x[n]", color='tab:blue', alpha=0.8)
axs[2].plot(t_axis, x_rec1[:n_amostras], label="Recuperado x̂[n]", color='tab:green', linestyle=':', alpha=0.8)
axs[2].plot(t_axis, erro1[:n_amostras], label="Erro residual e[n]", color='tab:red', alpha=0.8)
axs[2].set_title(f"Recuperação (MSE = {mse1:.1e}, SNR = {snr1:.1f} dB)", fontsize=11)
axs[2].set_xlabel("Tempo [ms]")
axs[2].set_ylabel("Amplitude")
axs[2].legend(loc='upper right', fontsize=8)
axs[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q3_recuperacao.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 4: Filtros IIR Paramétricos (Filtros Pente)
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 4 ---")
# H(z) = (1 - z^-L) / (1 - a*z^-L) para a in {0.7, 0.9} e L in {1, 4, 10}
valores_a = [0.7, 0.9]
valores_L = [1, 4, 10]

filtros_q4 = {}

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

for col_idx, L in enumerate(valores_L):
    # Linha 0: Resposta em magnitude
    ax_mag = axs[0, col_idx]
    # Linha 1: Diagrama de polos e zeros para a=0.7 e a=0.9
    ax_pz = axs[1, col_idx]

    theta = np.linspace(0, 2 * np.pi, 500)
    ax_pz.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.4, label='Círculo unitário')
    ax_pz.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax_pz.axvline(0, color='gray', linestyle=':', alpha=0.5)

    for a in valores_a:
        b = np.zeros(L + 1)
        b[0] = 1.0
        b[L] = -1.0

        a_den = np.zeros(L + 1)
        a_den[0] = 1.0
        a_den[L] = -a

        filtros_q4[(a, L)] = (b, a_den)

        w, H = freqz(b, a_den, worN=2048)
        z, p, _ = tf2zpk(b, a_den)

        cor = 'tab:blue' if a == 0.7 else 'tab:orange'
        ax_mag.plot(w / np.pi, 20 * np.log10(np.maximum(np.abs(H), 1e-4)),
                    label=f"a = {a}", color=cor, linewidth=1.5)

        # Plot de polos
        ax_pz.plot(np.real(p), np.imag(p), 'x', markersize=8, markeredgewidth=2,
                   color=cor, label=f'Polos (a={a})')

    # Plot de zeros comuns aos dois valores de 'a'
    ax_pz.plot(np.real(z), np.imag(z), 'o', markersize=8, markeredgewidth=1.5,
               markerfacecolor='none', markeredgecolor='tab:green', label=f'Zeros (L={L})')

    ax_mag.set_title(f"Resposta em Frequência (L = {L})", fontsize=11)
    ax_mag.set_xlabel("Frequência Normalizada [× π rad/amostra]")
    ax_mag.set_ylabel("Magnitude [dB]")
    ax_mag.grid(True, linestyle='--', alpha=0.5)
    ax_mag.legend(loc='lower left', fontsize=9)
    ax_mag.set_ylim(-40, 10)

    ax_pz.set_title(f"Polos e Zeros (L = {L})", fontsize=11)
    ax_pz.set_xlabel("Re{z}")
    ax_pz.set_ylabel("Im{z}")
    ax_pz.set_aspect('equal', 'box')
    ax_pz.grid(True, linestyle='--', alpha=0.5)
    ax_pz.set_xlim(-1.4, 1.4)
    ax_pz.set_ylim(-1.4, 1.4)
    ax_pz.legend(loc='upper right', fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q4_sistemas_comb.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 5: Filtragem do Arquivo handel.wav com os Filtros da Questão 4
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 5 ---")
sinais_filtrados_q4 = {}

fig, axs = plt.subplots(3, 1, figsize=(14, 11))

for idx_L, L in enumerate(valores_L):
    ax = axs[idx_L]
    ax.plot(f_audio, mag_audio, label="Original", color='gray', alpha=0.5, linewidth=1)

    for a in valores_a:
        b, a_den = filtros_q4[(a, L)]
        y_comb = lfilter(b, a_den, audio)
        sinais_filtrados_q4[(a, L)] = y_comb

        f_filt, mag_filt = calculate_spectrum(y_comb, fs_audio)
        cor = 'tab:blue' if a == 0.7 else 'tab:orange'
        ax.plot(f_filt, mag_filt, label=f"Filtrado (a={a}, L={L})", color=cor, alpha=0.8, linewidth=1.2)

    ax.set_title(f"Espectro de Magnitude com Filtros Pente (L = {L})", fontsize=11)
    ax.set_xlabel("Frequência [Hz]")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0, fs_audio / 2)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q5_audio_filtrado.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 6: Projeto dos Filtros Inversos dos Sistemas da Questão 4
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 6 ---")
# Filtro inverso: H_inv(z) = (1 - a*z^-L) / (1 - z^-L)
# Numerador do inverso: a_den de H(z)
# Denominador do inverso: b de H(z)

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

for col_idx, L in enumerate(valores_L):
    ax_mag = axs[0, col_idx]
    ax_pz = axs[1, col_idx]

    theta = np.linspace(0, 2 * np.pi, 500)
    ax_pz.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.4, label='Círculo unitário')
    ax_pz.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax_pz.axvline(0, color='gray', linestyle=':', alpha=0.5)

    w_grid = np.linspace(1e-4, np.pi, 2048)

    for a in valores_a:
        b, a_den = filtros_q4[(a, L)]
        b_inv = a_den.copy()
        a_inv = b.copy()

        # Filtragem inversa para recuperação
        y_comb = sinais_filtrados_q4[(a, L)]
        x_rec_comb = lfilter(b_inv, a_inv, y_comb)

        erro_comb = audio - x_rec_comb
        mse_comb = np.mean(erro_comb**2)
        snr_comb = 10 * np.log10(np.sum(audio**2) / np.sum(erro_comb**2))
        print(f"Recuperação Q6 (a={a}, L={L}): MSE = {mse_comb:.3e}, SNR = {snr_comb:.2f} dB")

        w_inv, H_inv = freqz(b_inv, a_inv, worN=w_grid)
        z_inv, p_inv, _ = tf2zpk(b_inv, a_inv)

        cor = 'tab:blue' if a == 0.7 else 'tab:orange'
        ax_mag.plot(w_inv / np.pi, 20 * np.log10(np.maximum(np.abs(H_inv), 1e-4)),
                    label=f"a = {a}", color=cor, linewidth=1.5)

        # Plot dos zeros do inverso
        ax_pz.plot(np.real(z_inv), np.imag(z_inv), 'o', markersize=7, markeredgewidth=1.5,
                   markerfacecolor='none', markeredgecolor=cor, label=f'Zeros (a={a})')

    # Plot dos polos do inverso (sobre o círculo unitário em raízes da unidade)
    ax_pz.plot(np.real(p_inv), np.imag(p_inv), 'x', markersize=8, markeredgewidth=2,
               color='tab:red', label=f'Polos no Círculo (L={L})')

    ax_mag.set_title(f"Magnitude do Filtro Inverso (L = {L})", fontsize=11)
    ax_mag.set_xlabel("Frequência Normalizada [× π rad/amostra]")
    ax_mag.set_ylabel("Magnitude [dB]")
    ax_mag.grid(True, linestyle='--', alpha=0.5)
    ax_mag.legend(loc='upper left', fontsize=9)

    ax_pz.set_title(f"Polos e Zeros do Inverso (L = {L})", fontsize=11)
    ax_pz.set_xlabel("Re{z}")
    ax_pz.set_ylabel("Im{z}")
    ax_pz.set_aspect('equal', 'box')
    ax_pz.grid(True, linestyle='--', alpha=0.5)
    ax_pz.set_xlim(-1.4, 1.4)
    ax_pz.set_ylim(-1.4, 1.4)
    ax_pz.legend(loc='upper right', fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q6_recuperacao_q4.png"), dpi=300)
plt.close()


# =====================================================================
# Questão 7: Aproximações FIR dos Filtros Inversos
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 7 ---")
ordens_fir = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500]

snr_fir_q3 = []
mse_fir_q3 = []

snr_fir_q6 = []
mse_fir_q6 = []

# Referência de filtro da Questão 6: a = 0.7, L = 4
b_comb_ref, a_comb_ref = filtros_q4[(0.7, 4)]
b_inv_comb_ref = a_comb_ref.copy()
a_inv_comb_ref = b_comb_ref.copy()
y_comb_ref = sinais_filtrados_q4[(0.7, 4)]

for N in ordens_fir:
    # Impulso unitário com comprimento N + 1
    delta = np.zeros(N + 1)
    delta[0] = 1.0

    # 1. Aproximação FIR do inverso de Q3
    h_fir_q3 = lfilter(b_inv1, a_inv1, delta)
    x_rec_fir_q3 = lfilter(h_fir_q3, [1.0], y1)
    erro_q3 = audio - x_rec_fir_q3
    mse_val_q3 = np.mean(erro_q3**2)
    snr_val_q3 = 10 * np.log10(np.sum(audio**2) / np.sum(erro_q3**2))
    snr_fir_q3.append(snr_val_q3)
    mse_fir_q3.append(mse_val_q3)

    # 2. Aproximação FIR do inverso de Q6 (a=0.7, L=4)
    h_fir_q6 = lfilter(b_inv_comb_ref, a_inv_comb_ref, delta)
    x_rec_fir_q6 = lfilter(h_fir_q6, [1.0], y_comb_ref)
    erro_q6 = audio - x_rec_fir_q6
    mse_val_q6 = np.mean(erro_q6**2)
    snr_val_q6 = 10 * np.log10(np.sum(audio**2) / np.sum(erro_q6**2))
    snr_fir_q6.append(snr_val_q6)
    mse_fir_q6.append(mse_val_q6)

print("\nResultados da aproximação FIR para H_inv1 (Q3):")
for N, s, m in zip(ordens_fir, snr_fir_q3, mse_fir_q3):
    print(f"  Ordem N = {N:3d} -> SNR = {s:6.2f} dB, MSE = {m:.3e}")

print("\nResultados da aproximação FIR para H_inv_comb (Q6, a=0.7, L=4):")
for N, s, m in zip(ordens_fir, snr_fir_q6, mse_fir_q6):
    print(f"  Ordem N = {N:3d} -> SNR = {s:6.2f} dB, MSE = {m:.3e}")

# Gráficos da Questão 7
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# SNR vs Ordem do Filtro FIR
axs[0].plot(ordens_fir, snr_fir_q3, 'o-', color='tab:green', linewidth=1.8, label="Inverso H1(z) - Fase Mínima")
axs[0].plot(ordens_fir, snr_fir_q6, 's--', color='tab:purple', linewidth=1.8, label="Inverso Pente (a=0.7, L=4)")
axs[0].set_title("Qualidade da Reconstrução (SNR) vs. Ordem do Filtro FIR", fontsize=11)
axs[0].set_xlabel("Ordem do Filtro FIR (N)")
axs[0].set_ylabel("SNR de Reconstrução [dB]")
axs[0].grid(True, linestyle='--', alpha=0.5)
axs[0].legend()

# Comparação da Resposta ao Impulso Truncada (N = 100)
delta_100 = np.zeros(101)
delta_100[0] = 1.0
h_ex_q3 = lfilter(b_inv1, a_inv1, delta_100)
h_ex_q6 = lfilter(b_inv_comb_ref, a_inv_comb_ref, delta_100)
n_idx = np.arange(101)

axs[1].stem(n_idx[:60], h_ex_q3[:60], linefmt='g-', markerfmt='go', basefmt='k-', label="h_inv1[n] (Decai a zero)")
axs[1].stem(n_idx[:60], h_ex_q6[:60], linefmt='m--', markerfmt='ms', basefmt='k-', label="h_inv_comb[n] (Não decai)")
axs[1].set_title("Resposta ao Impulso Truncada dos Inversos (Primeiras 60 amostras)", fontsize=11)
axs[1].set_xlabel("Amostra n")
axs[1].set_ylabel("Amplitude")
axs[1].grid(True, linestyle='--', alpha=0.5)
axs[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q7_fir_aproximacao.png"), dpi=300)
plt.close()

print("\n--- PRÁTICA 3 CONCLUÍDA COM SUCESSO! ---")
