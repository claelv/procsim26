# GELE7317 - Processamento de Sinais I
# Aula Prática 4 (AP4) - DFT e DCT
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são estudadas as propriedades fundamentais da Transformada
# Discreta de Fourier (DFT) e da Transformada de Cosseno Discreta (DCT):
# 1. Relação entre a DTFT e a DFT (amostragem espectral e zero-padding).
# 2. Resolução espectral física versus interpolação por zero-padding.
# 3. Compactação de energia e compressão de sinais 1-D (áudio handel.wav).
# 4. Análise de energia no domínio da DCT 2-D em imagens (sosias.jpg).
# 5. Compressão de imagens em blocos (L x L) e avaliação de artefatos.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fftpack import dct, idct, dctn, idctn

# Diretórios de dados e resultados
pasta_dados = "dados" if os.path.exists("dados") else "../dados"
pasta_res = "resultados" if os.path.exists("resultados") else "../resultados"
os.makedirs(pasta_res, exist_ok=True)


# =====================================================================
# Questão 1: Comparação entre a DTFT e a DFT
# =====================================================================
print("--- EXECUTANDO QUESTÃO 1 ---")
# Sinal: x[n] = delta[n] - delta[n-1] + delta[n-2] - delta[n-3]
x_q1 = np.array([1.0, -1.0, 1.0, -1.0])
n_indices = np.arange(len(x_q1))

# DTFT analítica/contínua em [-pi, pi]
w_dtft = np.linspace(-np.pi, np.pi, 2048)
# X(e^jw) = sum_{n=0}^3 x[n] * e^(-j*w*n)
X_dtft = np.sum(x_q1[:, None] * np.exp(-1j * np.outer(n_indices, w_dtft)), axis=0)
mag_dtft = np.abs(X_dtft)

valores_N = [4, 16, 64, 1024]
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

for idx, N in enumerate(valores_N):
    ax = axs[idx // 2, idx % 2]

    # DFT com N pontos (equivalente a zero-padding de x[n] até comprimento N)
    X_dft = np.fft.fft(x_q1, n=N)
    freqs_dft = np.fft.fftfreq(N, d=1.0) * 2 * np.pi  # frequências angulares discretas [-pi, pi)

    # Centralização das frequências para plotagem simétrica em [-pi, pi]
    X_dft_shift = np.fft.fftshift(X_dft)
    freqs_shift = np.fft.fftshift(freqs_dft)
    mag_dft_shift = np.abs(X_dft_shift)

    # Curva contínua da DTFT
    ax.plot(w_dtft / np.pi, mag_dtft, color='gray', linestyle='--', linewidth=1.5,
            label="DTFT Contínua |X(e^{jω})|")

    # Amostras discretas da DFT
    if N <= 64:
        ax.stem(freqs_shift / np.pi, mag_dft_shift, linefmt='tab:blue', markerfmt='bo',
                basefmt='k-', label=f"DFT ({N} pontos)")
    else:
        ax.plot(freqs_shift / np.pi, mag_dft_shift, 'tab:red', alpha=0.8,
                label=f"DFT ({N} pontos - densa)")

    ax.set_title(f"DTFT vs. DFT (N = {N} pontos)", fontsize=11)
    ax.set_xlabel("Frequência Normalizada [× π rad/amostra]")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.2, 4.3)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_dtft_dft.png"), dpi=300)
plt.close()
print("Questão 1 finalizada com sucesso!")


# =====================================================================
# Questão 2: Resolução Espectral e Efeito do Zero-Padding
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 2 ---")
# Sinal: x(t) = sin(2*pi*t) + sin(2.2*pi*t), fs = 10 Hz
# Frequências presentes: f1 = 1.0 Hz, f2 = 1.1 Hz (Delta f = 0.1 Hz)
fs_q2 = 10.0
f1, f2 = 1.0, 1.1

# a) 64 amostras reais (T_obs = 6.4 s < 1/Delta_f = 10 s)
N1 = 64
t1 = np.arange(N1) / fs_q2
x1 = np.sin(2 * np.pi * f1 * t1) + np.sin(2 * np.pi * f2 * t1)

X1 = np.fft.fft(x1)
f_axis_1 = np.fft.fftfreq(N1, d=1/fs_q2)

# b) 64 amostras reais + 64 zeros (zero-padding N = 128)
X1_zp128 = np.fft.fft(x1, n=128)
f_axis_zp128 = np.fft.fftfreq(128, d=1/fs_q2)

# c) 128 amostras reais (T_obs = 12.8 s > 1/Delta_f = 10 s)
N2 = 128
t2 = np.arange(N2) / fs_q2
x2 = np.sin(2 * np.pi * f1 * t2) + np.sin(2 * np.pi * f2 * t2)

X2 = np.fft.fft(x2)
f_axis_2 = np.fft.fftfreq(N2, d=1/fs_q2)

# d) 128 amostras reais com zero-padding para 256 e 512 pontos (+128 e +384 zeros)
X2_zp256 = np.fft.fft(x2, n=256)
f_axis_zp256 = np.fft.fftfreq(256, d=1/fs_q2)

X2_zp512 = np.fft.fft(x2, n=512)
f_axis_zp512 = np.fft.fftfreq(512, d=1/fs_q2)

fig, axs = plt.subplots(2, 2, figsize=(15, 10))

# Subplot 1: 64 amostras reais vs. 64 amostras + zero-padding 128
ax = axs[0, 0]
idx_pos1 = f_axis_1 >= 0
idx_pos_zp = f_axis_zp128 >= 0
ax.stem(f_axis_1[idx_pos1], np.abs(X1[idx_pos1]), linefmt='tab:blue', markerfmt='bo',
        basefmt='k-', label="64 amostras reais (bin = 0.156 Hz)")
ax.plot(f_axis_zp128[idx_pos_zp], np.abs(X1_zp128[idx_pos_zp]), color='tab:red', linestyle='--',
        label="64 reais + 64 zeros (ZP = 128)")
ax.axvline(f1, color='green', linestyle=':', alpha=0.7, label=f"f1 = {f1} Hz")
ax.axvline(f2, color='purple', linestyle=':', alpha=0.7, label=f"f2 = {f2} Hz")
ax.set_title("Efeito do Zero-Padding com 64 Amostras", fontsize=11)
ax.set_xlabel("Frequência [Hz]")
ax.set_ylabel("Magnitude da DFT")
ax.set_xlim(0.5, 1.6)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=8)

# Subplot 2: Comparação de resolução: 64 amostras reais vs. 128 amostras reais
ax = axs[0, 1]
idx_pos2 = f_axis_2 >= 0
ax.stem(f_axis_1[idx_pos1], np.abs(X1[idx_pos1]), linefmt='tab:blue', markerfmt='bo',
        basefmt='k-', label="64 amostras reais (indistinguível)")
ax.stem(f_axis_2[idx_pos2], np.abs(X2[idx_pos2]), linefmt='tab:green', markerfmt='g^',
        basefmt='k-', label="128 amostras reais (resolvido!)")
ax.axvline(f1, color='green', linestyle=':', alpha=0.7)
ax.axvline(f2, color='purple', linestyle=':', alpha=0.7)
ax.set_title("Resolução Física: 64 vs. 128 Amostras Reais", fontsize=11)
ax.set_xlabel("Frequência [Hz]")
ax.set_ylabel("Magnitude da DFT")
ax.set_xlim(0.5, 1.6)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=8)

# Subplot 3: 128 amostras reais com zero-padding adicional (256 e 512)
ax = axs[1, 0]
idx_pos_zp256 = f_axis_zp256 >= 0
idx_pos_zp512 = f_axis_zp512 >= 0
ax.stem(f_axis_2[idx_pos2], np.abs(X2[idx_pos2]), linefmt='tab:green', markerfmt='g^',
        basefmt='k-', label="128 amostras reais")
ax.plot(f_axis_zp256[idx_pos_zp256], np.abs(X2_zp256[idx_pos_zp256]), color='tab:orange',
        linestyle='--', label="+128 zeros (ZP = 256)")
ax.plot(f_axis_zp512[idx_pos_zp512], np.abs(X2_zp512[idx_pos_zp512]), color='tab:red',
        linestyle='-', label="+384 zeros (ZP = 512)")
ax.axvline(f1, color='green', linestyle=':', alpha=0.7)
ax.axvline(f2, color='purple', linestyle=':', alpha=0.7)
ax.set_title("Interpolação por Zero-Padding com 128 Amostras Reais", fontsize=11)
ax.set_xlabel("Frequência [Hz]")
ax.set_ylabel("Magnitude da DFT")
ax.set_xlim(0.6, 1.5)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=8)

# Subplot 4: Zoom detalhado em torno dos dois picos espectrais
ax = axs[1, 1]
ax.plot(f_axis_zp128[idx_pos_zp], np.abs(X1_zp128[idx_pos_zp]) / 64, color='tab:blue',
        linewidth=1.5, label="64 reais + ZP (1 lobo)")
ax.plot(f_axis_zp512[idx_pos_zp512], np.abs(X2_zp512[idx_pos_zp512]) / 128, color='tab:red',
        linewidth=1.5, label="128 reais + ZP (2 picos nítidos)")
ax.axvline(f1, color='green', linestyle=':', alpha=0.8, label=f"f1 = {f1} Hz")
ax.axvline(f2, color='purple', linestyle=':', alpha=0.8, label=f"f2 = {f2} Hz")
ax.set_title("Comparação Direta Normalizada na Faixa dos Picos", fontsize=11)
ax.set_xlabel("Frequência [Hz]")
ax.set_ylabel("Magnitude Normalizada (|X| / N_real)")
ax.set_xlim(0.8, 1.3)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q2_resolucao_zeropadding.png"), dpi=300)
plt.close()
print("Questão 2 finalizada com sucesso!")


# =====================================================================
# Questão 3: Compressão 1-D (Áudio handel.wav) via DFT e DCT
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 3 ---")
caminho_handel = os.path.join(pasta_dados, "handel.wav")
fs_audio, audio_raw = wavfile.read(caminho_handel)

# Normalização float64
audio = audio_raw.astype(np.float64) / 32768.0 if audio_raw.dtype == np.int16 else audio_raw.astype(np.float64)
N_audio = len(audio)
energia_total_tempo = np.sum(audio**2)

fatores_r = [0.995, 0.990, 0.900, 0.750, 0.500]

# 1. Transformada DCT (tipo 2, ortonormal)
X_dct = dct(audio, type=2, norm='ortho')
energia_dct = X_dct**2
total_energia_dct = np.sum(energia_dct)

# 2. Transformada DFT (FFT)
X_fft = np.fft.fft(audio)
energia_fft = np.abs(X_fft)**2
total_energia_fft = np.sum(energia_fft)

# Métricas acumuladas para comparação
resultados_q3 = []

# Vetor de índices ordenados por energia decrescente
idx_ordem_dct = np.argsort(energia_dct)[::-1]
cum_energia_dct = np.cumsum(energia_dct[idx_ordem_dct])

idx_ordem_fft = np.argsort(energia_fft)[::-1]
cum_energia_fft = np.cumsum(energia_fft[idx_ordem_fft])

# Sinal reconstruído retido para plotagem (ex.: r = 90%)
audio_rec_dct_90 = None
audio_rec_fft_90 = None

for r in fatores_r:
    # --- DCT ---
    k_dct = np.searchsorted(cum_energia_dct, r * total_energia_dct) + 1
    mask_dct = np.zeros(N_audio, dtype=bool)
    mask_dct[idx_ordem_dct[:k_dct]] = True
    X_dct_comp = np.zeros_like(X_dct)
    X_dct_comp[mask_dct] = X_dct[mask_dct]
    x_rec_dct = idct(X_dct_comp, type=2, norm='ortho')

    mse_dct = np.mean((audio - x_rec_dct)**2)
    snr_dct = 10 * np.log10(energia_total_tempo / np.sum((audio - x_rec_dct)**2))
    cr_dct = N_audio / k_dct
    perc_dct = (k_dct / N_audio) * 100

    # --- FFT ---
    k_fft = np.searchsorted(cum_energia_fft, r * total_energia_fft) + 1
    mask_fft = np.zeros(N_audio, dtype=bool)
    mask_fft[idx_ordem_fft[:k_fft]] = True
    X_fft_comp = np.zeros_like(X_fft)
    X_fft_comp[mask_fft] = X_fft[mask_fft]
    x_rec_fft = np.real(np.fft.ifft(X_fft_comp))

    mse_fft = np.mean((audio - x_rec_fft)**2)
    snr_fft = 10 * np.log10(energia_total_tempo / np.sum((audio - x_rec_fft)**2))
    cr_fft = N_audio / k_fft
    perc_fft = (k_fft / N_audio) * 100

    if r == 0.900:
        audio_rec_dct_90 = x_rec_dct
        audio_rec_fft_90 = x_rec_fft

    resultados_q3.append({
        'r': r,
        'k_dct': k_dct, 'perc_dct': perc_dct, 'cr_dct': cr_dct, 'mse_dct': mse_dct, 'snr_dct': snr_dct,
        'k_fft': k_fft, 'perc_fft': perc_fft, 'cr_fft': cr_fft, 'mse_fft': mse_fft, 'snr_fft': snr_fft
    })

    print(f"r = {r*100:5.1f}% | DCT: {perc_dct:5.2f}% coefs (CR={cr_dct:5.2f}x, SNR={snr_dct:5.2f} dB) | "
          f"DFT: {perc_fft:5.2f}% coefs (CR={cr_fft:5.2f}x, SNR={snr_fft:5.2f} dB)")

# Gráficos da Questão 3
fig, axs = plt.subplots(1, 3, figsize=(16, 5))

r_vals_pct = [d['r'] * 100 for d in resultados_q3]
perc_dct_vals = [d['perc_dct'] for d in resultados_q3]
perc_fft_vals = [d['perc_fft'] for d in resultados_q3]

cr_dct_vals = [d['cr_dct'] for d in resultados_q3]
cr_fft_vals = [d['cr_fft'] for d in resultados_q3]
snr_vals = [d['snr_dct'] for d in resultados_q3]

# 1. Porcentagem de coeficientes mantidos vs. Fator r
axs[0].plot(r_vals_pct, perc_dct_vals, 'o-', color='tab:blue', linewidth=1.8, label="DCT (Mais compacta)")
axs[0].plot(r_vals_pct, perc_fft_vals, 's--', color='tab:red', linewidth=1.8, label="DFT")
axs[0].set_title("Coeficientes Retidos vs. Energia (r)", fontsize=11)
axs[0].set_xlabel("Fator de Energia Retida r [%]")
axs[0].set_ylabel("Coeficientes Necessários [%]")
axs[0].grid(True, linestyle='--', alpha=0.5)
axs[0].legend()

# 2. Relação Sinal-Ruído (SNR) vs. Taxa de Compressão (CR)
axs[1].plot(cr_dct_vals, snr_vals, 'o-', color='tab:blue', linewidth=1.8, label="DCT")
axs[1].plot(cr_fft_vals, snr_vals, 's--', color='tab:red', linewidth=1.8, label="DFT")
axs[1].set_title("Qualidade (SNR) vs. Taxa de Compressão", fontsize=11)
axs[1].set_xlabel("Taxa de Compressão (CR = N / K)")
axs[1].set_ylabel("SNR de Reconstrução [dB]")
axs[1].grid(True, linestyle='--', alpha=0.5)
axs[1].legend()

# 3. Forma de onda temporal (zoom de 300 amostras) para r = 90%
n_zoom = 300
t_ms = np.arange(n_zoom) / fs_audio * 1000
axs[2].plot(t_ms, audio[1000:1000+n_zoom], label="Original", color='gray', alpha=0.7, linewidth=1.5)
axs[2].plot(t_ms, audio_rec_dct_90[1000:1000+n_zoom], label="Reconstruído DCT (r=90%)", color='tab:blue', linestyle='--')
axs[2].plot(t_ms, audio_rec_fft_90[1000:1000+n_zoom], label="Reconstruído DFT (r=90%)", color='tab:red', linestyle=':')
axs[2].set_title("Comparação Temporal para r = 90%", fontsize=11)
axs[2].set_xlabel("Tempo [ms]")
axs[2].set_ylabel("Amplitude")
axs[2].grid(True, linestyle='--', alpha=0.5)
axs[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q3_compressao_1d.png"), dpi=300)
plt.close()
print("Questão 3 finalizada com sucesso!")


# =====================================================================
# Questão 4: Análise de Energia 2-D de Imagem (sosias.jpg) via DCT
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 4 ---")
caminho_sosias = os.path.join(pasta_dados, "sosias.jpg")
img_rgb = plt.imread(caminho_sosias)

# Conversão para escala de cinza (luminância ITU-R BT.601) normalizada em [0, 1]
img_gray = (0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]) / 255.0
H_img, W_img = img_gray.shape
total_pixels = img_gray.size

# DCT 2-D ortonormal da imagem completa
dct_2d = dctn(img_gray, type=2, norm='ortho')
energia_2d = dct_2d**2
total_energia_2d = np.sum(energia_2d)

# Vetor de coeficientes ordenados por energia decrescente
sorted_energy = np.sort(energia_2d.flatten())[::-1]
cum_energy_ratio = np.cumsum(sorted_energy) / total_energia_2d
perc_coefs = np.arange(1, total_pixels + 1) / total_pixels * 100

print(f"Dimensões da imagem: {H_img} x {W_img} ({total_pixels} pixels)")
for p in [0.50, 0.75, 0.90, 0.95, 0.99]:
    k_p = np.searchsorted(cum_energy_ratio, p) + 1
    print(f"  {p*100:4.1f}% da energia total contida em {k_p:6d} coeficientes ({k_p/total_pixels*100:5.2f}% do total)")

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

# 1. Imagem original em escala de cinza
axs[0].imshow(img_gray, cmap='gray')
axs[0].set_title(f"Imagem Original: sosias.jpg ({H_img}×{W_img})", fontsize=11)
axs[0].axis('off')

# 2. Espectro 2-D da DCT (escala logarítmica para visualização da dinâmica)
# Mostrando recorte das primeiras 100x100 frequências espaciais
dct_mag_log = np.log10(1 + np.abs(dct_2d[:100, :100]))
im1 = axs[1].imshow(dct_mag_log, cmap='viridis')
axs[1].set_title("Espectro DCT 2-D (Zoom 100×100 Baixas Freq.)", fontsize=11)
axs[1].set_xlabel("Frequência Espacial Horizontal (u)")
axs[1].set_ylabel("Frequência Espacial Vertical (v)")
plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

# 3. Curva de Energia Acumulada vs. Porcentagem de Coeficientes Retidos
axs[2].plot(perc_coefs[:50000], cum_energy_ratio[:50000] * 100, color='tab:blue', linewidth=2.0)
axs[2].axhline(90, color='green', linestyle=':', label="90% da Energia (0.004% coefs)")
axs[2].axhline(95, color='orange', linestyle=':', label="95% da Energia (0.027% coefs)")
axs[2].axhline(99, color='red', linestyle=':', label="99% da Energia (0.695% coefs)")
axs[2].set_title("Concentração de Energia da DCT 2-D", fontsize=11)
axs[2].set_xlabel("Porcentagem de Coeficientes Retidos [%]")
axs[2].set_ylabel("Energia Acumulada [%]")
axs[2].set_xlim(0, 1.0)
axs[2].set_ylim(80, 100.5)
axs[2].grid(True, linestyle='--', alpha=0.5)
axs[2].legend(loc='lower right', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q4_energia_dct_2d.png"), dpi=300)
plt.close()
print("Questão 4 finalizada com sucesso!")


# =====================================================================
# Questão 5: Compressão de Imagens 2-D em Blocos (L x L)
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 5 ---")
# Ajuste das dimensões da imagem para múltiplos inteiros de L=64 (e portanto de L=8)
H_crop = (H_img // 64) * 64  # 640
W_crop = (W_img // 64) * 64  # 1152
img_crop = img_gray[:H_crop, :W_crop]
total_pixels_crop = img_crop.size

blocos_L = [8, 64]
fatores_r_2d = [0.95, 0.50]

imagens_comprimidas = {}
metricas_q5 = {}

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

for idx_L, L in enumerate(blocos_L):
    for idx_r, r in enumerate(fatores_r_2d):
        img_rec = np.zeros_like(img_crop)
        total_coefs_mantidos = 0

        # Processamento bloco a bloco (estilo JPEG)
        for i in range(0, H_crop, L):
            for j in range(0, W_crop, L):
                bloco = img_crop[i:i+L, j:j+L]
                bloco_dct = dctn(bloco, type=2, norm='ortho')
                b_energy = bloco_dct**2
                tot_e = np.sum(b_energy)

                # Seleção de coeficientes que somam r da energia do bloco
                flat_energy = b_energy.flatten()
                ordem_b = np.argsort(flat_energy)[::-1]
                cum_e_b = np.cumsum(flat_energy[ordem_b])
                k_b = np.searchsorted(cum_e_b, r * tot_e) + 1

                mask_b = np.zeros_like(flat_energy, dtype=bool)
                mask_b[ordem_b[:k_b]] = True

                flat_coef = bloco_dct.flatten()
                bloco_dct_comp = np.zeros_like(flat_coef)
                bloco_dct_comp[mask_b] = flat_coef[mask_b]

                rec_bloco = idctn(bloco_dct_comp.reshape(L, L), type=2, norm='ortho')
                img_rec[i:i+L, j:j+L] = rec_bloco
                total_coefs_mantidos += k_b

        # Métricas de avaliação
        mse_val = np.mean((img_crop - img_rec)**2)
        psnr_val = 10 * np.log10(1.0 / mse_val)
        cr_val = total_pixels_crop / total_coefs_mantidos
        perc_mantida = (total_coefs_mantidos / total_pixels_crop) * 100

        imagens_comprimidas[(L, r)] = img_rec
        metricas_q5[(L, r)] = (perc_mantida, cr_val, mse_val, psnr_val)

        print(f"Bloco {L:2d}x{L:2d}, r = {r*100:2.0f}% -> "
              f"Mantidos: {perc_mantida:5.2f}% (CR = {cr_val:5.2f}x), MSE = {mse_val:.4e}, PSNR = {psnr_val:5.2f} dB")

        # Exibição na matriz 2x2
        ax = axs[idx_L, idx_r]
        ax.imshow(img_rec, cmap='gray')
        ax.set_title(f"Blocos {L}×{L}, r = {r*100:.0f}%\n"
                     f"Mantidos: {perc_mantida:.2f}% (CR={cr_val:.1f}x) | PSNR: {psnr_val:.1f} dB",
                     fontsize=10)
        ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q5_compressao_blocos.png"), dpi=300)
plt.close()
print("Questão 5 finalizada com sucesso!")
print("\n--- PRÁTICA 4 CONCLUÍDA COM SUCESSO! ---")
