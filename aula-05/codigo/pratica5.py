# GELE7317 - Processamento de Sinais I
# Aula Prática 5 (AP5) - Transformadas de Wavelets
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são estudadas as aplicações da Transformada de Hadamard em sistemas CDMA,
# os fundamentos da análise multirresolução (MRA) e das Transformadas de Wavelets (DWT),
# a decomposição e análise de transientes em sinais não estacionários (wavelet bior4.4)
# e a remoção de ruído (denoising por limiarização) em séries temporais (wavelet db4 vs. DFT).

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.io
from scipy.linalg import hadamard
from scipy.special import erfc
import pywt

# Diretórios de dados e resultados
pasta_dados = "dados" if os.path.exists("dados") else "../dados"
pasta_res = "resultados" if os.path.exists("resultados") else "../resultados"
os.makedirs(pasta_res, exist_ok=True)


# =====================================================================
# Questão 1: Transformada de Hadamard e Sistemas CDMA
# =====================================================================
print("--- EXECUTANDO QUESTÃO 1 ---")

# (a) Geração das sequências dos 3 usuários e codificação com Hadamard
H8 = hadamard(8)
# Seleção de 3 códigos ortogonais (linhas 1, 2 e 4 da matriz de Hadamard de ordem 8)
c1 = H8[1, :]
c2 = H8[2, :]
c3 = H8[4, :]

# Verificação da ortogonalidade
print("Verificação de ortogonalidade dos códigos:")
print(f"  <c1, c2> = {np.dot(c1, c2)}, <c1, c3> = {np.dot(c1, c3)}, <c2, c3> = {np.dot(c2, c3)}")
print(f"  ||c1||^2 = {np.dot(c1, c1)}, ||c2||^2 = {np.dot(c2, c2)}, ||c3||^2 = {np.dot(c3, c3)}")

# Mensagens de 8 símbolos BPSK para cada usuário
np.random.seed(42)
m1 = np.array([1, -1, 1, 1, -1, 1, -1, -1])
m2 = np.array([-1, 1, 1, -1, -1, 1, 1, -1])
m3 = np.array([1, 1, -1, -1, 1, -1, 1, -1])

# Codificação DSSS (Kronecker product: espalhamento espectral com 8 chips por símbolo)
x1 = np.kron(m1, c1)  # 64 chips
x2 = np.kron(m2, c2)  # 64 chips
x3 = np.kron(m3, c3)  # 64 chips

# Espectro dos sinais (magnitude normalizada da DFT)
def calc_spec(x):
    X = np.fft.fftshift(np.fft.fft(x))
    f = np.fft.fftshift(np.fft.fftfreq(len(x)))
    return f, np.abs(X) / len(x)

f_m1, mag_m1 = calc_spec(m1)
f_x1, mag_x1 = calc_spec(x1)

# Gráficos da Questão 1(a): Sinais temporais, códigos e espectros
fig, axs = plt.subplots(3, 3, figsize=(16, 9))

usuarios = [("Usuário 1", m1, c1, x1, 'tab:blue'),
            ("Usuário 2", m2, c2, x2, 'tab:green'),
            ("Usuário 3", m3, c3, x3, 'tab:red')]

for idx, (nome, m, c, x, cor) in enumerate(usuarios):
    # Mensagem original (tempo de símbolo)
    axs[idx, 0].step(np.arange(len(m)), m, where='mid', color=cor, linewidth=1.5)
    axs[idx, 0].set_title(f"{nome} - Mensagem m[n]", fontsize=10)
    axs[idx, 0].set_ylim(-1.5, 1.5)
    axs[idx, 0].set_xlabel("Símbolo n")
    axs[idx, 0].grid(True, linestyle='--', alpha=0.5)

    # Código de Hadamard
    axs[idx, 1].step(np.arange(len(c)), c, where='mid', color='purple', linewidth=1.5)
    axs[idx, 1].set_title(f"{nome} - Código c (8 chips)", fontsize=10)
    axs[idx, 1].set_ylim(-1.5, 1.5)
    axs[idx, 1].set_xlabel("Chip")
    axs[idx, 1].grid(True, linestyle='--', alpha=0.5)

    # Sinal codificado x[n] (64 chips)
    axs[idx, 2].step(np.arange(len(x)), x, where='mid', color=cor, linewidth=1.2)
    axs[idx, 2].set_title(f"{nome} - Sinal Codificado x[n] (64 chips)", fontsize=10)
    axs[idx, 2].set_ylim(-1.5, 1.5)
    axs[idx, 2].set_xlabel("Amostra (chip)")
    axs[idx, 2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_cdma_hadamard.png"), dpi=300)
plt.close()

# (b) Sinal recebido sob canal AWGN com diferentes variâncias de ruído
variancias = [1e-3, 1e-2, 1e-1, 1.0]
fig, axs = plt.subplots(2, 2, figsize=(14, 8))

for idx, var in enumerate(variancias):
    ax = axs[idx // 2, idx % 2]
    np.random.seed(100 + idx)
    ruido = np.random.normal(0, np.sqrt(var), len(x1))
    y = x1 + x2 + x3 + ruido

    f_y, mag_y = calc_spec(y)
    ax.plot(f_y, mag_y, color='tab:blue', linewidth=1.2, label=f"y[n] (σ²={var})")
    ax.set_title(f"Espectro do Sinal Recebido (σ² = {var})", fontsize=10)
    ax.set_xlabel("Frequência Normalizada [ciclos/amostra]")
    ax.set_ylabel("Magnitude Normalizada")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_sinal_recebido_awgn.png"), dpi=300)
plt.close()

# (c) e (d) Recuperação de m_k[n] e curva de Probabilidade de Erro (BER) vs sigma^2
# Desespalhamento: y_n = bloco de 8 chips -> m_hat_k = (1/8) * c_k^T * y_n
# Simulação de Monte Carlo para estimar a BER com precisão estatística
N_sim = 20000  # 20.000 símbolos por ponto de variância
variancias_ber = np.logspace(-2, 1, 20)  # 10^-2 até 10^1

ber_sim_awgn = []
ber_teo_awgn = []

for var in variancias_ber:
    sigma = np.sqrt(var)
    # Geração aleatória de símbolos para os 3 usuários
    m1_sim = np.random.choice([-1.0, 1.0], size=N_sim)
    m2_sim = np.random.choice([-1.0, 1.0], size=N_sim)
    m3_sim = np.random.choice([-1.0, 1.0], size=N_sim)

    # Espalhamento
    x1_sim = np.kron(m1_sim, c1)
    x2_sim = np.kron(m2_sim, c2)
    x3_sim = np.kron(m3_sim, c3)

    ruido_sim = np.random.normal(0, sigma, len(x1_sim))
    y_sim = x1_sim + x2_sim + x3_sim + ruido_sim

    # Desespalhamento do Usuário 1 (correlação bloco a bloco)
    Y_blocks = y_sim.reshape(N_sim, 8)
    m1_hat_cont = np.dot(Y_blocks, c1) / 8.0
    m1_det = np.sign(m1_hat_cont)

    erros = np.sum(m1_det != m1_sim)
    ber_sim_awgn.append(erros / N_sim)

    # BER teórica: Q(sqrt(8 / sigma^2)) = 0.5 * erfc(sqrt(4 / sigma^2))
    ber_teo = 0.5 * erfc(np.sqrt(4.0 / var))
    ber_teo_awgn.append(ber_teo)

# Gráfico da BER sob AWGN
plt.figure(figsize=(8, 5))
plt.semilogy(variancias_ber, ber_teo_awgn, 'r-', linewidth=2.0, label="Teórico: Q(√(8/σ²))")
plt.semilogy(variancias_ber, ber_sim_awgn, 'bo', markersize=6, markerfacecolor='none', markeredgewidth=1.5, label="Simulado (Monte Carlo)")
plt.title("Probabilidade de Erro de Bit (BER) vs. Variância do Ruído AWGN (σ²)", fontsize=11)
plt.xlabel("Variância do Ruído AWGN (σ²)")
plt.ylabel("Probabilidade de Erro de Bit (BER)")
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_ber_awgn.png"), dpi=300)
plt.close()

# (e) e (f) Efeito da Distorção no Código do Receptor (C_hat = C + W)
# Simulação de Monte Carlo para a distorção no código (com w[n] = 0)
ber_sim_dist = []
ber_teo_dist = []

C_mat = np.vstack([c1, c2, c3])  # Códigos originais dos 3 usuários

for var in variancias_ber:
    sigma = np.sqrt(var)
    m1_sim = np.random.choice([-1.0, 1.0], size=N_sim)
    m2_sim = np.random.choice([-1.0, 1.0], size=N_sim)
    m3_sim = np.random.choice([-1.0, 1.0], size=N_sim)

    # Sinal transmitido sem ruído de canal (w[n] = 0)
    x1_sim = np.kron(m1_sim, c1)
    x2_sim = np.kron(m2_sim, c2)
    x3_sim = np.kron(m3_sim, c3)
    y_sim = x1_sim + x2_sim + x3_sim

    Y_blocks = y_sim.reshape(N_sim, 8)

    # Código distorcido no receptor: c1_hat = c1 + w_code (independente por bloco)
    w_code = np.random.normal(0, sigma, (N_sim, 8))
    c1_hat_mat = c1 + w_code

    # Correlação com código distorcido
    m1_hat_dist = np.sum(Y_blocks * c1_hat_mat, axis=1) / 8.0
    m1_det_dist = np.sign(m1_hat_dist)

    erros_dist = np.sum(m1_det_dist != m1_sim)
    ber_sim_dist.append(erros_dist / N_sim)

    # BER teórica com distorção de código: Q(sqrt(8 / (3*sigma^2)))
    ber_teo_d = 0.5 * erfc(np.sqrt(4.0 / (3.0 * var)))
    ber_teo_dist.append(ber_teo_d)

plt.figure(figsize=(8, 5))
plt.semilogy(variancias_ber, ber_teo_dist, 'r-', linewidth=2.0, label="Teórico: Q(√(8 / 3σ²))")
plt.semilogy(variancias_ber, ber_sim_dist, 's', color='tab:purple', markersize=6, markerfacecolor='none', markeredgewidth=1.5, label="Simulado (Monte Carlo)")
plt.semilogy(variancias_ber, ber_teo_awgn, 'k--', alpha=0.5, label="AWGN sem distorção (Referência)")
plt.title("Probabilidade de Erro (BER) vs. Variância da Distorção de Código (σ²)", fontsize=11)
plt.xlabel("Variância da Distorção de Código (σ²)")
plt.ylabel("Probabilidade de Erro de Bit (BER)")
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_ber_distorcao.png"), dpi=300)
plt.close()

print("Questão 1 finalizada com sucesso!")


# =====================================================================
# Questão 2: Resumo Teórico sobre Transformadas de Wavelets
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 2 (RESUMO TEÓRICO) ---")
# A fundamentação teórica completa é descrita no relatório e no notebook.
print("Resumo teórico estruturado com sucesso (MRA de Mallat, bancos de filtros QMF e aplicações).")


# =====================================================================
# Questão 3: Análise de Sinais Não Estacionários com Wavelet 7-9 (bior4.4)
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 3 ---")

# (a) Geração do sinal não estacionário conforme script de referência
N_pontos = 2000
t_axis = np.arange(N_pontos + 1)
x_nao_estac = np.zeros_like(t_axis, dtype=np.float64)

pos_sin = np.array([0, 600, 1080, 1380, 1680, 2000])
T_sin = np.array([100, 40, 20, 10, 5])

for i in range(5):
    m = pos_sin[i]
    n = pos_sin[i+1]
    segment_length = n - m
    t_segment = np.arange(1, segment_length + 1)
    x_nao_estac[m:n] = np.sin(2 * np.pi * t_segment / T_sin[i])

amp_imp = np.array([3, -2, 2, 2.5, -2.5])
pos_imp = np.array([200, 372, 1324, 1343, 1802])
T_imp = np.array([5, 25, 5, 5, 5])

for i in range(5):
    m = pos_imp[i]
    n = pos_imp[i] + int(T_imp[i] / 2)
    segment_length = n - m + 1
    t_segment = np.arange(1, segment_length + 1)
    x_nao_estac[m:n+1] += amp_imp[i] * (np.sin(2 * np.pi * t_segment / T_imp[i]))**2

# Gráfico do sinal não estacionário gerado
plt.figure(figsize=(12, 5))
plt.plot(t_axis, x_nao_estac, color='tab:blue', linewidth=1.2)
plt.title("Sinal Não Estacionário com Variação Espectral e Transientes", fontsize=11)
plt.xlabel("Tempo t (amostras)")
plt.ylabel("Amplitude x(t)")
plt.xlim(0, N_pontos)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q3_onda_nao_estacionaria.png"), dpi=300)
plt.close()

# (b) Coeficientes dos filtros de análise e síntese da wavelet 7-9 (bior4.4)
wavelet_bior = pywt.Wavelet('bior4.4')
dec_lo = wavelet_bior.dec_lo
dec_hi = wavelet_bior.dec_hi
rec_lo = wavelet_bior.rec_lo
rec_hi = wavelet_bior.rec_hi

print("Coeficientes dos filtros da Wavelet 7-9 (bior4.4):")
print("  Filtro Análise Passa-Baixas (dec_lo):", [round(c, 4) for c in dec_lo])
print("  Filtro Análise Passa-Altas (dec_hi):", [round(c, 4) for c in dec_hi])
print("  Filtro Síntese Passa-Baixas (rec_lo):", [round(c, 4) for c in rec_lo])
print("  Filtro Síntese Passa-Altas (rec_hi):", [round(c, 4) for c in rec_hi])

# (c) Decomposição em 5 estágios e plot com escala temporal normalizada
coeffs_bior = pywt.wavedec(x_nao_estac, 'bior4.4', level=5)
cA5, cD5, cD4, cD3, cD2, cD1 = coeffs_bior
detalhes = [cD1, cD2, cD3, cD4, cD5]

fig, axs = plt.subplots(7, 1, figsize=(14, 12), sharex=True)

# Sinal original
axs[0].plot(t_axis, x_nao_estac, color='tab:blue', linewidth=1.0)
axs[0].set_title("Sinal Original x(t)", fontsize=10)
axs[0].set_ylabel("Amplitude")
axs[0].grid(True, linestyle='--', alpha=0.5)

# Detalhes D1 a D5 (normalizando o eixo temporal para [0, N_pontos])
cores_d = ['tab:red', 'tab:orange', 'tab:green', 'tab:purple', 'tab:brown']
for idx, (D, cor) in enumerate(zip(detalhes, cores_d), 1):
    t_norm = np.linspace(0, N_pontos, len(D))
    axs[idx].plot(t_norm, D, color=cor, linewidth=1.0)
    axs[idx].set_title(f"Detalhe D{idx} (Nível {idx})", fontsize=10)
    axs[idx].set_ylabel("Amplitude")
    axs[idx].grid(True, linestyle='--', alpha=0.5)

# Aproximação A5
t_norm_a = np.linspace(0, N_pontos, len(cA5))
axs[6].plot(t_norm_a, cA5, color='black', linewidth=1.2)
axs[6].set_title("Aproximação A5 (Nível 5 - Baixas Frequências)", fontsize=10)
axs[6].set_ylabel("Amplitude")
axs[6].set_xlabel("Tempo Normalizado t (amostras)")
axs[6].grid(True, linestyle='--', alpha=0.5)
axs[6].set_xlim(0, N_pontos)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q3_dwt_bior44.png"), dpi=300)
plt.close()
print("Questão 3 finalizada com sucesso!")


# =====================================================================
# Questão 4: Remoção de Ruído com Wavelet Daubechies-4 (leleccum.mat)
# =====================================================================
print("\n--- EXECUTANDO QUESTÃO 4 ---")
caminho_leleccum = os.path.join(pasta_dados, "leleccum.mat")
data_mat = scipy.io.loadmat(caminho_leleccum)
sinal_leleccum = data_mat['leleccum'].flatten()
N_lel = len(sinal_leleccum)
t_lel = np.arange(N_lel)

# (a) Plot do sinal no tempo e seu espectro DFT
f_lel, mag_lel = calc_spec(sinal_leleccum)

fig, axs = plt.subplots(2, 1, figsize=(14, 7))

axs[0].plot(t_lel, sinal_leleccum, color='tab:blue', linewidth=1.0)
axs[0].set_title("Sinal de Carga Elétrica (leleccum.mat) - Domínio do Tempo", fontsize=11)
axs[0].set_xlabel("Tempo (amostras)")
axs[0].set_ylabel("Consumo Elétrico")
axs[0].grid(True, linestyle='--', alpha=0.5)

axs[1].plot(f_lel, mag_lel, color='tab:red', linewidth=1.0)
axs[1].set_title("Espectro de Magnitude da DFT do Sinal leleccum", fontsize=11)
axs[1].set_xlabel("Frequência Normalizada [ciclos/amostra]")
axs[1].set_ylabel("Magnitude Normalizada")
axs[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q4_sinal_espectro_leleccum.png"), dpi=300)
plt.close()

# (b) Coeficientes dos filtros de Daubechies-4 (db4)
wavelet_db4 = pywt.Wavelet('db4')
print("Coeficientes dos filtros Daubechies-4 (db4):")
print("  Filtro Análise Passa-Baixas (dec_lo):", [round(c, 4) for c in wavelet_db4.dec_lo])
print("  Filtro Análise Passa-Altas (dec_hi):", [round(c, 4) for c in wavelet_db4.dec_hi])
print("  Filtro Síntese Passa-Baixas (rec_lo):", [round(c, 4) for c in wavelet_db4.rec_lo])
print("  Filtro Síntese Passa-Altas (rec_hi):", [round(c, 4) for c in wavelet_db4.rec_hi])

# (c) Decomposição em 5 estágios com db4
coeffs_db4 = pywt.wavedec(sinal_leleccum, 'db4', level=5)
cA5_lel, cD5_lel, cD4_lel, cD3_lel, cD2_lel, cD1_lel = coeffs_db4
detalhes_lel = [cD1_lel, cD2_lel, cD3_lel, cD4_lel, cD5_lel]

fig, axs = plt.subplots(7, 1, figsize=(14, 12), sharex=True)

axs[0].plot(t_lel, sinal_leleccum, color='tab:blue', linewidth=0.9)
axs[0].set_title("Sinal Original leleccum.mat", fontsize=10)
axs[0].set_ylabel("Valor")
axs[0].grid(True, linestyle='--', alpha=0.5)

for idx, (D, cor) in enumerate(zip(detalhes_lel, cores_d), 1):
    t_norm = np.linspace(0, N_lel, len(D))
    axs[idx].plot(t_norm, D, color=cor, linewidth=0.9)
    axs[idx].set_title(f"Detalhe D{idx} (Nível {idx})", fontsize=10)
    axs[idx].set_ylabel("Amplitude")
    axs[idx].grid(True, linestyle='--', alpha=0.5)

t_norm_a = np.linspace(0, N_lel, len(cA5_lel))
axs[6].plot(t_norm_a, cA5_lel, color='black', linewidth=1.2)
axs[6].set_title("Aproximação A5 (Nível 5)", fontsize=10)
axs[6].set_ylabel("Amplitude")
axs[6].set_xlabel("Tempo Normalizado (amostras)")
axs[6].grid(True, linestyle='--', alpha=0.5)
axs[6].set_xlim(0, N_lel)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q4_dwt_db4.png"), dpi=300)
plt.close()

# (d) Remoção de Ruído por Limiarização Wavelet (VisuShrink / Donoho-Johnstone)
# Estimador robusto do desvio padrão do ruído pelo detalhe D1
sigma_ruido = np.median(np.abs(cD1_lel)) / 0.6745
limiar_universal = sigma_ruido * np.sqrt(2.0 * np.log(N_lel))
print(f"Estimativa do ruído sigma: {sigma_ruido:.4f}")
print(f"Limiar Universal de Donoho-Johnstone: {limiar_universal:.4f}")

fatores_th = [0.5, 1.0, 1.5, 2.0]
sinais_denoised_wav = {}

for f in fatores_th:
    th = f * limiar_universal
    # Aplicação de limiarização suave (soft thresholding) nos detalhes
    coeffs_th = [cA5_lel] + [pywt.threshold(c, value=th, mode='soft') for c in coeffs_db4[1:]]
    s_rec = pywt.waverec(coeffs_th, 'db4')[:N_lel]
    sinais_denoised_wav[f] = s_rec
    mse_wav = np.mean((sinal_leleccum - s_rec)**2)
    print(f"Denoising Wavelet (Limiar = {f:.1f}x Universal) -> MSE = {mse_wav:.4f}")

# (e) Remoção de Ruído baseada em Limiarização na DFT
X_dft_lel = np.fft.fft(sinal_leleccum)
mag_dft_lel = np.abs(X_dft_lel)

# Limiar na DFT mantendo apenas coeficientes de alta energia
th_dft = np.percentile(mag_dft_lel, 85)
X_dft_filtrado = X_dft_lel.copy()
X_dft_filtrado[mag_dft_lel < th_dft] = 0
sinal_denoised_dft = np.real(np.fft.ifft(X_dft_filtrado))
mse_dft = np.mean((sinal_leleccum - sinal_denoised_dft)**2)
print(f"Denoising DFT (Corte dos 85% menores coeficientes) -> MSE = {mse_dft:.4f}")

# Gráfico comparativo: Wavelet vs. DFT
fig, axs = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

# Trecho representativo de 500 amostras
zoom_idx = slice(1000, 1500)
t_zoom = t_lel[zoom_idx]

axs[0].plot(t_zoom, sinal_leleccum[zoom_idx], color='gray', alpha=0.7, label="Original com Ruído")
axs[0].plot(t_zoom, sinais_denoised_wav[1.0][zoom_idx], color='tab:blue', linewidth=1.5, label="Wavelet Soft Threshold (1.0x Universal)")
axs[0].set_title("Denoising via Wavelet Daubechies-4 (Suavização com Preservação de Picos)", fontsize=11)
axs[0].set_ylabel("Valor")
axs[0].legend()
axs[0].grid(True, linestyle='--', alpha=0.5)

axs[1].plot(t_zoom, sinal_leleccum[zoom_idx], color='gray', alpha=0.7, label="Original com Ruído")
axs[1].plot(t_zoom, sinal_denoised_dft[zoom_idx], color='tab:red', linewidth=1.5, label="DFT Thresholding")
axs[1].set_title("Denoising via Limiarização na DFT (Oscilações de Gibbs e Borramento)", fontsize=11)
axs[1].set_ylabel("Valor")
axs[1].legend()
axs[1].grid(True, linestyle='--', alpha=0.5)

# Comparação direta dos resíduos de ruído removidos
axs[2].plot(t_zoom, sinal_leleccum[zoom_idx] - sinais_denoised_wav[1.0][zoom_idx], color='tab:blue', alpha=0.8, label="Ruído Removido (Wavelet)")
axs[2].plot(t_zoom, sinal_leleccum[zoom_idx] - sinal_denoised_dft[zoom_idx], color='tab:red', alpha=0.6, label="Ruído Removido (DFT)")
axs[2].set_title("Resíduo do Ruído Removido (Sinal Original - Sinal Filtrado)", fontsize=11)
axs[2].set_xlabel("Amostra n")
axs[2].set_ylabel("Resíduo")
axs[2].legend()
axs[2].grid(True, linestyle='--', alpha=0.5)
axs[2].set_xlim(1000, 1500)

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q4_denoising_wavelet_vs_dft.png"), dpi=300)
plt.close()

print("Questão 4 finalizada com sucesso!")
print("\n--- PRÁTICA 5 CONCLUÍDA COM SUCESSO! ---")
