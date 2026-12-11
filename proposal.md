# Research Idea: Reinforcement Learning × Quantum Geometry for Scalable Neural Quantum States

> **Status:** Research concept / 未驗證的演算法提案  
> **Date:** 2026-11-13  
> **Working title:** Quantum-Geometric Proximal Optimization (QGPO)  
> **Primary goal:** 讓 NQS 的訓練能擴展到更大的神經網路參數量（從百萬到十億級），同時維持量子多體波函數的優化效率、物理精度與訓練穩定性。

## 0. Executive summary

我們希望結合兩類方法的優點：

1. **RL-style policy optimization（PPO / PWO）**：透過 first-order optimizer、trust region、重複利用同批 Monte Carlo samples，實現大型 Transformer / autoregressive NQS 的可擴展訓練。
2. **Quantum geometry（QGT / Fubini–Study metric / SR）**：直接在量子態空間而非僅在參數空間或 Born probability 空間限制更新，兼顧 amplitude 與 relative phase。

核心問題：

> **是否可以不顯式建立或反轉 Quantum Geometric Tensor，卻保留 SR 的幾何更新優勢，並使用 PPO/PWO 式樣本重用，讓 NQS 在更大參數量下保持可訓練性？**

本文件提出兩個相互關聯、但須個別驗證的 candidate algorithms：

- **A. Quantum-Fidelity Trust-Region Optimization (QF-TR)：** 在能量或 PWO surrogate loss 上加入 quantum fidelity trust region。
- **B. Geometric Proximal Wavefunction Optimization (GPWO)：** 以 imaginary-time evolution 定義暫時的目標波函數，使用可微的 Monte Carlo fidelity objective 做多步 proximal fitting。

第三個更長期的方向是 **RL meta-optimizer**：讓 agent 學習選擇 quantum trust-region 半徑、虛時間步長、更新次數或低維 tangent-space 方向。

**目前的定位**：這是待驗證的研究構想，不是已證明優於 MinSR、SPRING 或 PWO 的新方法。SR、fidelity-based imaginary-time fitting、PPO-style sample reuse 都有先例；創新必須由新的穩定性、統計效率及大參數 scaling 實驗來證明。

---

## 1. Motivation: NQS 的 scaling bottleneck

令 $N$ 為 spins 數、$P$ 為 NQS 參數數量、$M$ 為 Monte Carlo batch size。NQS 表示

$$
|\psi_\theta\rangle=\sum_\sigma\psi_\theta(\sigma)|\sigma\rangle,
\qquad
E(\theta)=\frac{\langle\psi_\theta|H|\psi_\theta\rangle}{\langle\psi_\theta|\psi_\theta\rangle}.
$$

對 autoregressive complex NQS，可分解為

$$
\psi_\theta(\sigma)=\sqrt{p_\theta(\sigma)}e^{i\phi_\theta(\sigma)},
\qquad
p_\theta(\sigma)=\prod_i p_\theta(\sigma_i|\sigma_{<i}).
$$

主要 bottlenecks：

| Bottleneck | 原因 | 研究對策 |
|---|---|---|
| Geometry computation | 傳統 SR 的 $P\times P$ QGT；MinSR 仍有樣本空間求解與 Jacobian 成本 | Fidelity-based trust region，不形成完整 QGT |
| Sampling / statistical efficiency | $p_\theta$ 隨網路改變；樣本或 phase cancellation 導致高 variance | Sample reuse、ESS 診斷、獨立 validation、adaptive refresh |
| Optimization stability | QGT 近奇異、過大步長、近簡併／frustrated loss landscape | Quantum fidelity constraint、accept/reject、adaptive radius |
| Network compute | 大型 Transformer 的 forward/backward 與 local-energy evaluation | first-order training、batch reuse、分散式訓練 |
| Physical reliability | 低能量不一定代表正確 wavefunction 或拓樸序 | Fidelity、variance、correlations、winding/string diagnostics |

**不要混淆兩種 scaling**：一種是「能否在固定 $N$ 下訓練更大的 $P$」；另一種是「在固定目標精度下，隨 $N$ 增大所需總資源是否仍可控制」。本提案主要攻克前者，但也需測量後者。

## 2. Related work 與研究定位

- **SR / Quantum Natural Gradient**：使用 quantum geometric tensor 的實部決定變分更新；在 imaginary-time TDVP 下自然出現。
- **MinSR (Chen & Heyl, Nature Physics 2024)**：把幾何求解轉為 sample-space 線性代數，已能訓練約百萬參數 NQS；固定樣本數下的求解成本可對 $P$ 近似線性。
- **SPRING**：利用歷史方向和迭代式技巧改進 SR 家族的優化效率；是重要 baseline。
- **PWO (Duque et al., arXiv:2607.02292, 2026)**：以 RL trust-region 思路對 Born probability ratio 和 phase increment 做 clipping、重用樣本、避免矩陣反演；展示 1.5B 參數模型的 **fine-tuning**（不能等同於從零訓練十億參數 NQS 解一般多體模型）。
- **Foundation NQS (Rende et al., Nature Communications 2025)**：多 Hamiltonian 的 NQS 與 fidelity-based imaginary-time/TDVP 觀點已經存在；因此「用 imaginary-time target 做 fidelity fitting」本身不足以構成新穎主張。

**Hypothesized contribution**：把 *finite-step, phase-sensitive quantum fidelity*、*PWO-like sample reuse*、*adaptive statistical trust-region acceptance* 整合成一套可在巨大 autoregressive NQS 上運行的 optimizer；驗證其是否改善 **GPU-hours to target physical accuracy**。

## 3. Quantum geometry: 為何只用 classical PPO/KL 不夠

對 normalized pure states，

$$
d_{\mathrm{FS}}(\psi,\varphi)=\arccos |\langle\psi|\varphi\rangle|,
\qquad
\mathcal F(\psi,\varphi)=|\langle\psi|\varphi\rangle|^2.
$$

例子：$|+\rangle=(|0\rangle+|1\rangle)/\sqrt2$、$|-\rangle=(|0\rangle-|1\rangle)/\sqrt2$，Born distributions 相同，因此 classical KL 為零，但兩態正交，$d_{\rm FS}=\pi/2$。故純 probability clipping 無法完整約束相位。

局部幾何：

$$
1-\mathcal F(\theta,\theta+\Delta\theta)
=\Delta\theta^\top G(\theta)\Delta\theta+O(\|\Delta\theta\|^3),
$$

$$
G_{ij}=\operatorname{Re}\!\left[\langle O_i^*O_j\rangle_p-\langle O_i^*\rangle_p\langle O_j\rangle_p\right],
\quad O_i=\partial_i\log\psi_\theta.
$$

對實參數且 normalized $p_\theta$，有分解：

$$
G_{ij}=\frac14\,\mathbb E_p[\partial_i\log p\,\partial_j\log p]
+\operatorname{Cov}_p(\partial_i\phi,\partial_j\phi).
$$

這可視為 **classical Fisher geometry + phase geometry**。與 PWO 的 amplitude/phase clipping 有直接關聯，但全域 fidelity 並不等同於對每個 configuration 施加 clipping。

## 4. Candidate A — Quantum-Fidelity Trust-Region Optimization (QF-TR)

給定 old parameters $\theta_t$，考慮受限問題

$$
\min_\theta\; E(\theta)
\quad\text{s.t.}\quad
D_Q(\theta,\theta_t)\equiv1-\mathcal F(\psi_\theta,\psi_{\theta_t})\le\epsilon_t.
$$

或者在 PWO surrogate $L_{\rm PWO}$ 上加入 penalty：

$$
L_A(\theta)=L_{\rm PWO}(\theta)+\beta_tD_Q(\theta,\theta_t).
$$

**局部與 SR 的關係**：若 $g=\nabla E$，則

$$
E(\theta_t+\Delta\theta)+\beta\,D_Q
\approx E_t+g^\top\Delta\theta+\beta\Delta\theta^\top G\Delta\theta,
$$

stationary condition 給

$$
\Delta\theta\approx-\frac1{2\beta}G^{-1}g
$$

（若 $G$ 奇異需 pseudoinverse 或 regularization）。所以這種 objective 在 **局部、精確解出內層最小化** 的極限接近 SR／natural gradient；但有限個 Adam steps 並不等於 SR。

**可檢驗假說 A**：相比只用 amplitude/phase clipping 的 PWO，加入完整 wavefunction fidelity constraint 可能改善 phase-sensitive 系統的更新穩定性，尤其在 sign/frustration 或接近簡併時。這不保證成立；PWO 已經具備 phase-aware 控制。

## 5. Candidate B — Geometric Proximal Wavefunction Optimization (GPWO)

### 5.1 Imaginary-time target

由 imaginary time 的 Euler step，定義

$$
|\chi_t\rangle=[I-\Delta\tau_t(H-E_t)]|\psi_t\rangle,
\qquad E_t=\langle\psi_t|H|\psi_t\rangle,
$$

其中 $|\psi_t\rangle$ 取 normalized。$|\chi_t\rangle$ 一般未 normalized，且 $\Delta\tau$ 必須控制以避免 Euler 截斷誤差與高變異權重。

局域表示：

$$
E_{\rm loc}^{(t)}(\sigma)
=\sum_{\sigma'}H_{\sigma\sigma'}\frac{\psi_t(\sigma')}{\psi_t(\sigma)},
\quad
h_t(\sigma)=1-\Delta\tau_t(E_{\rm loc}^{(t)}(\sigma)-E_t),
$$

$$
\chi_t(\sigma)=\psi_t(\sigma)h_t(\sigma).
$$

### 5.2 Fitting objective

訓練新態靠近目標：

$$
\mathcal F_{\rm target}(\theta)=
\frac{|\langle\psi_\theta|\chi_t\rangle|^2}
{\langle\psi_\theta|\psi_\theta\rangle\langle\chi_t|\chi_t\rangle}.
$$

令 $\sigma_k\sim p_t=|\psi_t|^2$（舊態 normalized），$r_\theta(\sigma)=\psi_\theta(\sigma)/\psi_t(\sigma)$。當舊態的 support 涵蓋新態與 target 的相關 support 時：

$$
\mathcal F_{\rm target}
=\frac{|\mathbb E_{p_t}[r_\theta^*h_t]|^2}
{\mathbb E_{p_t}[|r_\theta|^2]\,\mathbb E_{p_t}[|h_t|^2]}.
$$

對相同 batch 的估計：

$$
\widehat{\mathcal F}_{\rm target}
=\frac{|\sum_{k=1}^{M}r_k^*h_k|^2}
{\left(\sum_k|r_k|^2\right)\left(\sum_k|h_k|^2\right)}.
$$

可測試的 inner loss：

$$
L_B(\theta)=-\log(\widehat{\mathcal F}_{\rm target}+\varepsilon)
+\beta_t[1-\widehat{\mathcal F}(\psi_\theta,\psi_t)].
$$

**重要限制**：ratio estimator 在有限樣本下有偏差；同批樣本的內層多次更新可能過擬合；phase cancellation 與 support mismatch 會造成嚴重誤差。對 normalized autoregressive ansatz，可研究更合適的 overlap estimator 與獨立 validation。若相位與 amplitude 梯度分開處理，需一致地計算複數梯度。

### 5.3 為何與 SR 有關

將新態和 $\chi_t$ 做切空間一階展開並最小化 Hilbert-space 誤差，得到 imaginary-time TDVP／SR：

$$
G\,\Delta\theta=-\Delta\tau\,F,
\qquad
F_i=\operatorname{Re}\left[\langle O_i^*E_{\rm loc}\rangle-\langle O_i^*\rangle\langle E_{\rm loc}\rangle\right].
$$

GPWO 是**非線性 finite-step fitting**；其局部極限與 SR 的方向相關，但不能因此宣稱有限步長表現更佳。

## 6. Practical algorithm (prototype pseudocode)

```text
initialize autoregressive complex NQS psi_theta
for each outer iteration t:
    freeze theta_old = theta
    sample training configs sigma ~ |psi_old|^2
    compute E_loc_old(sigma), E_old, h_old(sigma)
    freeze old log-amplitude / phase values
    for k = 1 ... K inner steps:
        compute complex ratio r_theta(sigma) = psi_theta(sigma)/psi_old(sigma)
        estimate target fidelity and old-vs-new fidelity
        optimize first-order objective (QF-TR or GPWO) with AdamW
        monitor sample ESS and clipping / trust-region diagnostics
        stop or reject on instability
    draw independent validation samples (ideally from new policy too)
    estimate new energy, energy variance, fidelity diagnostics, uncertainty
    accept / reject candidate and adapt delta_tau, epsilon, K
    refresh batch and repeat
```

**對照組必須使用一致的 model architecture、parameter count、samples 與 total compute budget。** 不能只比較 outer steps。

## 7. Adaptive statistical trust region

對 importance weights $w_k=|r_k|^2$，可用

$$
\mathrm{ESS}=\frac{(\sum_k w_k)^2}{\sum_k w_k^2}
$$

判斷 sample reuse 是否嚴重退化。但 **ESS 只診斷振幅權重**，不足以評估複數 phase cancellation。還需要 overlap estimator 的 uncertainty／多 batch 一致性。

建議使用：

- **更新接受條件**：在獨立 validation batch 下，能量改善的可信區間、quantum fidelity 範圍與 ESS 達標；若不可靠則縮小 trust region 或重新抽樣。
- **Adaptive $\Delta\tau$**：能量改善可信且 estimator 穩定則緩慢放大；否則縮小。
- **Adaptive $K$**：用 holdout fidelity/energy 判斷是否停止重用當前 batch，避免 inner-loop overfitting。
- **Variance reduction**：研究 control variates、bridge / mixture sampling、跨 batch estimator 與 stochastic target refinements。
- **Numerical stability**：對 $\log r$ 的實部做穩定化計算，相位分開處理；驗證 small-denominator / zero-support configurations。

## 8. Longer-term: 真正的 RL meta-optimizer

在上述方法穩定後，考慮訓練 $\pi_\varphi(a_t|s_t)$：

- State $s_t$: energy、variance、梯度統計、quantum-fidelity、ESS、近似 metric spectrum、當前訓練成本。
- Action $a_t$: $\Delta\tau_t$、trust-region radius $\epsilon_t$、penalty $\beta_t$、內層更新數 $K_t$；進階版為低維 tangent-space 係數 $a_\alpha$。
- Reward: 固定時間／算力下的可靠能量或物理精度改善，扣掉不穩定與超額算力的 penalty。
- Geometric action constraint（若使用 tangent directions $V$）：$a^\top(V^\top GV)a\le\epsilon$。

這需要訓練許多 optimization trajectories；只有跨 Hamiltonians、couplings、系統尺寸能重用政策，才可能攤銷 meta-training 成本。**不應作為第一階段 MVP。**

## 9. Experimental roadmap

### Phase 0 — Analytical checks & exact small systems

- $N\lesssim 16$–24，可用 ED 取得 ground-state energy、overlap、full-state fidelity。
- 明確驗證 normalized complex overlap、global-phase invariance、QGT local expansion。
- 檢查 $\Delta\tau\to0$ 時 GPWO 與 SR/TDVP 的一致性。
- 在 controlled phase-only perturbations 下測試 classical KL 無法區分、quantum fidelity 能區分的案例。

### Phase 1 — Optimizer ablation

- Models: transverse-field Ising、frustrated $J_1$–$J_2$ Heisenberg，並可加入簡單 sign-structured Hamiltonian。
- Baselines: AdamW、MinSR、SPRING、PWO。
- Candidate variants: PWO + fidelity penalty；GPWO 不帶 trust region；GPWO + adaptive trust region。
- Ablations: 固定 vs adaptive $\epsilon$；$K=1,2,4,8$；不同 $M$；單向 vs independent validation；phase-only / amplitude-only components。

### Phase 2 — Parameter scaling

- $P\in\{10^4,10^5,10^6,10^7\}$，在硬體可行時再提升。
- 量測 peak memory、wall-clock time、GPU-hours to reach target、每步 forward/backward、local-energy cost、throughput、distributed efficiency。
- 比較 **fixed-compute accuracy** 與 **fixed-accuracy total cost**。十億參數是長期目標，不能用小模型優勢直接推論。

### Phase 3 — Hard physics & reliability

- 2D frustrated spin systems、Rydberg ruby lattice（若有可行的 Hamiltonian / ansatz 實作）。
- 除 energy error、energy variance 外，檢查 structure factor、correlations、winding sectors、string / Wilson-type observables；需要時搭配適當的拓樸診斷。
- 特別測試 QSL/VBS 近簡併區域：更新是否偏向錯誤 symmetry sector？不同 initializations 是否一致？

## 10. Success criteria 與 falsification

**有價值的成功結果**：

1. 在相同 model、samples、GPU-hours 下，QF-TR／GPWO 達到更低的 energy error 或 variance；
2. 對 complex/signful states，獨立驗證 phase-sensitive fidelity 控制能提升穩定性；
3. 隨 $P$ 增加，不因 metric matrix storage 而失去可擴展性，且總計算成本優於實用 baseline；
4. 在物理上困難的系統，不只優化能量，也不損害重要 observable。

**可能推翻方向的結果**：

- Overlap/fidelity estimator 的 variance 高到抵消 sample reuse 的優勢；
- PWO 的 phase clipping 已經足夠，額外 geometric penalty 只是增加成本；
- 多次 inner fitting 對少量 samples 嚴重過擬合；
- 微小步長下近似 SR，但有限步長沒有可測的實際優勢；
- 達標 wall-clock accuracy 並沒有因參數量增加而改善。

## 11. 最重要的 open questions

1. 能否做出低 variance、低 bias、低成本的 **complex quantum fidelity estimator**，尤其在 $P\gg M$ 時？
2. Fidelity trust-region constraint 比 PWO 原本的 amplitude/phase clipping 多提供了什麼可量化的幫助？
3. 是否能設計更好的 phase-aware sampling diagnostics，避免 ESS 良好但 overlap 嚴重相消？
4. 多次 first-order inner steps 的總成本，什麼條件下真的低於 MinSR/SPRING？
5. Quantum fidelity 作為 proximity measure 是否會阻礙跨 energy barrier 的有效搜尋？
6. 這種方法能否對預訓練 foundation NQS 做高效率 fine-tuning，進而跨 Hamiltonians 轉移？
7. 在拓樸近簡併區域，是否需要 sector-aware objective 或 symmetry constraints？

## 12. Next steps / MVP

**第一個可交付的最小實驗：**

- 一個可計算 complex wavefunction 的小型 autoregressive NQS；
- 一個有 ED reference 的模型；
- 對照 AdamW / MinSR / PWO / PWO+fidelity；
- 在完整 basis 上核對 Monte Carlo fidelity estimator；
- 畫出 energy vs GPU-seconds、fidelity vs iteration、ESS vs inner step、different-phase ablations。

只有當第一階段能觀察到真正的統計與運算優勢，才值得投入 GPWO 和 RL meta-optimizer。

---

## References / Starting points

1. Duque et al., **One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective** (2026), arXiv:2607.02292 — https://arxiv.org/abs/2607.02292
2. Chen & Heyl, **Empowering deep neural quantum states through efficient optimization**, *Nature Physics* (2024) — https://www.nature.com/articles/s41567-024-02566-1
3. Rende et al., **Foundation neural-networks quantum states as a unified Ansatz for multiple hamiltonians**, *Nature Communications* (2025) — https://www.nature.com/articles/s41467-025-62098-x

> **Research note:** 這份文件特別區分已被文獻提出的物理／數學基礎，與仍須實驗證實的新組合；若要正式寫成論文 proposal，下一步應完整檢查 PWO、SR、SPRING、existing fidelity-based projection 和 quantum natural policy gradient 的 prior art。
