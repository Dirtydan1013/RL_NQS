# RL_NQS

研究神經網路量子態（NQS）的訓練方法：當網路的參數量放大時，哪一種優化方法還訓練得動。

這是進行中的研究，不是可以直接拿來用的套件。目前的實驗規模很小（一維鏈、N ≤ 20、參數量 ≤ 20 萬），結論都還沒在大規模下檢驗過。

## 要問的問題

NQS 的標準優化方法是 SR（stochastic reconfiguration）及其變體（MinSR、SPRING、MARCH）。它們每一步都要解一個和樣本數或參數量有關的線性系統，參數量放大到語言模型的等級時成本很高。

這個專案想回答：

1. **有沒有只用一階優化器、成本隨參數量線性成長，但仍然保有量子幾何資訊的方法？** 候選做法是把虛時間演化的一步寫成一個擬合問題（fidelity），再用 Adam 走很多小步，可以再加上低秩的量子幾何張量（QGT）當作曲率修正。
2. **這類方法和 SR 家族相比，在大參數量下誰訓練得動？**

原始的研究提案在 [proposal.md](proposal.md)。

## 目前的結論

**一句話：第 2 個問題還沒有答案。** 做到一半發現，取樣訓練失敗的主因不是優化器，而是波函數掉進破壞對稱性的陷阱；目前的成果是弄清楚這些陷阱並找到避開的做法。

以下都是在一維 J1-J2 海森堡鏈上得到的。

| # | 結論 | 證據 |
|---|---|---|
| 1 | 沒有取樣雜訊時，Fidelity + Adam + 低秩 QGT 最快，也是唯一到 1e-7 的方法 | N=12，單一種子 |
| 2 | 換成取樣後這個排名不成立，幾乎所有方法都塌縮到少數組態 | N=12，20 條裡 17 條卡住 |
| 3 | 塌縮是相位觸發的，不是取樣覆蓋不足：把正確的符號結構給模型就不卡 | N=16、20，16 / 16 成功 |
| 4 | 讓振幅走得比相位慢就不塌縮（步長比 0.1，在 100 步內退火到 1） | N=16、20 各 8 / 8；不用時各 1 / 8 |
| 5 | J2=0.7 有另一種陷阱：停在基態和第一激發態各半的二聚化態，破壞平移對稱 | 21 條全部如此 |
| 6 | 平移對稱投影可以避開它，用的平移數越多誤差越低（2 個約 8e-3，16 個約 5e-4 到 1e-3） | 各 2 到 4 個種子 |
| 7 | 預設的訓練迴圈有雜訊底，後期要降學習率或加樣本才守得住好的狀態 | 5e-4 的起點被拉到 6e-3 |

第 4、6、7 條合起來是目前的穩定配方：**步長比 + 對稱投影 + 學習率衰減**。

試過但沒用的：換內層優化器（Muon、SR、半次方 SR）、強制自旋翻轉對稱、振幅和相位一起放慢、改用實數波函數加符號的表示法、自動調整步長比。

還沒做的：用穩定配方在更大的模型上重做優化方法的比較，也就是回到原本的問題。

每組實驗的設計、數字、結論和更正紀錄都在 [EXPERIMENTS.md](EXPERIMENTS.md)。讀結論前請先看其中第 2 節的可重現性限制。

## 環境

- Python 3.11 或 3.12，套件用 [uv](https://docs.astral.sh/uv/) 管理，版本鎖在 `uv.lock`。
- 主要相依：JAX（CUDA 12 版）、NetKet、Optax、NumPy、SciPy、Matplotlib。
- 計算全程使用雙精度。
- GPU：實驗是在單張 GPU 上跑的。N=12 的小實驗和測試可以只用 CPU。

安裝：

```bash
uv sync
```

跑測試（CPU，約 3 分鐘）：

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```

## 程式架構

```
src/rlnqs/        核心函式庫
experiments/      訓練入口與診斷腳本
scripts/          Slurm 送件腳本與每組實驗的指令清單
tests/            測試
summary/          從結果檔彙整出的表格（CSV）
logs/             訓練日誌
reports/、research_notes/   文獻回顧
```

### 核心函式庫（`src/rlnqs`）

| 檔案 | 內容 |
|---|---|
| [model.py](src/rlnqs/model.py) | 波函數：自迴歸的因果 transformer，log ψ = ½ log p + iφ，振幅和相位共用主幹。機率是精確歸一的，可以直接取樣，不需要馬可夫鏈 |
| [exact.py](src/rlnqs/exact.py) | 小系統在完整基底上的精確量（能量、梯度、QGT），沒有取樣雜訊 |
| [sampled.py](src/rlnqs/sampled.py) | 上面那些量的取樣版本，含升溫取樣、模糊取樣和平移對稱投影 |
| [objectives.py](src/rlnqs/objectives.py) | 內層迴圈的目標函數（fidelity 擬合、線性化版本、PWO 等） |
| [solvers.py](src/rlnqs/solvers.py) | 內層求解器：Adam、低秩 QGT 修正、Muon、CGLS |
| [jasr.py](src/rlnqs/jasr.py) | 從 JaQMC 移植的 robust SR / SPRING / MARCH |

### 訓練入口（`experiments`）

| 腳本 | 用途 |
|---|---|
| [exact_train.py](experiments/exact_train.py) | 精確模式訓練：沒有取樣雜訊，只比較優化器 |
| [sampled_train.py](experiments/sampled_train.py) | 取樣訓練：大部分實驗用這支 |
| [supervised_fit.py](experiments/supervised_fit.py) | 直接擬合精確基態，用來檢查網路的表達能力夠不夠 |

其餘是診斷和彙整用的腳本，例如 [symmetry_check.py](experiments/symmetry_check.py)（訓練後的狀態落在哪個對稱性區塊）、[lowstate_overlap.py](experiments/lowstate_overlap.py)（狀態在低能譜上的組成）、[make_summary.py](experiments/make_summary.py)（產生 `summary/` 的表格）。每支腳本開頭的說明有用法。

所有方法每一步都在近似同一件事：在固定的信賴區域內走一步虛時間演化。差別只在這一步怎麼實現，所以曲線之間的差異反映的是優化器。

## 怎麼跑

單條訓練，以目前的穩定配方為例（N=16、J2=0.7、8 個平移的對稱投影）：

```bash
.venv/bin/python experiments/sampled_train.py \
  --method fidreg --K 32 --lr 3e-4 \
  --n-sites 16 --j2 0.7 \
  --amp-ratio 0.1 --amp-ratio-anneal 100 \
  --trans-sym -1 --trans-n 8 \
  --steps 600 --seed 0 --tag demo
```

結果寫到 `results/strain_demo.json`（訓練曲線）和 `results/sfinal_demo.npy`（最終參數）。

每組實驗的確切指令在 `scripts/runs_<名稱>.txt`，一行一條 run。送到 Slurm：

```bash
scripts/submit.sh <job 名稱> <腳本和參數>              # 單條
scripts/submit_many.sh <job 名稱> <同時跑幾條> <清單>   # 一份清單共用一張 GPU
```

這兩支腳本寫死了我們叢集的節點名稱和資源設定，換環境要改。

## 這個 repo 沒有的東西

- **原始結果檔和模型參數**（`results/`，約 300 MB）沒有進版本控制。repo 裡只有彙整後的表格（`summary/`）和日誌（`logs/`）。所以剛 clone 下來時，`make_summary.py` 和各支診斷腳本沒有輸入可讀，要先重跑實驗。
- **實驗期間的程式版本**。版本控制是實驗做完後才開始的，早期結果是舊版程式跑的。
