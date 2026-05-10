\# Uncertainty Under Degradation: A Controlled MNIST Study



\*\*Core thesis:\*\* prediction entropy is a more sensitive early-warning signal 

of model degradation than accuracy alone — demonstrated across three 

mechanistically distinct data quality degradation regimes.



\[!\[Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HusamHassan2301/mnist-uncertainty-degradation/blob/main/notebook.ipynb)



\---



\## Results summary



| Experiment | Degradation type | Entropy warns at | Accuracy drops at | Gap |

|---|---|---|---|---|

| A | Gaussian pixel noise | σ = 0.2 | σ = 0.4 | \*\*0.2 σ-units\*\* |

| B | Symmetric label noise | ρ = 0.1 | ρ = 0.8 | \*\*0.7 ρ-units\*\* |

| C | Class imbalance | — | level 10 | null result (MNIST) |



\---



\## Figures



\### Experiment A — Gaussian pixel noise

!\[Exp A](figures/exp\_A\_fixed.png)



\*Dual-axis plot: accuracy (left) vs mean entropy in nats (right). 

Shaded region marks the early-warning zone where entropy rises 

before accuracy falls. KL divergence from clean baseline grows 

exponentially, reaching 2.91 nats at σ=1.0.\*



\### Experiment B — Symmetric label noise

!\[Exp B](figures/exp\_B\_fixed.png)



\*Three panels: (left) early-warning gap of 0.7 ρ-units — entropy 

rises 39× at ρ=0.1 while accuracy holds at 98.9%, preceding a 

phase-transition collapse at ρ=0.8; (centre) KL divergence; 

(right) ECE overconfidence-then-reset signature at collapse point.\*



\### Experiment C — Class imbalance

!\[Exp C](figures/exp\_C\_fixed.png)



\*Per-class entropy heatmap (left) reveals asymmetric degradation 

invisible to aggregate metrics. Both metrics remain stable on MNIST, 

indicating entropy sensitivity to coverage gaps is dataset-dependent 

on linearly-separable benchmarks.\*



\### All experiments — synthesis

!\[All](figures/all\_experiments.png)



\---



\## Model



A simple CNN trained on clean MNIST (60,000 train / 10,000 test).



| Component | Detail |

|---|---|

| Architecture | Conv(32) → BN → ReLU → Pool → Conv(64) → BN → ReLU → Pool → FC(128) → FC(10) |

| Parameters | \~421,000 |

| Optimiser | Adam, lr=1e-3, StepLR ×0.5 at epoch 5 |

| Loss | CrossEntropyLoss |

| Epochs | 10 |

| Clean baseline | 99.2% test accuracy, H = 0.012 nats |



\---



\## Metrics



At every degradation level, four metrics are recorded:



| Metric | Formula | Range |

|---|---|---|

| Accuracy | (1/N) Σ 𝟙\[ŷᵢ = yᵢ] | \[0, 1] |

| Mean entropy | −Σ p̂ₖ log p̂ₖ | \[0, log(10)] = \[0, 2.303] nats |

| KL divergence | Σ p\_clean log(p\_clean / p\_degraded) | \[0, ∞) |

| ECE | Σ\_b (|B\_b|/N) \\|acc(B\_b) − conf(B\_b)\\| | \[0, 1] |



\---



\## Experiments



\*\*A — Pixel noise:\*\* Gaussian noise N(0, σ²) injected into normalised 

test pixels at σ ∈ {0.0, 0.1, …, 1.0}. Model weights frozen after 

clean training. No input clipping applied.



\*\*B — Label noise:\*\* Symmetric label-flip rate ρ ∈ {0.0, 0.1, …, 1.0}. 

At each level a fresh model is trained from scratch on the corrupted 

training set and evaluated on the clean test set. Corrupted labels 

sampled uniformly from the remaining K−1 classes.



\*\*C — Class imbalance:\*\* Progressive minority-class removal schedule. 

At level k, classes 0 through k−1 are downsampled by successive 

halvings (minimum 2% retention). Fresh model trained at each level, 

evaluated on balanced clean test set. Per-class entropy recorded 

alongside aggregate metrics.



\---



\## Key findings



\*\*Experiment B produced the strongest early-warning signal.\*\* Entropy 

rose 39× (0.014 → 0.547 nats) at the first noise level (ρ=0.1) while 

accuracy remained at 98.9%. The model then maintained near-maximum 

entropy (2.22 nats) through ρ=0.7 before accuracy collapsed at ρ=0.8 

(99.4% → 10.3%). ECE peaked at 0.74 immediately before collapse then 

reset to near zero — a distinctive overconfidence-then-reset signature.



\*\*KL divergence is more sensitive than entropy under pixel noise.\*\* 

Under Experiment A, entropy reached only 0.24 nats (10% of ceiling) 

at σ=1.0 due to BatchNorm overconfidence. KL divergence grew 

exponentially to 2.91 nats, providing a substantially more sensitive 

signal of distributional drift.



\*\*Experiment C is a scoped null result.\*\* MNIST's linear separability 

means the CNN generalises well even under severe class imbalance 

(accuracy 99.1% → 94.7%, entropy ≤ 0.113 nats across all 11 levels). 

This result scopes the entropy early-warning finding to input-corruption 

and supervision-corruption regimes and identifies harder, higher-dimensional 

datasets as the natural extension.



\---



\## Reproducing



```bash

\# Clone

git clone https://github.com/HusamHassan2301/mnist-uncertainty-degradation.git

cd mnist-uncertainty-degradation



\# Install dependencies

pip install -r requirements.txt



\# Or run directly in Colab (recommended — free GPU)

\# Click the badge at the top of this README

```



\*\*Colab runtime:\*\* \~25 minutes on T4 GPU.  

\*\*Local runtime:\*\* \~2.5 hours on CPU (Experiments B and C retrain 11 models each).



\---



\## Repository structure



```

mnist-uncertainty-degradation/

├── notebook.ipynb        # Complete experiment (all cells)

├── figures/

│   ├── exp\_A\_fixed.png   # Pixel noise — dual axis

│   ├── exp\_B\_fixed.png   # Label noise — three panel

│   ├── exp\_C\_fixed.png   # Class imbalance — heatmap

│   └── all\_experiments.png

├── results/

│   ├── results\_A.csv     # 11 rows × 5 metrics

│   ├── results\_B.csv

│   └── results\_C.csv

├── requirements.txt

├── LICENSE

└── README.md

```



\---



\## References



\- Gal, Y. \& Ghahramani, Z. (2016). Dropout as a Bayesian approximation. \*ICML\*.

\- Ovadia, Y. et al. (2019). Can you trust your model's uncertainty? \*NeurIPS\*.

\- Murphy, K. (2022). \*Probabilistic Machine Learning: An Introduction\*. MIT Press.

\- LeCun, Y. et al. (1998). Gradient-based learning applied to document recognition. \*IEEE\*.



\---



\## Contact



\*\*Husam Hassan\*\*  

GitHub: \[HusamHassan2301](https://github.com/HusamHassan2301)

