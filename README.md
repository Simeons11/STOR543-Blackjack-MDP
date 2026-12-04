# Blackjack as a Markov Decision Process

STOR 543 project — [read the report](https://github.com/Simeons11/STOR543-Blackjack-MDP) and reproduce the reconstructed infinite-deck calculations.

## Run

Install Python 3 and dependencies:

```bash
pip install -r requirements.txt
```

Open **Blackjack.ipynb** in Jupyter and run all cells. It has seven short code cells; the implementation lives in `src/blackjack_model.py` so the notebook shows the results and plots without hundreds of lines of code.

## Figures

| Report figure | Image | What it shows |
|---|---|---|
| Figure 1 | [Strategy tables](figures/Figure_1_Strategy_Tables.png) | Hard, soft, and pair decisions |
| Figure 2 | [Strategy comparison](figures/Figure_2_Strategy_Comparison.png) | House edge across strategies |
| Figure 3 | [Action values](figures/Figure_3_Action_Values.png) | Hit and stand decisions, with split example |
| Figure 4 | [Rule sensitivity](figures/Figure_4_Rule_Sensitivity.png) | Rule changes and house edge |

## Scope

**This is a reconstruction, not the original experimental source code.** The theoretical infinite-deck model and rule sensitivity are implemented, but Monte Carlo samples may differ from the write-up. The six-deck counting experiment and independent published 350-cell benchmark verification in the report are not implemented, so those analyses are not fully reproducible here. Figures may differ in cosmetic styling from the report.
