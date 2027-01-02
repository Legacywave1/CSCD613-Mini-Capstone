# D3 supplementary optimisation

[Open notebook on GitHub](D3_Optimisation.ipynb) · [Review, page 3](../../report/review/CSCD613_Review.pdf#page=3)

This is a separate development experiment. The approved Stage 4 model remains the recommendation. The best alternative improved mean average precision by just 0.000062 and won three of ten folds. It did not reduce Brier loss.

Download the notebook and open it in a private Jupyter or Colab session. Follow its setup instructions. The local run used Python 3.12.13. The notebook downloads the original UCI data and recreates the patient-grouped folds. Keep patient files private. No final test predictions are required.

See the [40 fits](experiment.csv), [paired comparisons](optimisation.csv) and [separate Stage 3 probability blend](blend.csv). The blend uses private validation checkpoints and is outside the notebook. Codex assisted with the code and analysis.
