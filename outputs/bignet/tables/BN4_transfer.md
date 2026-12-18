**BN4_transfer.** Any-horizon transfer: trained on April->May growth only (no June data of any animal), evaluated on May->June of the held-out animals.

                               Setting  Reps MAE W MAE ADG    R²Δ CRPS ADG Cov80/95 ADG
BIG-Net, train Apr->May, test May->Jun    10  3.63  0.1173 -0.062   0.0932    0.75/0.88
           BIG-Net, trained May origin    10  3.61  0.1165 -0.040   0.0884    0.81/0.94
             B1 Mean gain (May origin)    10  3.61  0.1164 -0.027   0.0858    0.83/0.92
          B2 Linear trend (May origin)    10  4.21  0.1359 -0.399   0.0997    0.83/0.94
