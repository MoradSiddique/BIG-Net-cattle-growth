**BN3_ablation.** BIG-Net ablations, origin May (M1+M2 -> M3), paired on shared repeats. -SSL: frozen DINOv2; -split: no identity/state split; -curve: direct-regression transformer; -ODE: no ODE residual; -sim: no simulation pretraining; -warp: plain Brody curve; -photos: records only.

        Variant  Reps MAE W MAE ADG    R²Δ MAE BCS CRPS ADG Cov80/95 ADG p DM ADG vs BIG-Net p DM BCS vs BIG-Net
        BIG-Net    10  3.61  0.1165 -0.040   0.149   0.0884    0.81/0.94                  --                  --
   BIG-Net -ODE     2  3.55  0.1146 -0.020   0.149   0.0867    0.82/0.94               0.091               0.471
   BIG-Net -SSL     2  3.55  0.1146 -0.030   0.147   0.0880    0.81/0.95               0.919               0.404
 BIG-Net -curve     2  3.64  0.1173 -0.049   0.148   0.0936    0.81/0.95               0.560               0.532
BIG-Net -photos     2  3.54  0.1143 -0.015   0.148   0.0863    0.81/0.94               0.036               0.260
   BIG-Net -sim     2  3.62  0.1167 -0.060   0.149   0.0925    0.84/0.96               0.275               0.505
 BIG-Net -split     2  3.58  0.1156 -0.024   0.149   0.0871    0.81/0.93               0.402               0.460
  BIG-Net -warp     2  3.55  0.1145 -0.028   0.149   0.0866    0.81/0.95               0.969               0.044
