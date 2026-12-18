**BN2_tests_May.** Origin May (M1+M2 -> M3). Paired Diebold–Mariano (HLN; negative = BIG-Net better) and TOST (margins 0.01 kg/d, 0.31 kg, 0.05 BCS; fixed in advance) on per-animal errors averaged over the shared repeats; Holm-adjusted within each family.

                                 Comparison  Reps ΔMAE ADG DM ADG p (Holm) p TOST ADG  ΔMAE W p W (Holm) p TOST W ΔMAE BCS p BCS (Holm) p CRPS (Holm)
                BIG-Net vs B0 Carry-forward    10  -0.2631 -11.80   <0.001      1.000  -8.158     <0.001    1.000   -0.109       <0.001        <0.001
                    BIG-Net vs B1 Mean gain    10  -0.0001  +0.39    1.000     <0.001  -0.003      1.000   <0.001   +0.000        1.000         1.000
                 BIG-Net vs B2 Linear trend    10  -0.0199  -2.11    0.630      0.857  -0.616      0.630    0.857   -0.028        0.095         0.958
                BIG-Net vs B2s Shrunk trend    10  +0.0004  +0.01    1.000     <0.001  +0.013      1.000   <0.001   +0.000        1.000         1.000
                          BIG-Net vs B3 GBM    10  -0.0221  -3.95    0.003      0.980  -0.685      0.003    0.980   -0.033        0.006         0.001
                           BIG-Net vs B3 RF    10  -0.0017  -1.92    0.915      0.001  -0.052      0.915    0.001   -0.016        0.003         1.000
                        BIG-Net vs B3 Ridge    10  -0.0008  -0.71    1.000     <0.001  -0.025      1.000   <0.001   -0.000        1.000         1.000
                          BIG-Net vs B3 SVR    10  +0.0031  +0.74    1.000      0.002  +0.095      1.000    0.002   -0.002        1.000         1.000
                   BIG-Net vs B4 Brody NLME     5  -0.0214  -2.51    0.258      0.969  -0.663      0.258    0.969   -0.032        0.027         0.270
             BIG-Net vs B5 Bayes, no images     3  -0.0006  -0.33    1.000      0.002  -0.018      1.000    0.002   -0.032        0.027         1.000
                   BIG-Net vs B6 CNN fusion    10  -0.0007  +0.23    1.000      0.001  -0.022      1.000    0.001   -0.006        1.000         1.000
           BIG-Net vs B7 Image-weight trend    10  -0.6978  -5.83   <0.001      1.000 -21.633     <0.001    1.000   -0.199       <0.001        <0.001
        BIG-Net vs B8 Animal BLUP shrinkage    10  +0.0004  +0.55    1.000     <0.001  +0.012      1.000   <0.001   +0.001        1.000         0.965
              BIG-Net vs B9 Group mean (EB)    10  +0.0001  -0.01    1.000     <0.001  +0.003      1.000   <0.001   +0.000        1.000         1.000
      BIG-Net vs E1 Elastic net (nested CV)     5  -0.0002  -0.36    1.000     <0.001  -0.007      1.000   <0.001   -0.001        0.487         1.000
     BIG-Net vs E2 Huber robust (nested CV)     5  -0.0022  -0.89    1.000      0.083  -0.067      1.000    0.083   -0.034        0.087         1.000
       BIG-Net vs E3 Gaussian process (ARD)     5  -0.0092  -2.40    0.325      0.418  -0.284      0.325    0.418   -0.022        0.105         0.014
    BIG-Net vs E4 Random forest (nested CV)     5  -0.0007  -1.32    1.000     <0.001  -0.022      1.000   <0.001   -0.005        0.019         1.000
BIG-Net vs E5 Gradient boosting (nested CV)     5  -0.0010  -1.03    1.000     <0.001  -0.031      1.000   <0.001   -0.003        0.022         1.000
 BIG-Net vs E6 Stacked ensemble (nested CV)     5  -0.0002  -0.42    1.000     <0.001  -0.006      1.000   <0.001   +0.000        1.000         1.000
                          BIG-Net vs LGS-MV     3  -0.0035  -1.15    1.000      0.038  -0.109      1.000    0.038   -0.034        0.027         1.000
             BIG-Net vs M7 MobileNet fusion    10  -0.0013  -0.66    1.000     <0.001  -0.040      1.000   <0.001   -0.001        1.000         1.000
                         BIG-Net vs N1 LSTM    10  -0.0308  -2.87    0.100      0.980  -0.955      0.100    0.980   -0.052        0.012        <0.001
                          BIG-Net vs N2 GRU    10  -0.0339  -3.12    0.050      0.987  -1.051      0.050    0.987   -0.047        0.023        <0.001
