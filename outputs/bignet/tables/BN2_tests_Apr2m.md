**BN2_tests_Apr2m.** Origin Apr2m (birth+M1 -> M3, 61 d). Paired Diebold–Mariano (HLN; negative = BIG-Net better) and TOST (margins 0.01 kg/d, 0.31 kg, 0.05 BCS; fixed in advance) on per-animal errors averaged over the shared repeats; Holm-adjusted within each family.

                                 Comparison  Reps ΔMAE ADG DM ADG p (Holm) p TOST ADG  ΔMAE W p W (Holm) p TOST W ΔMAE BCS p BCS (Holm) p CRPS (Holm)
                BIG-Net vs B0 Carry-forward     5  -0.3128 -19.46   <0.001      1.000 -19.083     <0.001    1.000   -0.291       <0.001        <0.001
                    BIG-Net vs B1 Mean gain     5  +0.0005  +0.75    1.000     <0.001  +0.030      1.000   <0.001   +0.002        1.000        <0.001
                 BIG-Net vs B2 Linear trend     5  -0.1775 -10.90   <0.001      1.000 -10.825     <0.001    1.000   -0.291       <0.001        <0.001
                BIG-Net vs B2s Shrunk trend     5  -0.0002  +0.12    1.000     <0.001  -0.013      1.000   <0.001   +0.002        1.000        <0.001
                          BIG-Net vs B3 GBM     5  -0.0058  -1.49    1.000      0.154  -0.356      1.000    0.573   -0.046        0.067         0.920
                           BIG-Net vs B3 RF     5  -0.0007  -0.82    1.000     <0.001  -0.045      1.000    0.017   -0.020        0.149         0.011
                        BIG-Net vs B3 Ridge     5  +0.0022  +0.67    1.000     <0.001  +0.132      1.000    0.057   +0.002        1.000        <0.001
                          BIG-Net vs B3 SVR     5  +0.0005  +0.39    1.000     <0.001  +0.033      1.000    0.012   -0.003        1.000         0.002
             BIG-Net vs B5 Bayes, no images     3  +0.0042  +0.70    1.000      0.041  +0.257      1.000    0.397   -0.006        0.843         0.007
                   BIG-Net vs B6 CNN fusion     5  +0.0030  +0.24    1.000     <0.001  +0.184      1.000    0.169   -0.000        1.000         0.004
           BIG-Net vs B7 Image-weight trend     5  -0.2898  -4.50   <0.001      1.000 -17.677     <0.001    1.000   -0.309       <0.001        <0.001
        BIG-Net vs B8 Animal BLUP shrinkage     5  +0.0001  +0.30    1.000     <0.001  +0.004      1.000   <0.001   +0.002        1.000        <0.001
              BIG-Net vs B9 Group mean (EB)     5  +0.0033  +1.34    1.000      0.005  +0.200      1.000    0.238   +0.002        1.000        <0.001
      BIG-Net vs E1 Elastic net (nested CV)     5  +0.0021  +0.48    1.000     <0.001  +0.129      1.000    0.049   +0.001        1.000         0.001
     BIG-Net vs E2 Huber robust (nested CV)     5  +0.0014  +0.07    1.000      0.014  +0.085      1.000    0.170   -0.035        0.109         0.070
       BIG-Net vs E3 Gaussian process (ARD)     5  +0.0000  -0.56    1.000     <0.001  +0.003      1.000    0.017   -0.016        0.900         0.081
    BIG-Net vs E4 Random forest (nested CV)     5  +0.0003  -0.05    1.000     <0.001  +0.020      1.000   <0.001   -0.004        1.000        <0.001
BIG-Net vs E5 Gradient boosting (nested CV)     5  -0.0002  -0.29    1.000     <0.001  -0.011      1.000   <0.001   -0.003        1.000        <0.001
 BIG-Net vs E6 Stacked ensemble (nested CV)     5  +0.0003  +0.16    1.000     <0.001  +0.019      1.000   <0.001   -0.002        1.000        <0.001
                          BIG-Net vs LGS-MV     3  +0.0037  +0.58    1.000      0.029  +0.228      1.000    0.341   -0.005        0.838         0.010
             BIG-Net vs M7 MobileNet fusion    10  -0.0000  -1.34    1.000     <0.001  -0.001      1.000   <0.001   -0.000        1.000         0.001
                         BIG-Net vs N1 LSTM    10  -0.0054  -1.09    1.000      0.223  -0.329      1.000    0.520   -0.046        0.358         0.920
                          BIG-Net vs N2 GRU    10  -0.0072  -1.42    1.000      0.331  -0.440      1.000    0.632   -0.061        0.102         0.908
