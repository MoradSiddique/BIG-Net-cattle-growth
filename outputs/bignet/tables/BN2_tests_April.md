**BN2_tests_April.** Origin April (birth+M1 -> M2). Paired Diebold–Mariano (HLN; negative = BIG-Net better) and TOST (margins 0.01 kg/d, 0.31 kg, 0.05 BCS; fixed in advance) on per-animal errors averaged over the shared repeats; Holm-adjusted within each family.

                                 Comparison  Reps ΔMAE ADG DM ADG p (Holm) p TOST ADG  ΔMAE W p W (Holm) p TOST W ΔMAE BCS p BCS (Holm) p CRPS (Holm)
                BIG-Net vs B0 Carry-forward    10  -0.3198 -19.00   <0.001      1.000  -9.595     <0.001    1.000   -0.131       <0.001        <0.001
                    BIG-Net vs B1 Mean gain    10  -0.0004  -0.75    1.000     <0.001  -0.013      1.000   <0.001   +0.003        1.000        <0.001
                 BIG-Net vs B2 Linear trend    10  -0.1834 -10.44   <0.001      1.000  -5.502     <0.001    1.000   -0.130       <0.001        <0.001
                BIG-Net vs B2s Shrunk trend    10  -0.0009  -0.55    1.000     <0.001  -0.026      1.000   <0.001   +0.003        1.000        <0.001
                          BIG-Net vs B3 GBM    10  -0.0090  -1.85    1.000      0.412  -0.271      1.000    0.383   -0.022        1.000         1.000
                           BIG-Net vs B3 RF    10  -0.0061  -1.53    1.000      0.047  -0.184      1.000    0.035   -0.010        1.000         0.216
                        BIG-Net vs B3 Ridge    10  +0.0018  +1.06    1.000     <0.001  +0.055      1.000   <0.001   +0.002        1.000        <0.001
                          BIG-Net vs B3 SVR    10  -0.0008  +0.11    1.000     <0.001  -0.025      1.000   <0.001   -0.002        1.000         0.007
                   BIG-Net vs B4 Brody NLME     5  -0.0085  -2.57    0.247      0.366  -0.256      0.247    0.337   -0.006        1.000         1.000
             BIG-Net vs B5 Bayes, no images     3  +0.0035  +0.75    1.000      0.032  +0.106      1.000    0.026   -0.006        1.000         0.008
                   BIG-Net vs B6 CNN fusion    10  +0.0008  +0.68    1.000     <0.001  +0.023      1.000   <0.001   -0.004        1.000         0.005
           BIG-Net vs B7 Image-weight trend    10  -0.5788  -4.55   <0.001      1.000 -17.364     <0.001    1.000   -0.179       <0.001        <0.001
        BIG-Net vs B8 Animal BLUP shrinkage    10  -0.0003  -0.37    1.000     <0.001  -0.009      1.000   <0.001   +0.003        1.000        <0.001
              BIG-Net vs B9 Group mean (EB)    10  +0.0021  +1.12    1.000     <0.001  +0.064      1.000   <0.001   +0.003        1.000        <0.001
      BIG-Net vs E1 Elastic net (nested CV)     5  +0.0026  +1.12    1.000      0.002  +0.078      1.000    0.001   +0.004        1.000        <0.001
     BIG-Net vs E2 Huber robust (nested CV)     5  -0.0015  -0.06    1.000      0.015  -0.044      1.000    0.012   +0.008        1.000         0.131
       BIG-Net vs E3 Gaussian process (ARD)     5  -0.0036  -1.06    1.000      0.001  -0.107      1.000   <0.001   -0.017        0.044         0.216
    BIG-Net vs E4 Random forest (nested CV)     5  -0.0033  -2.52    0.266     <0.001  -0.098      0.266   <0.001   +0.001        1.000         0.002
BIG-Net vs E5 Gradient boosting (nested CV)     5  -0.0020  -0.96    1.000     <0.001  -0.061      1.000   <0.001   +0.001        1.000        <0.001
 BIG-Net vs E6 Stacked ensemble (nested CV)     5  -0.0023  -2.23    0.539     <0.001  -0.070      0.539   <0.001   +0.001        1.000         0.020
                          BIG-Net vs LGS-MV     3  -0.0007  -0.30    1.000      0.009  -0.020      1.000    0.007   -0.012        1.000         0.534
             BIG-Net vs M7 MobileNet fusion    10  -0.0008  -0.33    1.000     <0.001  -0.024      1.000   <0.001   -0.000        1.000        <0.001
                         BIG-Net vs N1 LSTM    10  -0.0033  -1.18    1.000      0.119  -0.099      1.000    0.108   -0.024        1.000         1.000
                          BIG-Net vs N2 GRU    10  -0.0030  -1.12    1.000      0.117  -0.089      1.000    0.106   -0.028        1.000         1.000
