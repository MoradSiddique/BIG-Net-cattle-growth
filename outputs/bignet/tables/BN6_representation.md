**BN6_representation.** Encoder checks on the test animals of each fold: re-identification (visit-2 photo retrieves the same animal's visit-1 photo, same view; all-views = concatenated) and linear-probe R² of BCS from view-averaged z_state.

 variant  folds  reid_top1  reid_top1_sd  reid_allviews  chance  bcs_probe_r2  bcs_probe_r2_sd
  frozen     10      0.410         0.083          0.683   0.051        -0.022            0.181
    full     50      0.416         0.066          0.565   0.051        -0.047            0.155
full_n20     10      0.340         0.052          0.535   0.051        -0.181            0.218
full_n40     10      0.377         0.065          0.577   0.051        -0.026            0.169
full_n60     10      0.418         0.077          0.606   0.051        -0.054            0.161
 nosplit     10      0.514         0.074          0.698   0.051        -0.131            0.276
