| feature_group | n_features | mask_domain | invariance_design | non_finite_all | zero_var_train | median_abs_train | mean_img_ms_total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shape | 26 | blade_mask + full_leaf_mask | Scale-, rotation-, reflection- & translation-invariant dimensionless geometry | 0 | 0 | 0.8070 | 148.6242 |
| margin | 44 | Canonical blade_mask (sqrt(A)=128) | Multiscale HoCS curvature, EFD harmonic power, radial FFT & sinus depth | 0 | 0 | 0.0646 | 148.6242 |
| texture | 26 | 5x5 eroded interior blade_mask | Intra-leaf z-norm LBP, sentinel-isolated GLCM, venation ridges & coherence | 0 | 0 | 0.1717 | 148.6242 |
| color | 16 | 5x5 eroded interior blade_mask | L1 RGB chromaticity, ExG/GRVI, relative Lab chroma & core-margin differential | 0 | 0 | 0.1003 | 148.6242 |
| TOTAL | 112 | Strictly inside OpenCV leaf masks (0 bg px) | Zero background dependency (max_abs_diff == 0.0) | 0 | 0 | 0.1749 | 148.6242 |
