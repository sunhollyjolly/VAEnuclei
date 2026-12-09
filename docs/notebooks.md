# Notebook directory

Start with a dataset configuration, inspect QC, then choose the downstream analysis relevant to your study. Notebook titles and filenames describe intended analyses; their findings were not independently reproduced during this source upload.

## Suggested entry points

| Task | Notebook |
| --- | --- |
| Ex-vivo processing | [ex_vivo_config.ipynb](../config/Duhita/ex_vivo_config.ipynb) |
| In-vivo processing | [in_vivo_config.ipynb](../config/Duhita/in_vivo_config.ipynb) |
| Megakaryocyte processing | [Megakaryocytes.ipynb](../config/Kapil/Megakaryocytes.ipynb) |
| Feature-table preparation | [part0_Step1_load_data_prep_stat.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part0_Step1_load_data_prep_stat.ipynb) |
| NMCO donor-paired baseline | [part1_NMCO_basic_paired_classification.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part1_NMCO_basic_paired_classification.ipynb) |
| Raw 3D population-state analysis | [part2_3D_R2Plus1D_population_occupancy_LOPO.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part2_3D_R2Plus1D_population_occupancy_LOPO.ipynb) |
| Historical CNN-VAE training | [Training_VAE_and_Embedding.ipynb](../src/feature_extraction/Training_VAE_and_Embedding.ipynb) |

## Complete PSI notebook inventory

Notebook code is preserved, with saved outputs cleared. Review absolute paths and dependencies before execution. Files under `archive/` retain the source project's archival classification.

### `config/Duhita`

- [Fig1_epi_config.ipynb](../config/Duhita/Fig1_epi_config.ipynb)
- [Fig1_subtype_config.ipynb](../config/Duhita/Fig1_subtype_config.ipynb)
- [Fig5_2_conditioned_media_config.ipynb](../config/Duhita/Fig5_2_conditioned_media_config.ipynb)
- [config.ipynb](../config/Duhita/config.ipynb)
- [duhita.ipynb](../config/Duhita/duhita.ipynb)
- [ex_vivo_config.ipynb](../config/Duhita/ex_vivo_config.ipynb)
- [in_vivo_config.ipynb](../config/Duhita/in_vivo_config.ipynb)
- [old_ex_vivo_config.ipynb](../config/Duhita/old_ex_vivo_config.ipynb)
- [supple_conditioned_media_time_op.ipynb](../config/Duhita/supple_conditioned_media_time_op.ipynb)
- [supple_time_point_op.ipynb](../config/Duhita/supple_time_point_op.ipynb)

### `config/Kapil`

- [Megakaryocytes.ipynb](../config/Kapil/Megakaryocytes.ipynb)

### `notebooks`

- [QC_visualize.ipynb](../notebooks/QC_visualize.ipynb)
- [marker_fine_tune.ipynb](../notebooks/marker_fine_tune.ipynb)
- [redo_extra_qc_epi_area_feature_ext.ipynb](../notebooks/redo_extra_qc_epi_area_feature_ext.ipynb)
- [rein_config.ipynb](../notebooks/rein_config.ipynb)
- [visualize_extra_qc.ipynb](../notebooks/visualize_extra_qc.ipynb)

### `notebooks/analysis/Duhita/Fig1_classification`

- [VAEnuclei_DAPI_only_fixedZ21_3D_population_LOPO.ipynb](../notebooks/analysis/Duhita/Fig1_classification/VAEnuclei_DAPI_only_fixedZ21_3D_population_LOPO.ipynb)
- [part0B_Step1_load_data_prep_CD19.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part0B_Step1_load_data_prep_CD19.ipynb)
- [part0_Step1_load_data_prep_stat.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part0_Step1_load_data_prep_stat.ipynb)
- [part1_1_NMCO_CD19_classification_only.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part1_1_NMCO_CD19_classification_only.ipynb)
- [part1_NMCO_basic_paired_classification.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part1_NMCO_basic_paired_classification.ipynb)
- [part2_3D_R2Plus1D_population_occupancy_LOPO.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part2_3D_R2Plus1D_population_occupancy_LOPO.ipynb)
- [part3_existing_data_biology_reanalysis.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part3_existing_data_biology_reanalysis.ipynb)
- [part4_raw3d_mechanistic_features.ipynb](../notebooks/analysis/Duhita/Fig1_classification/part4_raw3d_mechanistic_features.ipynb)
- [radial_alternative_signal_tests.ipynb](../notebooks/analysis/Duhita/Fig1_classification/radial_alternative_signal_tests.ipynb)
- [radial_marker_hotspot.ipynb](../notebooks/analysis/Duhita/Fig1_classification/radial_marker_hotspot.ipynb)

### `notebooks/analysis/Duhita/Fig1_classification/archive`

- [SimCLRModel.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/SimCLRModel.ipynb)
- [ex_vivo_fig1_1_subtype_classification_2.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/ex_vivo_fig1_1_subtype_classification_2.ipynb)
- [fig1_1_subtype_classification.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/fig1_1_subtype_classification.ipynb)
- [fig1_2_epi.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/fig1_2_epi.ipynb)
- [part1_10_radial_features_lightgbm_distributional_LOPO.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_10_radial_features_lightgbm_distributional_LOPO.ipynb)
- [part1_conditioned_media_rein_classification.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_conditioned_media_rein_classification.ipynb)
- [part1_handcrafted_floor.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_handcrafted_floor.ipynb)
- [part1_improved_with_10_radial_features.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_improved_with_10_radial_features.ipynb)
- [part1_improved_with_10_radial_features_v2.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_improved_with_10_radial_features_v2.ipynb)
- [part1_nmco_only_lightgbm_distributional_LOPO.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_nmco_only_lightgbm_distributional_LOPO.ipynb)
- [part1_whole_chromark_distributional_classifier.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part1_whole_chromark_distributional_classifier.ipynb)
- [part2_3D_response_state_distribution.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part2_3D_response_state_distribution.ipynb)
- [part2_DPRS_MIL.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part2_DPRS_MIL.ipynb)
- [part2_Paired Attention-MIL.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part2_Paired%20Attention-MIL.ipynb)
- [part2_paired_MIL_v2.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part2_paired_MIL_v2.ipynb)
- [part3_3D_shell_base_radial_analysis.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part3_3D_shell_base_radial_analysis.ipynb)
- [part3_new_3D_shell_base_radial_analysis.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part3_new_3D_shell_base_radial_analysis.ipynb)
- [part3_radial_distribution_v2.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/part3_radial_distribution_v2.ipynb)
- [plots_for_attention_model.ipynb](../notebooks/analysis/Duhita/Fig1_classification/archive/plots_for_attention_model.ipynb)

### `notebooks/analysis/Duhita/Supple_Reinforcement`

- [conditioned_media_consensus_preprocessing_umap.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/conditioned_media_consensus_preprocessing_umap.ipynb)
- [conditioned_media_timepoint_signal_analysis.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/conditioned_media_timepoint_signal_analysis.ipynb)
- [final_conditioned_media_time_point_optimization.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/final_conditioned_media_time_point_optimization.ipynb)
- [final_time_point_HH_HC_CC_trajectory.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/final_time_point_HH_HC_CC_trajectory.ipynb)
- [time_op_all_features.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/time_op_all_features.ipynb)
- [time_op_all_features_validation_72h.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/time_op_all_features_validation_72h.ipynb)
- [time_point_op.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/time_point_op.ipynb)
- [time_point_optimization.ipynbDuhita.ipynb](../notebooks/analysis/Duhita/Supple_Reinforcement/time_point_optimization.ipynbDuhita.ipynb)

### `notebooks/analysis/Kapil`

- [Part1_basic_anal_inten_size.ipynb](../notebooks/analysis/Kapil/Part1_basic_anal_inten_size.ipynb)

### `src/data_anal`

- [test_on_epi.ipynb](../src/data_anal/test_on_epi.ipynb)

### `src/feature_extraction`

- [Training_VAE_and_Embedding.ipynb](../src/feature_extraction/Training_VAE_and_Embedding.ipynb)

## Retained from the previous GitHub revision

These notebooks were present on GitHub but absent at the same path in the PSI snapshot. They are retained to preserve prior work; prefer the PSI entry points above for the synchronized workflows.

- [notebooks/Fig1_epi_config.ipynb](../notebooks/Fig1_epi_config.ipynb)
- [notebooks/Fig1_subtype_config.ipynb](../notebooks/Fig1_subtype_config.ipynb)
- [notebooks/Fig5_1_config.ipynb](../notebooks/Fig5_1_config.ipynb)
- [notebooks/Fig5_2_conditioned_media_config.ipynb](../notebooks/Fig5_2_conditioned_media_config.ipynb)
- [notebooks/analysis/Duhita/SimCLRModel.ipynb](../notebooks/analysis/Duhita/SimCLRModel.ipynb)
- [notebooks/analysis/Duhita/part1_nmco_only_lightgbm_distributional_LOPO.ipynb](../notebooks/analysis/Duhita/part1_nmco_only_lightgbm_distributional_LOPO.ipynb)
- [notebooks/analysis/Duhita/part3_3D_shell_base_radial_analysis.ipynb](../notebooks/analysis/Duhita/part3_3D_shell_base_radial_analysis.ipynb)
- [notebooks/analysis/Duhita/part3_radial_distribution_v2.ipynb](../notebooks/analysis/Duhita/part3_radial_distribution_v2.ipynb)
- [notebooks/analysis/fig1_2_epi.ipynb](../notebooks/analysis/fig1_2_epi.ipynb)
- [notebooks/config.ipynb](../notebooks/config.ipynb)
