31 decoders with at least 5 shuffled-label draws.

| metric | real beats its own shuffled mean | real beats another decoder's shuffled mean |
|---|---|---|
| mean Chamfer | 97% | 92.0% |
| best-of-5 Chamfer | 97% | 91.2% |
| F-score @0.02 | 100% | 95.5% |
| rank of own object | 100% | 100.0% |
| across-category 2AFC | 100% | 100.0% |
| within-category 2AFC | 100% | 100.0% |

| decoder | Chamfer real | Chamfer shuffled | own-object rank real | rank shuffled |
|---|---|---|---|---|
| lf3t/genfilm/_cf_lft | 0.0640 | 0.1100 | 39.2 | 71.9 |
| lf3t/_cf_lft | 0.0651 | 0.1032 | 40.2 | 73.3 |
| lf3t/seed1/bench_clip_pn_concat_s1/_cf_lft | 0.0652 | 0.1018 | 41.3 | 73.2 |
| geodrop/_cf_gd_eeg | 0.0669 | 0.1192 | 38.0 | 72.4 |
| lf3/_cf_lf | 0.0672 | 0.1019 | 44.0 | 72.1 |
| lfbankt/_cf_lfbt | 0.0674 | 0.1025 | 43.9 | 72.0 |
| lf3t/seed1/bench_clip_pn_film_s1/_cf_lft | 0.0685 | 0.1101 | 40.5 | 72.8 |
| ocular_exp/_cf_oc_all | 0.0691 | 0.1094 | 43.9 | 72.3 |
| lf3/genfilm/_cf_lf | 0.0691 | 0.1091 | 43.9 | 72.1 |
| wgrand/_cf_wg | 0.0696 | 0.1035 | 48.0 | 72.2 |
| probe/all12/gen12/_cf_c12_stat_grand_none | 0.0702 | 0.0770 | 60.9 | 72.7 |
| lf3t/cfgfilm/_cf_lft_g1 | 0.0706 | 0.1226 | 38.4 | 72.5 |
| geodiff/_cf_gd_eeg | 0.0708 | 0.1200 | 39.5 | 72.5 |
| ocular_ns_exp/_cf_oc_post_reg | 0.0715 | 0.1110 | 44.1 | 72.5 |
| lfbank/_cf_lf | 0.0726 | 0.1022 | 47.5 | 71.6 |
| probe/all12/gen12film/_cf_c12_stat_grand_none | 0.0727 | 0.0807 | 59.6 | 72.3 |
| probe/all12/gencon/_cf_con_seed0_none | 0.0728 | 0.0801 | 66.9 | 73.0 |
| zs/_cf_zs | 0.0740 | 0.1060 | 52.9 | 72.8 |
| lf3t/cfgw/_cf_lft_g1 | 0.0746 | 0.1211 | 39.1 | 72.7 |
| ocular_exp/_cf_oc_post_reg | 0.0762 | 0.1121 | 48.0 | 72.3 |
| ens12/genfilm/_cf_ens | 0.0781 | 0.1053 | 50.9 | 71.4 |
| ens12/_cf_ens | 0.0788 | 0.1008 | 55.5 | 72.8 |
| ens3/_cf_ens3 | 0.0795 | 0.1023 | 53.7 | 73.4 |
| nsub/_cf_ns12 | 0.0804 | 0.1018 | 55.3 | 72.9 |
| nsub/_cf_ns6 | 0.0807 | 0.1013 | 55.8 | 73.6 |
| post12/gen_bench_clip_pn_concat_s0/_cf_post_g265 | 0.0823 | 0.0852 | 55.8 | 72.2 |
| post12/gen_bench_clip_pn_film_s0/_cf_post_g265 | 0.0860 | 0.0909 | 53.3 | 71.6 |
| nsub/_cf_ns3 | 0.0897 | 0.1035 | 63.4 | 74.1 |
| conpred12x/_cf_conx | 0.0897 | 0.0968 | 65.8 | 72.7 |
| ns_cf_ns | 0.1114 | 0.1111 | 65.8 | 72.6 |
| nscfg/_cf_ns_g1 | 0.1207 | 0.1236 | 65.2 | 73.0 |

Spearman across decoders: Chamfer vs identity gain +0.74; Chamfer vs Chamfer gain +0.74; shuffled Chamfer vs real Chamfer -0.15.

Real decoders with a higher mean Chamfer than shuffled `probe/all12/gen12/eval_test_k5_s100_cf_c12_stat_grand_none.json` (0.0770, rank 72.7):

| real decoder | Chamfer | extra error vs shuffled | 95% CI over 72 categories | own-object rank |
|---|---|---|---|---|
| ens12/genfilm/eval_test_k5_s100_cf_ens | 0.0781 | +0.0011 | [-0.0100, +0.0116] | 50.9 |
| ens12/gen/eval_test_k5_s100_cf_ens | 0.0788 | +0.0018 | [-0.0101, +0.0130] | 55.5 |
| ens3/gen/eval_test_k5_s100_cf_ens3 | 0.0795 | +0.0025 | [-0.0109, +0.0144] | 53.7 |
| nsub/gen/eval_test_k5_s100_cf_ns12 | 0.0804 | +0.0033 | [-0.0075, +0.0140] | 55.3 |
| nsub/gen/eval_test_k5_s100_cf_ns6 | 0.0807 | +0.0036 | [-0.0076, +0.0150] | 55.8 |
| post12/gen_bench_clip_pn_concat_s0/eval_test_k5_s100_cf_post_g265 | 0.0823 | +0.0053 | [-0.0057, +0.0160] | 55.8 |
| post12/gen_bench_clip_pn_film_s0/eval_test_k5_s100_cf_post_g265 | 0.0860 | +0.0090 | [-0.0020, +0.0190] | 53.3 |
| nsub/gen/eval_test_k5_s100_cf_ns3 | 0.0897 | +0.0126 | [+0.0017, +0.0232] | 63.4 |
| conpred12x/gen/eval_test_k5_s100_cf_conx | 0.0897 | +0.0127 | [+0.0014, +0.0233] | 65.8 |
| nsgen/gen/eval_test_k5_s100_cf_ns | 0.1114 | +0.0343 | [+0.0206, +0.0488] | 65.8 |
| nsgen/cfg/eval_test_k5_s100_cf_ns_g1 | 0.1207 | +0.0437 | [+0.0312, +0.0570] | 65.2 |

Chance rank is 72.5 of 144. Skipped 37 files without a usable pair of score files.
