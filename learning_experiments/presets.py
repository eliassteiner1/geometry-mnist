"""Experiment number -> the settings of the logged run (network, feature set, hyperparameters, log name).

Keys are NN_MM = stageNN_verMM (stage 99 = common baselines). `python train.py 03_03` reruns stage03_ver03 as logged.
Settings a preset does not give take the value from DEFAULTS.
The first runs (#01_01 .. #03_01) used a cosine schedule; the presets use WSD, the default since then.
"""

DEFAULTS = dict(
    n_pts=128,
    noise=0.0,  # gaussian noise per coordinate during training (tube diameter 0.01)
    center=True,
    shuffle=False,  # random point order, also at test time
    epochs=30,
    lr=5e-4,
    batch_size=64,
    eval_batch_size=256,
    schedule="wsd",
    init=None,  # checkpoint to start from (the optimizer starts fresh)
    model_args={},  # keyword arguments of the network class
    feature_args={},  # keyword arguments of the feature set
)

# shared settings of a group of runs
EARLY_RUNS = dict(center=False, batch_size=128)  # stages 01 / 02: no centring, no noise, batch 128
LEARNED_PAIR = dict(model="LearnedPairTransformer", features="raw_pairs", epochs=60, noise=0.001)
DENSE_PAIRFORMER = dict(
    model="DensePairformer", features="dense_invariant", noise=0.001,
    eval_batch_size=32,  # 256 x 128^2 pair grids at once would swap
    model_args=dict(use_checkpoint=True),
)  # fmt: skip
KNN_REGIONS = dict(
    model="KnnRegionPairformer", features="knn_regions", noise=0.001, feature_args=dict(k=16, n_regions=32)
)
KNN_NAME = "stage03_ver03_knn_region_pairformer_n128_k16_r32"

PRESETS = {
    "01_01": dict(EARLY_RUNS, name="stage01_ver01_gaussmap_cnn_n128_w48", model="GaussMapCNN",
                  features="gauss_image", model_args=dict(width=48), epochs=15, lr=2e-3),
    "01_02": dict(EARLY_RUNS, name="stage01_ver02_gaussmap_pair_transformer_n128", model="GaussPairTransformer",
                  features="gauss_pairs", epochs=20),
    "02_01": dict(EARLY_RUNS, name="stage02_ver01_plain_transformer_n128", model="PlainTransformer",
                  features="angles_xyz", epochs=20),
    "02_01_nocoords": dict(EARLY_RUNS, name="stage02_ver01_plain_transformer_n128_nocoords", model="PlainTransformer",
                           features="angles", epochs=20),
    "02_02": dict(EARLY_RUNS, name="stage02_ver02_distance_row_transformer_n128", model="PlainTransformer",
                  features="distance_rows", model_args=dict(embed_norm=True), epochs=40),
    "03_01": dict(LEARNED_PAIR, name="stage03_ver01_learned_pair_transformer_n128"),
    "03_01_cont": dict(LEARNED_PAIR, name="stage03_ver01_learned_pair_transformer_n128_cont", epochs=80,
                       init="stage03_ver01_learned_pair_transformer_n128.pt"),
    "03_01_unordered": dict(LEARNED_PAIR, name="stage03_ver01_learned_pair_transformer_n128_unordered",
                            features="raw_pairs_unordered", shuffle=True, epochs=80),
    "03_02": dict(DENSE_PAIRFORMER, name="stage03_ver02_dense_pairformer_n128"),
    "03_02_meanmax": dict(DENSE_PAIRFORMER, name="stage03_ver02_dense_pairformer_n128_meanmax",
                          model_args=dict(use_checkpoint=True, pair_max_pool=True)),
    "03_03": dict(KNN_REGIONS, name=KNN_NAME),
    "03_03_raw": dict(KNN_REGIONS, name=f"{KNN_NAME}_raw", features="knn_regions_raw"),
    "03_03_notri": dict(KNN_REGIONS, name=f"{KNN_NAME}_notri", model_args=dict(coarse_mode="notri")),
    "03_03_tokens": dict(KNN_REGIONS, name=f"{KNN_NAME}_tokens", model_args=dict(coarse_mode="tokens")),
    "03_03_nocoarse": dict(KNN_REGIONS, name=f"{KNN_NAME}_nocoarse", model_args=dict(use_coarse=False)),
    "03_03_nocoarse_raw": dict(KNN_REGIONS, name=f"{KNN_NAME}_nocoarse_raw", features="knn_regions_raw",
                               model_args=dict(use_coarse=False)),
    "03_03_randedges": dict(KNN_REGIONS, name=f"{KNN_NAME}_randedges",
                            feature_args=dict(k=16, n_regions=32, random_edges=True)),
    "99_01": dict(name="stage99_ver01_pointnet2_n512", model="PointNet2", features="pointcloud", n_pts=512,
                  noise=0.0003, shuffle=True, lr=1e-3, batch_size=32, eval_batch_size=128),
}  # fmt: skip
