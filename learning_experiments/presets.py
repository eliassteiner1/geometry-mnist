"""Experiment number -> the settings of the logged run (network, feature set, hyperparameters, log name).

Keys are NN_MM = stageNN_verMM (stage 99 = common baselines). `python train.py 03_03` reruns stage03_ver03 as logged.
Settings a preset does not give take the value from DEFAULTS.
The first runs (#01_01 .. #03_01) used a cosine schedule; the logged presets use WSD (pinned here as LOGGED_WSD).
New exploration runs default to a constant lr: train until the curve flattens, then branch a short cooldown
(--init <checkpoint> --schedule decay), see train.py.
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
    schedule="constant",
    checkpoint_every=10,  # extra snapshot <name>_epNNN.pt every this many epochs (0 = only the latest)
    init=None,  # checkpoint to start from (the optimizer starts fresh)
    model_args={},  # keyword arguments of the network class
    feature_args={},  # keyword arguments of the feature set
)

# shared settings of a group of runs
LOGGED_WSD = dict(schedule="wsd")  # every preset logged before the switch to constant
EARLY_RUNS = dict(LOGGED_WSD, center=False, batch_size=128)  # stages 01 / 02: no centring, no noise, batch 128
LEARNED_PAIR = dict(LOGGED_WSD, model="LearnedPairTransformer", features="raw_pairs", epochs=60, noise=0.001)
DENSE_PAIRFORMER = dict(
    LOGGED_WSD, model="DensePairformer", features="dense_invariant", noise=0.001,
    eval_batch_size=32,  # 256 x 128^2 pair grids at once would swap
    model_args=dict(use_checkpoint=True),
)  # fmt: skip
KNN_REGIONS = dict(
    LOGGED_WSD, model="KnnRegionPairformer", features="knn_regions", noise=0.001, feature_args=dict(k=16, n_regions=32)
)
KNN_NAME = "stage03_ver03_knn_region_pairformer_n128_k16_r32"
# stage 04: #03_03 on the canonical inputs (rung A: all features) with a general pooling, one version per pooling
POOLED = dict(LOGGED_WSD, model="PooledPairformer", features="canonical", noise=0.001, feature_args=dict(k=16))
POOLED_NAME = "pooled_pairformer_n128_k16_r32_rungA"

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
    "04_01": dict(POOLED, name=f"stage04_ver01_geodesic_fps_{POOLED_NAME}", model_args=dict(pooling="geodesic_fps")),
    "04_02": dict(POOLED, name=f"stage04_ver02_euclidean_fps_{POOLED_NAME}",
                  model_args=dict(pooling="euclidean_fps")),
    "04_03": dict(POOLED, name=f"stage04_ver03_seeded_soft_{POOLED_NAME}", model_args=dict(pooling="seeded_soft")),
    "04_03_bounded": dict(POOLED, name=f"stage04_ver03_seeded_soft_bounded_{POOLED_NAME}",
                          model_args=dict(pooling="seeded_soft", score_max=2.0, learn_sigma=False)),
    "04_01_rungB": dict(POOLED, name=f"stage04_ver01_geodesic_fps_{POOLED_NAME[:-1]}B",
                        model_args=dict(pooling="geodesic_fps"),
                        feature_args=dict(k=16, triple=False)),
    "04_01_rungC": dict(POOLED, name=f"stage04_ver01_geodesic_fps_{POOLED_NAME[:-1]}C",
                        model_args=dict(pooling="geodesic_fps"),
                        feature_args=dict(k=16, tangents=False)),
    "04_04": dict(POOLED, name=f"stage04_ver04_graph_soft_{POOLED_NAME}", schedule="constant", epochs=40,
                  model_args=dict(pooling="graph_soft")),
    "04_04_rungC": dict(POOLED, name=f"stage04_ver04_graph_soft_{POOLED_NAME[:-1]}C", schedule="constant",
                        epochs=50, model_args=dict(pooling="graph_soft"), feature_args=dict(k=16, tangents=False)),
    "04_05": dict(POOLED, name=f"stage04_ver05_graph_soft_capped_{POOLED_NAME}", schedule="constant", epochs=40,
                  model_args=dict(pooling="graph_soft", balance=1.0, balance_cap=2.5)),
    "04_06": dict(POOLED, name=f"stage04_ver06_graph_soft_sinkhorn_{POOLED_NAME}", schedule="constant", epochs=40,
                  model_args=dict(pooling="graph_soft", balance=0.5)),
    "04_06_rho01": dict(POOLED, name=f"stage04_ver06_graph_soft_sinkhorn_rho01_{POOLED_NAME}", schedule="constant",
                        epochs=40, model_args=dict(pooling="graph_soft", balance=0.1)),
    "04_07": dict(POOLED, name=f"stage04_ver07_graph_soft_roadmin_{POOLED_NAME}", schedule="constant", epochs=40,
                  model_args=dict(pooling="graph_soft", road_min=0.8)),
    "04_08": dict(POOLED, name=f"stage04_ver08_graph_soft_pathtemp_{POOLED_NAME}", schedule="constant", epochs=40,
                  model_args=dict(pooling="graph_soft", path_temp=0.3)),
    "04_08_rungC": dict(POOLED, name=f"stage04_ver08_graph_soft_pathtemp_{POOLED_NAME[:-1]}C", schedule="constant",
                        epochs=50, model_args=dict(pooling="graph_soft", path_temp=0.3),
                        feature_args=dict(k=16, tangents=False)),
    "99_01": dict(LOGGED_WSD, name="stage99_ver01_pointnet2_n512", model="PointNet2", features="pointcloud", n_pts=512,
                  noise=0.0003, shuffle=True, lr=1e-3, batch_size=32, eval_batch_size=128),
}  # fmt: skip
