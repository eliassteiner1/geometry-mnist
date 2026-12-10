"""One folder per stage of the argument (see _EXPERIMENTS.md); NETWORKS maps a class name to the class.

Every network is built as Net(dims, **hparams), where dims = knotml_commons.features.feature_dims(feature_set, n_pts),
and is called as net(inputs) with the dict a feature set returns.
"""

from .stage01.gauss_pair_transformer import GaussPairTransformer
from .stage01.gaussmap_cnn import GaussMapCNN
from .stage02.plain_transformer import PlainTransformer
from .stage03.dense_pairformer import DensePairformer
from .stage03.knn_region_pairformer import KnnRegionPairformer
from .stage03.learned_pair_transformer import LearnedPairTransformer
from .stage04.pooled_pairformer import PooledPairformer
from .stage99.pointnet2 import PointNet2

NETWORKS = {
    m.__name__: m
    for m in [
        GaussMapCNN,
        GaussPairTransformer,
        PlainTransformer,
        LearnedPairTransformer,
        DensePairformer,
        KnnRegionPairformer,
        PooledPairformer,
        PointNet2,
    ]
}
