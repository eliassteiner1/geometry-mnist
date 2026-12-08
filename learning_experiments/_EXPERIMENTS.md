# Knot classification experiments

Status 2026-12-08. Numbers are copied from the logs in `results/`. `*.log` is gitignored, so
this file is the durable record.

**Task.** 10 amphichiral 10-crossing knots (033, 037, 043, 045, 079, 081, 088, 099, 109, 118). Each sample is a
closed chain of 1024 points (length 1) from the scrambling simulation. Most models use 128 points (every 8th point,
random offset in training). The split is by trajectory: 39,860 train / 10,140 test. Amphichiral = equal to its
mirror image, so mirroring is a free augmentation.

**Code.**
```
train.py         the one entry point for the networks: picks a preset or any network + feature set
presets.py       NN_MM -> the settings of the logged run stageNN_verMM (network, feature set, hyperparameters, log name)
networks/        one folder per stage, one file per network (a network can serve several versions):
                   stage01/ gaussmap_cnn, gauss_pair_transformer      stage02/ plain_transformer
                   stage03/ learned_pair_transformer, pairformer_blocks, dense_pairformer, knn_region_pairformer
                   stage99/ pointnet2
knotml_commons/  shared code: data.py (loading, split, augmentation, input pipeline), features.py (all feature
                 sets), layers.py, training.py (train loop, logger, invariance check), invariants.py (Alexander)
checks/          standalone sanity checks and analyses (non-neural references, dataset, error analysis)
results/         logs + checkpoints stageNN_verMM_<name>_<settings>.log/.pt; checks/ holds the check logs
```
- `python train.py 03_03` reruns stage03_ver03 as logged; `python train.py --list` shows presets, models, feature sets.
- Ablations: `--features <set>`, `--set key=value` (model, feature or run setting), `--epochs`, `--lr`, ...
- `--eval <ckpt>` evaluates a checkpoint, `--check` runs the invariance check (fp64, random weights).
- Every old checkpoint reproduces its logged final test loss through the new code (to 4 decimals).
- Names: stageNN = the step of the argument, verMM = a network / input variant within it. Stage 99 = common
  baselines from the literature, always last. The text writes #NN_MM for stageNN_verMM.

---

## 1. Stages

| Stage | Theme | Key result |
|---|---|---|
| (checks) | precomputed invariants, nothing learned: sanity check and ceiling | Alexander polynomial 98.5% = realistic ceiling; writhe/ACN ≤ 20% |
| **stage01** | strong handcrafted features (Gauss map) + a learnable model: the dataset *can* be learned | 98.5% (CNN), 98.0% (as attention bias) |
| **stage02** | away from handcrafted features: plain transformers over chain order. Attention is the bottleneck | 18.9% plain, 55.8% distance rows |
| **stage03** | learning per-pair things: learned pair bias → persistent pair states + triangle updates | 84.2% → dense: chance → **kNN + regions: 99.4%** |
| **stage99** | common baselines; so far: drop the chain order (unordered points), the long-term direction | everything at chance so far, ≤ 58% with along-chain distance given |

## 2. Models

Order = what the model knows about chain order. All inputs are at 128 points unless noted.

| # | Network / feature set | Order | Input features | Params | Ep | Best test |
|---|---|---|---|---|---|---|
| 01_01 | `GaussMapCNN` / `gauss_image` | full | [4, n, n] image: Gauss term g_ij of every segment pair + 3 distance encodings; 2D CNN, circular padding | 4.36M | 15 | **98.51%** |
| 01_02 | `GaussPairTransformer` / `gauss_pairs` | RoPE | tokens: bend/dihedral angles at 3 scales (9); pairs: #01_01's 4 channels as attention bias + value term | 2.75M | 20 | **98.04%** |
| 02_01 | `PlainTransformer` / `angles_xyz` | RoPE | tokens: angles (9) + normalised xyz (3), rotation-augmented; no pairs | 2.71M | 20 | 18.9% |
| 02_02 | `PlainTransformer` / `distance_rows` | RoPE | token i = distances to all other points, ordered by chain offset, 3 exp scales (381); no pairs | 2.78M | 40 | 55.8% |
| 03_01 | `LearnedPairTransformer` / `raw_pairs` | offset sin/cos | tokens: xyz + 2 segment vectors (9); pairs: relative vector, length, 8 RBF, cyclic offset (20) | 1.10M | 140 | **84.2%** (train 100%) |
| 03_02 | `DensePairformer` / `dense_invariant` | offset sin/cos | tokens (5): segment lengths, bend cos, torsion cos/sin; all 128² pairs (21): distance, 8 RBF, 3 angle cosines, **triple product**, offset | 1.52M | – | chance |
| 03_03 | `KnnRegionPairformer` / `knn_regions` | offset + regions | #03_02's 21 pair features on k = 16 kNN edges and 32 region centres (`knn_regions_raw`: #03_01's raw features) | 2.50M | 30 | **99.39%** |
| 99_01 | `PointNet2` / `pointcloud` | none | 512 shuffled xyz | 1.46M | 30 | 10.5% (chance) |

**Gauss term** (the crossing quantity #01 hands over): g_ij = (r_ij · (t_i × t_j)) / |r_ij|³
- r_ij = x_j − x_i: vector from segment i to segment j; t_i, t_j: directions of the two segments
- r_ij · (t_i × t_j): the **triple product**; its sign is the crossing sign (which strand is on top)
- |r_ij|³: distance cubed, so close pairs dominate

Summed over all pairs, g_ij gives the writhe. The n×n map contains the crossings *and* where along the chain they
happen (≈ the Gauss code).

**#03_01 layer** (the first model to learn from raw geometry):

  e_ij = MLP( LN( A·h_i + B·h_j + C·geom_ij ) ),  a_ij = softmax_j( Linear(e_ij) ),  out_i = Σ_j a_ij (V·h_j + W·e_ij)

- h_i, h_j: token states; geom_ij: raw pair inputs; A, B, C, V, W: learned linear maps; LN: layer norm
- e_ij: learned pair feature, recomputed from scratch each layer; a_ij: attention weight from the pair feature alone

The nonlinear computation happens per pair, *before* the weighted average. Plain attention only gets one scalar
per pair.

**#03_01 run history:** 40.9% after 60 epochs, then continued from the checkpoint to 84.2% at 140 epochs.
Preset `03_01_unordered` (xyz, pairs = relative vector + distance only, points shuffled): chance after 80 epochs.

**#03_02 runs** (all stopped at chance): bs 16 / lr 3e-4 (ep 12, ~700 s/epoch); bs 64 / lr 5e-4 with
checkpointing (ep 12); `03_02_meanmax` readout (ep 7). Only the meanmax log is kept.

### #03_03: kNN region Pairformer

1. **Fine level** (3 layers): graph network on the 3D kNN graph (k = 16), point states h_i, **persistent** edge
   states e_ij:
   - e_ij ← e_ij + MLP(e_ij + A·h_i + B·h_j)
   - a_ij = softmax over the 16 neighbours of Linear(e_ij)
   - h_i ← h_i + Out(Σ_j a_ij (V·h_j + W·e_ij)), then a feed-forward block
   - (A, B, V, W, Out: learned linear maps; ← = residual update)
2. **Pooling:** chain cut into R = 32 regions of 4 consecutive points (uses chain order). Region token = mean of
   point states. Region pair z_AB = sum of edge states between A and B + edge count + region-centre geometry.
3. **Coarse level:** 6 Pairformer blocks (#03_02's) on 32 tokens and the 32×32 pair grid.
4. **Readout:** mean of the tokens, mean + max over the pair grid.

| Preset | What changed | Params | Ep 10 | Best test |
|---|---|---|---|---|
| `03_03` | – | 2.50M | 98.3% | **99.39%** |
| `03_03_raw` | #03_01's raw inputs: no triple product, no angles | 2.50M | 74.9% | **98.81%** |
| `03_03_notri` | coarse blocks without triangle multiplications | 2.20M | 48.7% | 96.77% |
| `03_03_tokens` | no pair grid: edge states averaged into region tokens, plain transformer | 1.91M | 30.3% | 59.45% (rising) |
| `03_03_nocoarse` | read out right after the fine level | 0.59M | 29.7% | 45.12% |
| `03_03_nocoarse_raw` | same, raw inputs | 0.59M | – | 31.6% at ep 9 (interrupted) |
| `03_03_nocoarse_raw --set n_fine_layers=8` | 8 local layers | 1.50M | – | 19.7% at ep 3 (interrupted) |
| `03_03_randedges` | 16 random partners instead of the nearest | 2.50M | 10.0% | chance at ep 12, stopped |

- Remaining errors: 081 → 043 and 088 → 045, the classes with the most topology changes.
- At 99.4%, #03_03 is above the Alexander ceiling. Presumably it recognises the *original* class of a
  topology-changed sample (not verified).

## 3. Checks (`checks/`, logs in `results/checks/`)

| File | Finding |
|---|---|
| `alexander.py` | Exact Alexander polynomial from a 2D projection vs the class's base polynomial (lookup, no training): **98.53%**, at 1024 and at 128 points. The realistic ceiling: ~1.5% of samples changed topology. Our implementation agrees exactly with topoly on all 10 base knots and 195 scrambled samples (topoly not kept: slower, minutes on some tangled chains). |
| `writhe_acn.py` | Writhe, ACN, Rg, ACN split by along-chain distance → logistic regression / small MLP: ≤ 20%. |
| `save_index_drift.py` | Accuracy drops along the trajectory because the leftover resemblance to the sample's base knot fades (+0.06 → 0); difficulty (ACN, writhe, Rg) stays flat. A longer burn-in would remove it. |
| `chain_recoverability.py` | At 128 pts the 2 nearest spatial neighbours are the 2 chain neighbours for 100% of points (99.8% of chains fully recoverable). The unordered task is solvable in principle. |
| `gaussmap_cnn_errors.py` | Of #01_01's 153 test errors, 74 are samples whose topology changed (wrong Alexander polynomial). Only 79 (0.78%) are genuine mistakes. |

## 4. Dead ends (code and logs deleted)

Tried without chain order; none got close to #03_03:
- **GATr** (geometric algebra transformer): chance. With a #03_01-style pair MLP: chance with adjacency only,
  57.9% once given the along-chain distance.
- **Focus points:** #03_03 with the chain regions replaced by 27 points the model moves itself. ≤ 53% for every
  start (grid, FPS, random, PCA, chain), with partial collapse of the points.
- **DGCNN:** written, never run.

## 5. What we learned

1. **The information is there; it is a learning problem.** Given the crossing information (stage 01), models reach the
   Alexander ceiling. Without it, most sit at chance.
2. **Plain dot-product attention is a bottleneck** (stage 02). Models that compute a nonlinear feature *per pair*
   before aggregating learn (#03_01, #03_03, GATr + pair MLP). Plain attention barely does (#02_01).
3. **Pair selection is essential.** kNN partners work. Random partners and the dense all-pairs grid (#03_02) stay
   at chance.
4. **A persistent pair state at the global stage is the key.** Tokens only: 59%. Pair grid without triangles: 97%.
   Triangles: 99.4%, with much faster learning.
5. **Handcrafted features are only a speed-up** once kNN picks the pairs: raw inputs reach 98.8% vs 99.4%.
6. **Fairness caveat:** #03_03 gets three hints #03_01 didn't: kNN selection, persistent edges, and regions built
   from chain order.
7. **Unordered input: the along-chain distance is the missing piece.** Every unordered model stays at chance, even
   with adjacency given. With the along-chain distance given: 58%.
8. **Learning curves are staircases:** long plateaus at chance, then an abrupt escape. Short runs underestimate
   models.
9. **Confusion groups** recur across models: {033, 045, 088}, {037, 043}, {079, 081}, {099, 109, 118}.

## 6. Open questions

- Does the region pair grid need updates, or does it only need to survive to the readout? (Pooled grid with no
  updates, read out next to the token transformer.)
- Persistent vs recomputed edge states in #03_03 (`--no-edge-state`, not implemented).
- Learned pair selection instead of kNN. Hard top-k gives no gradient to the score.
- Removing chain order from #03_03 (the actual goal): spatial clusters as regions + a learned or recovered
  along-chain distance.
- Alexander check on #03_03's errors (as `checks/gaussmap_cnn_errors.py`).
- Data: a longer burn-in; drop topology-changed samples (~1.5%) at generation time.

## 7. Practical notes

- **Training:** `knotml_commons.training.train_classifier` runs AdamW (weight decay 0.05) with bf16 autocast and a WSD
  schedule. The first runs of #01_01, #01_02, #02_01, #02_02 and #03_01 used cosine.
- **Leakage check:** every log reports accuracy by save index. Early saves are a few points easier for every model
  (`checks/save_index_drift.py`).
- **Auto-stop:** an ablation still at ≤ 11% at epoch 12 is killed.
- **Pair models are memory-bandwidth bound.** One 128² × 32 grid at batch 64 is 33M values per tensor.
  - Use `eval_batch_size=32` for dense grids.
  - `nn.RMSNorm` is about 2× faster than LayerNorm on pair tensors.
- **Hardware:** no `torch.compile` on native Windows. The GPU has 12 GB; two #03_03 runs fit side by side.
