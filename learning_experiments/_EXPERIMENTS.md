# Knot classification experiments

Status 2026-12-10. Numbers are copied from the logs in `results/`. `*.log` is gitignored, so this file is the
durable record.

## Intro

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
                   stage04/ pooled_pairformer (self-contained)        stage99/ pointnet2
knotml_commons/  shared code: data.py (loading, split, augmentation, input pipeline), features.py (all feature
                 sets), layers.py, training.py (train loop, logger, invariance check), invariants.py (Alexander)
checks/          standalone sanity checks and analyses (non-neural references, dataset, error analysis)
results/         logs + checkpoints stageNN_verMM_<name>_<settings>.log/.pt; checks/ holds the check logs
```
- `python train.py 03_03` reruns stage03_ver03 as logged; `python train.py --list` shows presets, models, feature sets.
- Ablations: `--features <set>`, `--set key=value` (model, feature or run setting), `--epochs`, `--lr`, ...
- Continue / branch a run: `--init <ckpt>.pt` (loads the optimizer state too) + `--schedule`, `--epochs`, `--tag`.
- **One log per run** in `results/`, named after the preset (`stageNN_verMM_<name>.log`). Continuations and cooldowns
  write their own log (`…_scheduleconstant_cont.log`, `…_scheduledecay_cooldown.log`); once a run is finished they are
  appended to the run's log, each segment headed by a `#### CONTINUATION / COOLDOWN of the run above …` line with
  the overall epoch range (epoch numbers restart at 1 in each segment).
- **One checkpoint per run**, named like its log: the final model (after the cooldown, if any). Intermediate
  `_epNNN.pt` snapshots are deleted once a run is finished. Exception: `…ver08_…_rungA_before_cooldown.pt`, the
  constant-lr state for a longer γ run (see open questions).
- Ablations of a preset add a suffix (`_raw`, `_rungC`, `_unordered`, ...).
- `--eval <ckpt>` evaluates a checkpoint, `--check` runs the invariance check (fp64, random weights).
- Names: stageNN = the step of the argument, verMM = a network / input variant within it. Stage 99 = common
  baselines from the literature, always last. The text writes #NN_MM for stageNN_verMM.

---

## Stages

| Stage | Theme | Key result |
|---|---|---|
| (checks) | precomputed invariants, nothing learned: sanity check and ceiling | Alexander polynomial 98.5% = realistic ceiling; writhe/ACN ≤ 20% |
| **stage01** | strong handcrafted features (Gauss map) + a learnable model: the dataset *can* be learned | 98.5% (CNN), 98.0% (as attention bias) |
| **stage02** | away from handcrafted features: plain transformers over chain order. Attention is the bottleneck | 18.9% plain, 55.8% distance rows |
| **stage03** | learning per-pair things: learned pair bias → persistent pair states + triangle updates | 84.2% → dense: chance → **kNN + regions: 99.4%** |
| **stage04** | #03_03 refined: geometry only on edges, regions replaced by spatial clusters, learned pooling | fixed clusters 98.4%; **learned clusters 98.1%**, 97.7% with distances only |
| **stage99** | common baselines; so far: unordered points | chance |

---

### Stage 01: handcrafted crossing features

| # | Network / feature set | Order | Input features | Params | Ep | Best test |
|---|---|---|---|---|---|---|
| 01_01 | `GaussMapCNN` / `gauss_image` | full | [4, n, n] image: Gauss term g_ij of every segment pair + 3 distance encodings; 2D CNN, circular padding | 4.36M | 15 | **98.51%** |
| 01_02 | `GaussPairTransformer` / `gauss_pairs` | RoPE | tokens: bend/dihedral angles at 3 scales (9); pairs: #01_01's 4 channels as attention bias + value term | 2.75M | 20 | **98.04%** |

**Gauss term** (the crossing quantity both models get): g_ij = (r_ij · (t_i × t_j)) / |r_ij|³
- r_ij = x_j − x_i: vector from segment i to segment j; t_i, t_j: directions of the two segments
- r_ij · (t_i × t_j): the **triple product**; its sign is the crossing sign (which strand is on top)
- |r_ij|³: distance cubed, so close pairs dominate

Summed over all pairs, g_ij gives the writhe. The n×n map contains the crossings *and* where along the chain they
happen (≈ the Gauss code).

**Summary:** with the crossing information handed over, both a CNN and a transformer reach the Alexander ceiling.

### Stage 02: plain transformers

| # | Network / feature set | Order | Input features | Params | Ep | Best test |
|---|---|---|---|---|---|---|
| 02_01 | `PlainTransformer` / `angles_xyz` | RoPE | tokens: angles (9) + normalised xyz (3), rotation-augmented; no pairs | 2.71M | 20 | 18.9% |
| 02_02 | `PlainTransformer` / `distance_rows` | RoPE | token i = distances to all other points, ordered by chain offset, 3 exp scales (381); no pairs | 2.78M | 40 | 55.8% |

**Summary:** one dot product per pair is too little. Even with every distance in the token, 55.8%.

### Stage 03: learned pair features

| # | Network / feature set | Order | Input features | Params | Ep | Best test |
|---|---|---|---|---|---|---|
| 03_01 | `LearnedPairTransformer` / `raw_pairs` | offset sin/cos | tokens: xyz + 2 segment vectors (9); pairs: relative vector, length, 8 RBF, cyclic offset (20) | 1.10M | 140 | **84.2%** (train 100%) |
| 03_02 | `DensePairformer` / `dense_invariant` | offset sin/cos | tokens (5): segment lengths, bend cos, torsion cos/sin; all 128² pairs (21): distance, 8 RBF, 3 angle cosines, **triple product**, offset | 1.52M | – | chance |
| 03_03 | `KnnRegionPairformer` / `knn_regions` | offset + regions | #03_02's 21 pair features on k = 16 kNN edges and 32 region centres | 2.50M | 30 | **99.39%** |

**#03_01 layer** (the first model to learn from raw geometry):

  e_ij = MLP( LN( A·h_i + B·h_j + C·geom_ij ) ),  a_ij = softmax_j( Linear(e_ij) ),  out_i = Σ_j a_ij (V·h_j + W·e_ij)

- h_i, h_j: token states; geom_ij: raw pair inputs; A, B, C, V, W: learned linear maps; LN: layer norm
- e_ij: learned pair feature, recomputed from scratch each layer; a_ij: attention weight from the pair feature alone

The nonlinear computation happens per pair, *before* the weighted average.

| Run | Result |
|---|---|
| #03_01 | 40.9% after 60 epochs, continued from the checkpoint to 84.2% at 140 |
| #03_01 `_unordered` (xyz, relative vector + distance, shuffled points) | chance after 80 epochs |
| #03_02 (bs 16 / lr 3e-4, bs 64 / lr 5e-4, meanmax readout) | all at chance by epoch 7–12, stopped |

**#03_03: kNN region Pairformer**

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

| Ablation | What changed | Params | Ep 10 | Best test |
|---|---|---|---|---|
| `03_03` | – | 2.50M | 98.3% | **99.39%** |
| `03_03_raw` | #03_01's raw inputs: no triple product, no angles | 2.50M | 74.9% | **98.81%** |
| `03_03_notri` | coarse blocks without triangle multiplications | 2.20M | 48.7% | 96.77% |
| `03_03_tokens` | no pair grid: edge states averaged into region tokens, plain transformer | 1.91M | 30.3% | 59.45% (rising) |
| `03_03_nocoarse` | read out right after the fine level (raw inputs / 8 layers: also low, interrupted) | 0.59M | 29.7% | 45.12% |
| `03_03_randedges` | 16 random partners instead of the nearest | 2.50M | 10.0% | chance at ep 12, stopped |
| focus points (deleted) | regions replaced by 27 points the model moves itself | – | – | ≤ 53% for every start, partial collapse |

**Errors by topology** (`checks/topology_of_errors.py`): of #03_03's 62 test errors, 54 are samples whose topology
changed; only **8 are genuine mistakes** (0.08%). It labels 108 of the 162 changed samples with their *original*
class, but these come from only 7 crossing events (nearly unanimous per event), too few to generalise.

**Summary:** per-pair computation + kNN partner selection + a persistent pair grid with triangle updates. Each piece is
needed; handcrafted features only speed learning up.

### Stage 04: refining #03_03, spatial clusters instead of chain regions

**Network** `PooledPairformer` (`networks/stage04/pooled_pairformer.py`, self-contained):
1. **Fine level:** as #03_03, but the point tokens start as *one* learned vector. All geometry comes in on the edges.
2. **Pooling** into R = 32 clusters through an assignment S (S_iA = how much point i belongs to cluster A):
   - cluster token s_A = Σ_i S_iA h_i / Σ_i S_iA
   - cluster pair z_AB = Σ over edges i→j of S_iA S_jB Linear(e_ij), plus centroid and mean-geodesic distances
3. **Coarse level:** 6 Pairformer blocks on the 32 cluster tokens and the 32×32 pair grid (no positional encoding).

**Feature set `canonical`** (on the k = 16 kNN edges, rotation invariant), with three rungs:

| Rung | Edge features | Values |
|---|---|---|
| A | log-RBF of d (3D distance) and δ (along-chain distance), 3 oriented tangent cosines, triple product | 36 |
| B | A without the triple product | 35 |
| C | d and δ only | 32 |

Every stage04 model still gets δ on its edges, i.e. chain order. Only the *clustering* is varied.

**Poolings** (how S is made):

| Pooling | How | Uses chain order to cluster |
|---|---|---|
| `geodesic_fps` | farthest point sampling (FPS) by δ, every point to its nearest centre | yes |
| `euclidean_fps` | the same by 3D distance d | no |
| `seeded_soft` | Euclidean FPS centres, learned soft score on top of a distance prior | no |
| `graph_soft` | Euclidean FPS centres, membership spreads along kNN edges ("roads") with learned lengths | no |

**`graph_soft`** in formulas:

  ℓ_ij = softplus(Linear(e_ij)),   L⁰_iA = 0 if i is centre A else −∞,
  L^{t+1}_iA = γ · logsumexp over j ∈ {i} ∪ kNN(i) of ((L^t_jA − ℓ_ij / τ) / γ),   S_iA = softmax_A(L^8_iA)

- ℓ_ij: learned road length of edge i→j (starts at 1 everywhere: "nearest centre in graph hops")
- L_iA: soft (negative) length of the cheapest road path from centre A to point i, after t hops
- τ = 0.2: cost per unit of road length; γ (path temperature, default 1): how much many parallel routes count
  (γ → 0: only the cheapest route)

Membership only travels along roads, so the model can cut a cluster at a strand boundary by making roads across it
long. Learned outcome: roads along a strand ~0.3–0.9, across strands ~2–3.7, i.e. it learns the chain from δ.

**Results** (exploration runs: constant lr 5e-4, then a 4-epoch lr-decay cooldown branch; fixed poolings: 30-epoch WSD):

| What | Rung | Epochs | Best test | Notes |
|---|---|---|---|---|
| **geodesic_fps** (#04_01) | A | 30 | **98.38%** | |
| | B | 30 | **98.45%** | triple product not needed |
| | C | 30 | 97.20% | plateau to ep ~16 |
| euclidean_fps (#04_02) | A | 60 | 55.8% (rising) | 54% of clusters straddle two strands |
| seeded_soft (#04_03) | A | 15 / 30 | 18% / 39.5% | free score: collapse to ~18 used clusters; bounded score: no effect; logs + checkpoints deleted |
| **graph_soft** (#04_04) | A | 40 + 4 | **98.09%** | strand rule learned ep 26–29 |
| | C | 70 + 4 | **97.69%** | |
| graph_soft + size limits (#04_05, #04_06) | A | 40 | 81.6% (cap) / 65.6% (Sinkhorn ρ = 0.5) | ρ = 0.1 stopped at ep 20; logs + checkpoints deleted |
| graph_soft + road floor 0.8 (#04_07) | A | 40 | 47.4% | logs + checkpoints deleted |
| graph_soft + γ = 0.3 (#04_08) | A | 40 + 4 | 93.96% | cooldown while still climbing; train/test 97.2 / 94.0 |
| | C | 50 + 4 | **97.70%** | blur phase gone: same result 20 epochs sooner |

lr check on #04_01: 1e-3 slower (96.4% at ep 28), 2e-3 stays at chance. 5e-4 kept.

**graph_soft diagnostics** (logged per epoch, `pool:` line): straddling (share of clusters with points > 0.1 apart
along the chain), clusters per point (exp of the row entropy of S), soft size max, road lengths same / other strand.

**What happens in training (graph_soft):**
1. Epochs ~10–30: roads shrink uniformly and **blur**: a point spreads over ~20 of 32 clusters. It starts once
   ℓ/τ ≈ ln(branching ≈ 16), i.e. roads ≈ 0.55. Accuracy sits at ~20%.
2. The model then separates same-strand from other-strand roads, straddling drops to ~0%, accuracy takes off.

| Fix tried against the blur | Effect | Verdict |
|---|---|---|
| size limits: cap above 2.5·n/R, unbalanced Sinkhorn | sizes stay balanced but points still blur; two-sided balancing flips near ties at the start (straddling 41% → 70%) | wrong lever: the problem is spread, not size |
| lower bound 0.8 on roads | no blur, but forbids the short same-strand roads the solution needs | much slower |
| path temperature γ = 0.3 | halves the blur (≤ 8.5 vs ~20 clusters per point), strand rule earlier | helps when the blur phase is the bottleneck (rung C); with rung A slightly blurrier at the end |

**Summary:**
- Clustering by chain order (geodesic FPS) is as good as #03_03's regions. Clustering by 3D distance alone fails
  (straddling clusters).
- Learned road pooling recovers the chain-aware clustering on its own and matches geodesic FPS (98.1% vs 98.4%;
  rung C: 97.7% vs 97.2%), at the cost of a ~20-epoch blur phase.
- Tangents and triple product mainly speed learning up: rung C costs < 1.2 points.
- Constraints on cluster size or road length hurt. Only γ helped, and only with few features.

### Stage 99: baselines

| # | Network / feature set | Order | Input features | Params | Ep | Best test |
|---|---|---|---|---|---|---|
| 99_01 | `PointNet2` / `pointcloud` | none | 512 shuffled xyz | 1.46M | 30 | 10.5% (chance) |

---

## Checks (`checks/`, logs in `results/checks/`)

| File | Finding |
|---|---|
| `alexander.py` | Exact Alexander polynomial from a 2D projection vs the class's base polynomial (lookup, no training): **98.53%**, at 1024 and at 128 points. The realistic ceiling: ~1.5% of samples changed topology. Agrees exactly with topoly on all 10 base knots and 195 scrambled samples. |
| `writhe_acn.py` | Writhe, ACN, Rg, ACN split by along-chain distance → logistic regression / small MLP: ≤ 20%. |
| `save_index_drift.py` | Accuracy drops along the trajectory because the leftover resemblance to the base knot fades (+0.06 → 0); difficulty (ACN, writhe, Rg) stays flat. A longer burn-in would remove it. |
| `chain_recoverability.py` | At 128 pts the 2 nearest spatial neighbours are the 2 chain neighbours for 100% of points (99.8% of chains fully recoverable). The unordered task is solvable in principle. |
| `topology_of_errors.py PRESET` | Splits a checkpoint's test errors into topology-changed samples (162 in the test set, cached in `results/checks/test_set_alexander.npz`) and genuine mistakes. #01_01: 153 errors, 79 genuine (0.78%). #03_03: 62 errors, 8 genuine (0.08%). |

## What we've learned

1. **The information is there; it is a learning problem.** Given the crossing information (stage 01), models reach the
   Alexander ceiling.
2. **Plain dot-product attention is a bottleneck** (stage 02). Models that compute a nonlinear feature *per pair*
   before aggregating learn.
3. **Pair selection is essential.** kNN partners work; random partners and the dense all-pairs grid stay at chance.
4. **A persistent pair state at the global stage is the key.** Tokens only: 59%. Pair grid without triangles: 97%.
   Triangles: 99.4%, with much faster learning.
5. **Handcrafted features are only a speed-up** once kNN picks the pairs (#03_03 raw: 98.8%; stage04 rung C: 97.7%).
6. **Pooling must not mix strands.** Clusters by 3D distance straddle strands and learn badly (55.8%); clusters that
   follow the chain work. A learned pooling finds such clusters itself when it is given δ on the edges.
7. **Learned soft pooling fails by blurring, not by merging.** Limit how far membership spreads (γ), not cluster
   sizes or road lengths.
8. **Learning curves are staircases:** long plateaus at chance, then an abrupt escape. Short runs underestimate
   models; explore with constant lr and branch off a cooldown.
9. **Confusion groups** recur across models: {033, 045, 088}, {037, 043}, {079, 081}, {099, 109, 118}.

## Open questions

- **Removing chain order** (the actual goal): every stage04 model still gets δ on its edges. Next step: a learned or
  recovered along-chain distance instead of δ (`chain_recoverability.py` says it is recoverable).
- γ with rung A over a longer run (its cooldown came while it was still climbing).
- Does the region pair grid need updates, or does it only need to survive to the readout?
- Persistent vs recomputed edge states (`--no-edge-state`, not implemented).
- Learned pair selection instead of kNN. Hard top-k gives no gradient to the score.
- Data: a longer burn-in; drop topology-changed samples (~1.5%) at generation time.

## Practical notes

- **Training:** `knotml_commons.training.train_classifier` runs AdamW (weight decay 0.05) with bf16 autocast.
  Logged presets use WSD; exploration runs use a constant lr with checkpoints every 10 epochs, then a separate
  cooldown branch (`--init <ckpt>.pt --schedule decay --epochs 4 --tag _cooldown`). The first runs of #01_01,
  #01_02, #02_01, #02_02 and #03_01 used cosine.
- **Leakage check:** every log reports accuracy by save index. Early saves are a few points easier for every model
  (`checks/save_index_drift.py`).
- **Auto-stop:** an ablation still at ≤ 11% at epoch 12 is killed (except learned poolings, whose plateau is longer).
- **Pair models are memory-bandwidth bound.** One 128² × 32 grid at batch 64 is 33M values per tensor.
  - Use `eval_batch_size=32` for dense grids.
  - `nn.RMSNorm` is about 2× faster than LayerNorm on pair tensors.
- **Hardware:** no `torch.compile` on native Windows. The GPU has 12 GB with sysmem fallback off: at most 2 stage04
  runs at once (~5.5 min/epoch each, ~2.2 min alone); a third OOMs.
- **Launching:** start runs detached from `learning_experiments/` (relative checkpoint paths), and check the process
  list before relaunching to avoid duplicates.
- **Windows Update** rebooted the PC overnight once and killed the runs: pause updates for long runs, resume with
  `--init <ckpt>.pt --schedule constant --epochs <rest> --tag _cont`.
