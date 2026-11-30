# Variational and statistical-mechanical approaches to LLM inference

A computational investigation of maximum-entropy models, nonlocal hidden-state interactions, free-energy minimization and collective trajectory selection for frozen language models. The primary experiments use Qwen2.5 models. The pretrained weights remain unchanged; some auxiliary statistical models are fitted on calibration data.

The objective is to determine whether additional structure in the inference procedure improves candidate selection or numerical consistency, and to identify when those interventions fail. **No general improvement in LLM reasoning accuracy or inference efficiency is established.**

## Experimental findings

### Maximum-entropy token corrections

Historical arithmetic experiment, Qwen2.5-0.5B, 100 questions:

| Method | Correct | Reported runtime | Changed tokens |
|---|---:|---:|---:|
| Native | 97/100 | 3.7 s | 0 |
| Pairwise | 97/100 | 10.6 s | 0 |
| K-pairwise | 97/100 | 10.9 s | 0 |

The corrections did not improve accuracy or alter generated tokens on this benchmark, and incurred additional computation. These aggregate values were transcribed from a historical log; the individual records and exact run configuration were not recovered. See [evidence notes](results/README.md).

### Synthetic spectral and collective free-energy experiments

The original JSON outputs contain independent trials on synthetic linear constraint systems with 24 latent variables. The two scenarios test random outliers and mutually consistent biased constraints, respectively.

| Method | Random outliers (5 trials), mean RMSE | Correlated bias (4 trials), mean RMSE |
|---|---:|---:|
| Least squares | 0.484889 | 1.995831 |
| Huber | 0.348762 | 1.995970 |
| Independent DFT | 0.228775 | 1.995678 |
| Collective DFT | 0.228759 | 1.995984 |
| Spectral DFT | 0.228759 | 1.995984 |
| Spectral-kernel DFT | 0.228757 | 1.995990 |

The reliability model reduces RMSE substantially under random corruption; adding collective interactions changes the result very little. All methods fail to remove correlated bias. Direct and spectral evaluation of the same collective objective agree to within 4.74e-7 in maximum absolute solution difference across the nine trials. This is a numerical equivalence check, not a reasoning benchmark or a demonstration of superior runtime.

Original data: [random outliers](results/qwen_spectral_collective_random.json), [correlated bias](results/qwen_spectral_collective_correlated.json), [derived summary](results/spectral_summary.csv).

### Nonlocal decoding failure

In one recovered E4 generation log, all six examples reached the 256-token limit without an extractable answer, with severe repetitive text. This illustrates the potential failure of alternative scoring rules. The exact configuration is unavailable; the log is not a controlled comparison with native decoding. [Original output text](results/e4_generation_failure.txt).

## Mathematical approaches

### 1. Maximum-entropy models of hidden activations

Given thresholded hidden features $s_i$, the auxiliary distribution is

```math
p(s)=Z^{-1}\exp\left(\sum_i h_i s_i + \sum_{i<j}J_{ij}s_is_j + V(K)\right),\qquad K=\sum_i s_i.
```

The independent and pairwise controls remove the corresponding interaction terms. Separate auxiliary models of correct and incorrect continuations supply a log-density-ratio correction to the native next-token scores. Exact partition functions enumerate the finite binary state space. This scales exponentially with the number of selected features.

The matched-trajectory ranking experiments use naturally generated correct/incorrect answers on GSM8K and compare fitted energies with model likelihood. Final-answer agreement is the correctness label, not a proof of valid reasoning.

### 2. Discrete free-energy inference

A noisy observation of binary hidden activations motivates posterior inference in the auxiliary statistical model. The implementation compares exact evidence, mean-field iterations and mobility-gradient updates, including cardinality and weighted collective interactions. These are approximate inference procedures in the fitted auxiliary model, not a modification of the pretrained transformer weights.

[Free-energy experiment](experiments/qwen_dft_inference_experiments.py) includes eleven decoding modes: native, pairwise, noisy pairwise, one/four mean-field steps, one/four gradient steps, noisy collective, collective mean-field, collective gradient and weighted collective mean-field. No complete quantitative result table was recovered.

### 3. Nonlocal token and hidden-state interactions

The token-level studies add contextual interaction terms to candidate scores. The mid-layer intervention instead modifies the current hidden state before the remaining frozen layers:

```math
h'_t=h_t+\alpha\mathcal N_W(h_t,h_{<t})+\beta\mathcal I(h_t,h_{\mathrm{question}}).
```

The controls distinguish native beam search, answer-history interactions, question interactions and their combination. These are inference heuristics, not correctness guarantees.

### 4. Collective trajectory optimization

Independent guide samples estimate an answer distribution, while a disjoint candidate pool supplies the trajectories eligible for selection. A direction derived from the guide distribution is compared with each candidate's shift in model answer probabilities. A variational objective over the simplex combines likelihood, sampled direction, entropy, pair interactions and graph spectral regularization:

```math
\mathcal F(q)=-(a+\ell+\gamma D)^\top q+T\sum_i q_i\log q_i-\frac{\kappa}{2}q^\top Jq+\frac{\tau}{2}q^\top K_{\mathrm{spectral}}q,
\qquad q_i\geq 0,\quad \sum_i q_i=1.
```

Candidate-only voting, model likelihood, shuffled graph interactions, direction ablations and independent guide voting provide controls. A low objective value does not certify a correct answer. No full quantitative benchmark result was recovered.

### 5. Graph consistency and spectral optimization

Synthetic linear constraints provide a controlled setting for testing latent reliability variables, graph interactions and Fourier-preconditioned conjugate gradients. A change of basis or preconditioner is distinct from a change of the objective. Mutually consistent incorrect constraints expose a limitation of consistency-only inference.

## Source archive

41 distinct original Python scripts are retained under `experiments/`. All scripts share a directory to preserve their original local imports. Intermediate implementations are retained for comparison; byte-identical copies are omitted and documented in the [source manifest](results/source_manifest.csv).

| Study | Main entry points |
|---|---|
| Maximum entropy | [`qwen_kpairwise_inference.py`](experiments/qwen_kpairwise_inference.py), [`qwen_kpairwise_reasoning.py`](experiments/qwen_kpairwise_reasoning.py) |
| Free energy | [`qwen_dft_inference_experiments.py`](experiments/qwen_dft_inference_experiments.py), [`qwen_weighted_collective_inference.py`](experiments/qwen_weighted_collective_inference.py) |
| Energy probes and ranking | [`qwen_energy_probe.py`](experiments/qwen_energy_probe.py), [`qwen_energy_rank_quick.py`](experiments/qwen_energy_rank_quick.py) |
| Token and hidden interventions | [`qwen_token_nonlocal_normalized.py`](experiments/qwen_token_nonlocal_normalized.py), [`qwen_token_nonlocal_kernels.py`](experiments/qwen_token_nonlocal_kernels.py), [`qwen_hidden_nonlocal_w16.py`](experiments/qwen_hidden_nonlocal_w16.py) |
| Trajectory optimization | [`qwen_sampled_direction_nonlocal_parser_fixed.py`](experiments/qwen_sampled_direction_nonlocal_parser_fixed.py), [`qwen_complete_trajectory_search_scoring_fixed.py`](experiments/qwen_complete_trajectory_search_scoring_fixed.py) |
| Graph and spectral methods | [`qwen_spectral_collective_dft.py`](experiments/qwen_spectral_collective_dft.py), [`qwen_graph_safe_benchmark.py`](experiments/qwen_graph_safe_benchmark.py), [`qwen_gsm8k_graph_benchmark.py`](experiments/qwen_gsm8k_graph_benchmark.py) |
| Verification and refinement | [`qwen_selective_refinement.py`](experiments/qwen_selective_refinement.py), [`qwen_atomic_claim_audit.py`](experiments/qwen_atomic_claim_audit.py), [`qwen_contrastive_reasoning.py`](experiments/qwen_contrastive_reasoning.py) |

## Running the experiments

Python 3 with NumPy and SciPy suffices for the synthetic spectral experiment. The LLM scripts also require PyTorch, Transformers and, where applicable, Datasets and Accelerate. Use a CUDA-compatible PyTorch installation for GPU tests. Historical package versions are not known; the dependency list is not a lockfile.

```bash
pip install -r requirements.txt
python experiments/qwen_spectral_collective_dft.py --self-test
python experiments/qwen_sampled_direction_nonlocal_parser_fixed.py --self-test
```

Run the synthetic experiments with the recovered configuration defaults, explicitly selecting the scenario and number of trials:

```bash
python experiments/qwen_spectral_collective_dft.py --mode synthetic --scenario random --size 24 --trials 5 --output random_run.json
python experiments/qwen_spectral_collective_dft.py --mode synthetic --scenario correlated --size 24 --trials 4 --output correlated_run.json
```

Inspect the arithmetic experiment's options and run a new benchmark:

```bash
python experiments/qwen_kpairwise_inference.py --help
python experiments/qwen_kpairwise_inference.py --model Qwen/Qwen2.5-0.5B --questions 100
```

The latter is a new run with the archived script's defaults, not a claim to reconstruct the exact historical invocation. Model downloads, calibration and multi-candidate generation can be expensive. Use each script's help and source documentation for additional controls.

## Reproducibility and limitations

- All 41 distinct Python sources were syntax-checked during archival. The spectral and sample-guided parser/trajectory self-tests passed; pretrained-model inference experiments were not rerun.
- The two synthetic JSON artifacts are original saved results. Other numbers are identified by evidence status; see [results/README.md](results/README.md).
- Some experiments fit auxiliary models using labelled calibration examples or artificially corrupted negatives. Frozen pretrained weights do not imply absence of fitting.
- The arithmetic benchmark has a high native baseline. It does not demonstrate improvement on harder tasks. The synthetic constraint experiments do not establish LLM accuracy.
- Compute-matched controls, held-out task suites, uncertainty estimates, exact dependency versions and complete raw generation records are needed for stronger claims.
- Related research on maximum entropy, inference-time search and graph regularization must be reviewed before asserting novelty.
