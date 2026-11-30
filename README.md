# Variational and Statistical-Mechanical Approaches to LLM Inference

A computational investigation of maximum-entropy models, nonlocal hidden-state interactions, free-energy minimization and collective trajectory selection for frozen language models. The primary experiments use Qwen2.5 models. The pretrained weights remain unchanged; some auxiliary statistical models are fitted on calibration data.

The study examines whether statistical-mechanical and variational formulations improve candidate selection or numerical consistency during inference. The experiments do not establish a general improvement in reasoning accuracy or computational efficiency.

## Experimental findings

### Maximum-entropy token corrections

Historical arithmetic experiment, Qwen2.5-0.5B, 100 questions:

| Method | Correct | Reported runtime | Changed tokens |
|---|---:|---:|---:|
| Native | 97/100 | 3.7 s | 0 |
| Pairwise | 97/100 | 10.6 s | 0 |
| K-pairwise | 97/100 | 10.9 s | 0 |

Neither correction improved accuracy or changed the generated token sequences in this experiment. Both increased the reported runtime. These historical aggregate measurements are retained for reference; per-question records and the exact execution configuration are unavailable. See [evidence notes](results/README.md).

### Synthetic spectral and collective free-energy experiments

The archived numerical outputs contain independent trials on synthetic linear constraint systems with 24 latent variables. The two scenarios test random outliers and mutually consistent biased constraints, respectively.

| Method | Random outliers (5 trials), mean RMSE | Correlated bias (4 trials), mean RMSE |
|---|---:|---:|
| Least squares | 0.484889 | 1.995831 |
| Huber | 0.348762 | 1.995970 |
| Independent DFT | 0.228775 | 1.995678 |
| Collective DFT | 0.228759 | 1.995984 |
| Spectral DFT | 0.228759 | 1.995984 |
| Spectral-kernel DFT | 0.228757 | 1.995990 |

The reliability model reduces the mean RMSE under random corruption, whereas collective interactions provide negligible additional improvement. None of the tested methods removes the correlated bias. The maximum absolute difference between the direct and spectral solutions is approximately 4.74 × 10⁻⁷ across the nine trials. This is a numerical equivalence check, not a reasoning benchmark or a demonstration of superior runtime.

Original data: [random outliers](results/qwen_spectral_collective_random.json), [correlated bias](results/qwen_spectral_collective_correlated.json), [derived summary](results/spectral_summary.csv).

### Nonlocal decoding failure

In the archived E4 decoding experiment, all six examples reached the 256-token generation limit without an extractable answer. The generated text exhibited substantial repetition. The execution configuration is unavailable, and these observations do not constitute a controlled comparison with native decoding. [Original output text](results/e4_generation_failure.txt).

## Mathematical approaches

### 1. Maximum-entropy models of hidden activations

For binary features obtained by thresholding hidden activations, the auxiliary probability distribution is

```math
p(\mathbf{s})=\frac{1}{Z}\exp\left[\sum_{i} h_{i}s_{i}+\sum_{i\lt j}J_{ij}s_{i}s_{j}+V(K)\right],\qquad K=\sum_{i}s_{i}.
```

The independent model omits both the pairwise and cardinality interactions; the pairwise model omits the cardinality term. Here, the coefficients represent local fields and pairwise couplings, the cardinality potential represents collective interactions, and the partition function normalizes the distribution. Separate auxiliary models of correct and incorrect continuations supply a log-density-ratio correction to the native next-token scores. Exact partition functions enumerate the finite binary state space. Exact enumeration has exponential complexity in the number of selected binary features.

The matched-trajectory ranking experiments use naturally generated correct/incorrect answers on GSM8K and compare fitted energies with model likelihood. Final-answer agreement is the correctness label, not a proof of valid reasoning.

### 2. Discrete free-energy inference

A noisy observation of binary hidden activations motivates posterior inference in the auxiliary statistical model. The implementation compares exact evidence, mean-field iterations and mobility-gradient updates, including cardinality and weighted collective interactions. These are approximate inference procedures in the fitted auxiliary model, not a modification of the pretrained transformer weights.

[Free-energy experiment](experiments/qwen_dft_inference_experiments.py) includes eleven decoding modes: native, pairwise, noisy pairwise, one/four mean-field steps, one/four gradient steps, noisy collective, collective mean-field, collective gradient and weighted collective mean-field. A complete quantitative comparison is not available.

### 3. Nonlocal token and hidden-state interactions

The token-level studies add contextual interaction terms to candidate scores. The mid-layer intervention instead modifies the current hidden state before the remaining frozen layers:

```math
h_{t}^{\prime}=h_{t}+\alpha\mathcal{N}_{W}\left(h_{t},h_{1:t-1}\right)+\beta\mathcal{I}\left(h_{t},h_{\mathrm{question}}\right).
```

Here, the history denotes the preceding generated-token representations, the question representation supplies an additional contextual interaction, and the two scalar coefficients control the intervention strengths. The controls distinguish native beam search, history interactions, question interactions and their combination. These are inference heuristics, not correctness guarantees.

### 4. Collective trajectory optimization

Independent guide samples estimate an answer distribution, while a disjoint candidate pool supplies the trajectories eligible for selection. A direction derived from the guide distribution is compared with each candidate's shift in model answer probabilities. A variational objective over the simplex combines likelihood, sampled direction, entropy, pair interactions and graph spectral regularization:

```math
\mathcal{F}(q)=-\left(a+\ell+\gamma D\right)^{\top}q+T\sum_{i}q_{i}\log(q_{i})-\frac{\kappa}{2}q^{\top}Jq+\frac{\tau}{2}q^{\top}K_{\mathrm{spectral}}q.
```

The admissible set is

```math
q_{i}\geq 0,\qquad \sum_{i}q_{i}=1.
```

Here, the vectors represent answer log-probabilities, mean trajectory log-probabilities and alignment with the sampled direction, respectively. The matrix J encodes pairwise trajectory interactions, and the spectral matrix defines a graph regularization term. Candidate-only voting, model likelihood, shuffled graph interactions, direction ablations and independent guide voting provide controls. A low objective value does not certify a correct answer. A complete quantitative benchmark is not available.

### 5. Graph consistency and spectral optimization

Synthetic linear constraints provide a controlled setting for testing latent reliability variables, graph interactions and Fourier-preconditioned conjugate gradients. A change of basis or preconditioner is distinct from a change of the objective. Mutually consistent incorrect constraints expose a limitation of consistency-only inference.

## Research implementations

The [`experiments/`](experiments/) directory contains 14 principal Python implementations, selected to cover the six research directions below and their local dependencies. The remaining 27 original implementations are retained in [`archive/`](archive/README.md) for provenance, diagnostic studies and comparison with earlier formulations. All 41 distinct Python sources are preserved; the [source manifest](results/source_manifest.csv) records their repository paths. The principal implementations do not import modules from the archive.

| Study | Main entry points |
|---|---|
| Maximum entropy | [`qwen_kpairwise_inference.py`](experiments/qwen_kpairwise_inference.py), [`qwen_kpairwise_reasoning.py`](experiments/qwen_kpairwise_reasoning.py) |
| Free energy | [`qwen_dft_inference_experiments.py`](experiments/qwen_dft_inference_experiments.py), [`qwen_weighted_collective_inference.py`](experiments/qwen_weighted_collective_inference.py) |
| Energy probes and ranking | [`qwen_energy_probe.py`](experiments/qwen_energy_probe.py), [`qwen_energy_rank_quick.py`](experiments/qwen_energy_rank_quick.py) |
| Token and hidden interventions | [`qwen_token_nonlocal_normalized.py`](experiments/qwen_token_nonlocal_normalized.py), [`qwen_token_nonlocal_kernels.py`](experiments/qwen_token_nonlocal_kernels.py), [`qwen_hidden_nonlocal_w16.py`](experiments/qwen_hidden_nonlocal_w16.py) |
| Trajectory optimization | [`qwen_sampled_direction_nonlocal_parser_fixed.py`](experiments/qwen_sampled_direction_nonlocal_parser_fixed.py), [`qwen_complete_trajectory_search_scoring_fixed.py`](experiments/qwen_complete_trajectory_search_scoring_fixed.py) |
| Graph and spectral methods | [`qwen_spectral_collective_dft.py`](experiments/qwen_spectral_collective_dft.py), [`qwen_graph_safe_benchmark.py`](experiments/qwen_graph_safe_benchmark.py), [`qwen_gsm8k_graph_benchmark.py`](experiments/qwen_gsm8k_graph_benchmark.py) |

The archived verification and refinement studies are supplementary to the variational inference investigation.

## Running the experiments

Python 3 with NumPy and SciPy suffices for the synthetic spectral experiment. The LLM scripts also require PyTorch, Transformers and, where applicable, Datasets and Accelerate. Use a CUDA-compatible PyTorch installation for GPU tests. Historical package versions are not known; the dependency list is not a lockfile.

```bash
pip install -r requirements.txt
python experiments/qwen_spectral_collective_dft.py --self-test
python experiments/qwen_sampled_direction_nonlocal_parser_fixed.py --self-test
```

Run the synthetic experiments with the archived script defaults, specifying the scenario and number of trials:

```bash
python experiments/qwen_spectral_collective_dft.py --mode synthetic --scenario random --size 24 --trials 5 --output random_run.json
python experiments/qwen_spectral_collective_dft.py --mode synthetic --scenario correlated --size 24 --trials 4 --output correlated_run.json
```

To inspect the arithmetic benchmark options and execute a new experiment:

```bash
python experiments/qwen_kpairwise_inference.py --help
python experiments/qwen_kpairwise_inference.py --model Qwen/Qwen2.5-0.5B --questions 100
```

This command uses the archived script defaults; the exact historical invocation is unavailable. The scripts expose additional experimental parameters through their command-line interfaces.

## Reproducibility and limitations

- All 41 distinct Python sources were syntax-checked during archival. The spectral and sample-guided parser/trajectory self-tests passed; pretrained-model inference experiments were not rerun.
- The two synthetic JSON artifacts are original saved results. Other numbers are identified by evidence status; see [results/README.md](results/README.md).
- Some experiments fit auxiliary models using labelled calibration examples or artificially corrupted negatives. Frozen pretrained weights do not imply absence of fitting.
- The arithmetic benchmark has a high native baseline. It does not demonstrate improvement on harder tasks. The synthetic constraint experiments do not establish LLM accuracy.
- Compute-matched controls, held-out task suites, uncertainty estimates, exact dependency versions and complete raw generation records are needed for stronger claims.
- No claim of methodological novelty relative to existing work on maximum entropy, inference-time search or graph regularization is made.
