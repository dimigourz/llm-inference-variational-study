# Supplementary experiments

This directory preserves 27 original research implementations: earlier variants, diagnostics, parameter sweeps, auxiliary consistency studies, and verification and refinement experiments. The principal formulations and benchmark entry points are in [experiments](../experiments/). The source files are retained without changes to their mathematical or computational implementations.

## Execution

Some supplementary scripts import modules from the principal experiments. From the repository root, include both directories on the Python module search path:

```bash
PYTHONPATH="$PWD/experiments:$PWD/archive${PYTHONPATH:+:$PYTHONPATH}" python archive/qwen_sampled_direction_nonlocal_fixed.py --help
```

Historical data dependencies, execution configurations and model checkpoints may be unavailable. These scripts are retained for research provenance rather than presented as independently validated benchmark entry points.

See the [source manifest](../results/source_manifest.csv) and [experimental evidence](../results/README.md).
