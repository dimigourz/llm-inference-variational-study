# Evidence and provenance

- `qwen_spectral_collective_random.json` and `qwen_spectral_collective_correlated.json`: recovered original synthetic benchmark outputs, including trial-level metrics and configuration. The saved JSON includes historical output paths; these are metadata, not required inputs.
- `spectral_summary.csv`: arithmetic means of trial-level RMSE computed from those JSON files during archival.
- `historical_arithmetic.csv`: transcribed aggregate measurements from a historical user-reported log (20 November 2026); no per-item JSON, exact command line or software-version record was recovered. Timing is the reported runtime, not a standardized serving metric.
- `e4_generation_failure.txt`: recovered six-question output log (23 November 2026), with the local shell prompt removed. All outputs reached 256 generated tokens without an extracted answer; exact generation configuration is not established.
- `source_manifest.csv`: source filenames and SHA-256 fingerprints; identical duplicate files were deduplicated without modifying the surviving source.

Other historical numerical summaries lack underlying records or have unresolved denominators and are not presented as verified experimental measurements. No completed quantitative evaluation of the full free-energy or sample-guided trajectory pipelines was recovered.
