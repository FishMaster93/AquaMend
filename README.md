# AquaMend

Code for **AquaMend**: species-incremental audio-visual fish feeding intensity recognition when a sensor fails.

A fish farm adds species one at a time. While a new species is being learned, the camera or the hydrophone may break down, so part of that species' labelled data has only one modality. After the sensor is repaired, both modalities return, but the new clips are unlabelled. AquaMend handles this with three modules:

| Module | Problem | What it does |
|---|---|---|
| **M1** Species-specific adaptation | During the outage, the shared network is held back by the anti-forgetting constraint, and imputing a fully missing modality is not identifiable | Copies the available-modality branch and fine-tunes it on the affected species' labelled outage data |
| **M2** Cross-modal pseudo-label recovery | After repair the recovered modality has no labels | The M1 expert labels the unlabelled post-repair clips; a student branch of the recovered modality is trained on them (2-fold cross-fitting, plus the labelled complete clips when available) |
| **M3** Calibrated product fusion | Fusion heads cannot be trained without paired labels | Combines the two branches as p ∝ softmax(z<sub>s</sub>/τ<sub>s</sub>) · softmax(z<sub>o</sub>) / π, with τ<sub>s</sub> chosen by NLL on the available-modality validation clips |

Unaffected species use the shared network (shared + modality-specific branches, replay of 400 clips per species, replay distillation).

## Requirements

- Python ≥ 3.10, an NVIDIA GPU is recommended (the code falls back to CPU)
- PyTorch ≥ 2.1, NumPy, SciPy, Matplotlib

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8) on an RTX 5090.

## Data format

All experiments run on **pre-extracted, frozen clip features** (1024-d audio from CNN14-MobileNetV2, 1024-d video from S3D, both adapted on the first species and then frozen). Put them in one file:

```python
features = {
    phase: {                       # 0..6, one species per phase, in learning order
        'train': {'a': FloatTensor[N, 1024],   # audio features
                  'v': FloatTensor[N, 1024],   # video features, row-aligned with 'a'
                  'y': LongTensor[N]},         # 0 None, 1 Weak, 2 Medium, 3 Strong
        'val':   {...},
        'test':  {...},
    }
}
torch.save(features, 'data/features.pt')
```

`assets/blank_features.pt` holds the encoder output for a black video / silent audio clip, used by the blank-imputation baseline.

Paths can be changed with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `AQUAMEND_FEATURES` | `data/features.pt` | feature file above |
| `AQUAMEND_RESULTS` | `results/` | where result files are written |
| `AQUAMEND_FIGS` | `figs/` | where figures are written |

## Outage protocol

- **Schedules.** `paper`: species 2 loses video, species 4 loses audio. `rand_p0.5`: the first species is always complete; each later species is affected with probability 0.5 and the lost modality is drawn uniformly.
- **Affected species.** Its training split is randomly halved. One half is the outage data D<sub>L</sub> (labelled, a fraction η of clips lose the failed modality). The other half is the post-repair data D<sub>U</sub> (both modalities, labels hidden; a fraction ρ is used).
- **Validation.** Only the available modality of an affected species' validation clips is used.
- **Testing.** T1 = after repair (both modalities); T2 = outage persists (failed modality missing).
- **Seeds.** 42, 43, 44 (the seed changes the split, the missing clips, the random schedule and the initialisation).

## Quick start

Run the final method on the fixed schedule with all clips of the affected species missing one modality (η = 100%), one seed (≈ 1 min on a GPU):

```bash
python bench2.py --schedules paper --etas 1.0 --seeds 42 --methods ours \
    --rhos 1.0 --use_lab 1 --lab_w prop --plain 1 --out results/quickstart.json
```

The result file stores, for each `schedule/eta/seed`, the per-species test accuracy under T1 and T2 (`ours_r1` = full method with ρ = 100%, `ours_expert` = M1 only).

## Reproducing the paper

Each script resumes from its result file, so an interrupted run can simply be restarted.

| Result | Command |
|---|---|
| Main comparison, all baselines (blank, generative, MMIN, ShaSpec, MAP, +PL, unimodal, upper bound) | `python bench2.py` |
| Main comparison, ours | `python bench2.py --methods ours --use_lab 1 --lab_w prop --plain 1 --out results/bench2_ours_final.json` |
| Main table (accuracy on affected / unaffected / all species) | `python table3.py` |
| Forgetting (per-species accuracy after every stage) | `python stage_forget.py && python forget_report.py` |
| Ablation of the three modules (variants A–F) | `python ablation4.py` |
| Sensitivity to the student noise σ and the weight w | `python sens.py && python sens_report.py` |
| Late-fusion alternatives (rule-based, learned, attention) | `python fusion_compare.py && python fusion_compare_attn.py` |
| Fusion head of the shared network | `for f in gated bilinear attention; do python fusion_arch.py --fusion $f; done; python fusion_arch_report.py` |
| Stage-wise accuracy curves | `python stage_baselines.py` |
| Predictions / features for confusion matrices and t-SNE | `python collect_vis.py` |
| Pseudo-label error analysis | `python deinherit.py` |
| Fusion-gain analysis (correlated cue integration) | `python framework.py --strategies er,joint --out results/A_step1_v2.json && python s11_gain_theory.py` |
| Computational cost | `python s12_cost_final.py` (expects `results/encoder_cost.json` with the encoder parameters, FLOPs and latency) |

Figures (PDF + PNG) are produced from the result files:

```bash
python figures/make_result_figs.py   # η curves, ablation, stage-wise accuracy
python figures/make_batch2.py        # confusion matrices, t-SNE, per-species stages, pseudo-labels
python figures/make_batch3.py        # fusion choice, sensitivity
```

## Code structure

| File | Content |
|---|---|
| `common.py`, `paths.py` | data loading, constants, paths |
| `framework.py` | fusion network, branches, normalisation, replay training; unimodal / fusion references |
| `s7_light.py` | shared + modality-specific network (`FusionNetSS`) |
| `bench.py` | outage task construction (`make_task`), post-repair pool, test protocols |
| `bench2.py` | fair benchmark: every method gets the same species-specific adaptation |
| `theory.py` | shared network, M1 expert, M2 student and cross-fitting, temperature calibration |
| `s2_missing.py` | outage schedules, generative cross-modal imputation |
| `s3_ours.py`, `s3_cot.py`, `s3_iso.py`, `s3_iso2.py` | masked loss, distillation, pseudo-labelling helpers |
| `s5_baselines.py` | MMIN, ShaSpec and MAP adapted to the incremental outage setting |
| other scripts | experiments and reports listed above |

Results are deterministic up to GPU non-determinism; repeated runs differ by a few tenths of a point on the affected species.
