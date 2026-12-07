# Grade-Rule-Consistent Synthetic Diabetic Retinopathy Fundus Images

Design project, BITS Pilani, Dubai Campus (2026-27, Semester 1). Guide: Dr. Jagadish Nayak, Department of EEE.

Diabetic retinopathy (DR) grade 1 is defined by microaneurysms (MAs) alone: red dots only a few pixels wide.
Synthetic DR images are only useful if each image shows the lesions its grade requires. This repository measures
whether the image pipelines that generators and enhancers rely on keep those microaneurysms.

## What is measured

- **Data:** expert-annotated MAs in IDRiD and DDR (12,219 visible MAs in 645 images for the codec study).
- **Metric (no detector needed):** green-channel contrast of each MA against a local ring, before and after
  processing. Retention = contrast after / before; an MA counts as **lost** below 0.5.
- **Pipelines tested:** resizing, JPEG, diffusion VAEs (SD 1.5, SDXL, DC-AE) at 512 and 1024 px, a fundus
  fine-tuned SDXL VAE, and the SSGAN-ASP enhancer (Wu et al., IEEE TETCI 2024), reproduced with 3 training seeds.

## Main results

| Pipeline | MAs lost |
|---|---|
| Resize to 512 px / JPEG q75 | 0.0% / 1.2% |
| SD 1.5 VAE / SDXL VAE at 512 px | 35.1% / 37.7% |
| SD 1.5 VAE / SDXL VAE / DC-AE at 1024 px | 4.7% / 6.8% / 9.9% |

- MAs smaller than 3 px are lost 63-65% of the time at VAE 512 px (`results_ma_codec/lost_by_size.csv`).
- In 16-19% of MA-only (grade 1) images, at least half the MAs are lost at VAE 512 px.
- Fine-tuning the SDXL VAE on fundus images raised PSNR but increased MA loss (38.6% to 42.9-43.6%).
- Severe degradation, MA lost (3 seeds): no enhancement 58.2%, CLAHE 23.1%, SSGAN-ASP 53.6-53.9% (SD about 1 point).

The codec study was rerun with TF32 off and deterministic cuDNN; all 158,847 MA measurements matched
(`results_ma_codec/tf32_onoff_comparison.csv`).

## Repository layout

| Path | Contents |
|---|---|
| `fundus_eval.py` | shared data splits, Shen et al. degradations, metrics, ICDR rule checker (`python fundus_eval.py` runs a self-check) |
| `ma_codec_study.py` | MA retention through resize / JPEG / VAE codecs (`--selfcheck`) |
| `ssgan_asp.py`, `04_reproduce_ssgan_asp.ipynb`, `ssgan_run/nb04_job.ipy` | SSGAN-ASP reproduction (built on the authors' code, cxxxin/ssstylegan-asp @ c26db31) |
| `ssgan_ma_eval.py`, `ssgan_run/nb05_job.ipy`, `05_repro_drive_check.ipynb` | MA retention and DRIVE evaluation of the enhancer |
| `decoder_finetune.py` | SDXL VAE fine-tuning (mitigation experiment) |
| `09_icdr_audit.ipynb`, `10_checker_validation.ipynb` | ICDR grade-rule checker, its validation on DDR, audit of a public generator |
| `11_generator_prep.ipynb`, `lesion_sampler.py` | generator conditioning maps and rule-based lesion sampler |
| `paper/analysis/` | seed aggregation, PSNR gain, threshold sensitivity |
| `paper/sysrev*/` | structured literature search: protocol, scripts, screening rules, report |
| `results_ma_codec/`, `results_ssgan/` | summary tables and figures (per-MA tables are not included because of size) |

The notebooks were run on Google Colab with data in Google Drive (`MyDrive/fundus_dr/`). Datasets are not
included; they come from their public sources (EyePACS/EyeQ, IDRiD, DDR, DRIVE) under their own licences.
