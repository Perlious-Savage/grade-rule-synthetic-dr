# Systematic search report: is the gap still open? (2026-11-07)

Protocol: `protocol.md`. Data: `prisma_counts.json`, `included_studies.csv`, `citation_check.json`.
AI-assisted: the searches were scripted, two AI screeners worked blinded, and Claude adjudicated. A human must
re-check every T1/T2 decision before the paper is submitted.

## PRISMA flow
- Identified: 2,058 records. PubMed 263, Europe PMC 275, arXiv 76, OpenAlex 1,186, and citation chasing 258.
  The chasing ran forward and backward from Asokan & Manju 2026, Hou 2023 and DR-GAN.
- Unique after removing duplicates: 1,390.
- Title/abstract screening: each reviewer kept 196 records. Agreement was κ = 0.97 (PABAK 0.99), with 10 disagreements.
  7 of those were excluded at adjudication. **1,196 were excluded.**
- Eligible: 194 studies. 3 were T1 candidates, 34 T2 (lesion-conditioned or lesion-evaluated) and 157 T3 (other DR image generation).
- Not searched: Scopus and Web of Science (no access).

## (a) Is the gap still open? **Yes.** All 3 T1 candidates were checked; none is T1.

Update 2026-11-07, after reading in the user's Chrome:
- **C2-HDM** (Masum, Khan, Uddin, Talukder, Debi & Farid; ICAISE 2026, Springer ISEM vol 88). Abstract read; the chapter is paywalled.
  - Method: a hierarchical diffusion model conditioned on GNN-encoded vessel graphs and DR severity. Its three "clinical constraint" **training losses** are vessel–lesion correlation, fundus colour, and severity progression.
  - Evaluation: FID 261.0 on EyePACS, plus an augmentation F1 gain (severe DR 0.78 → 0.87).
  - **No check of the generated lesions against grade rules.** This makes it T2. Cite it as the closest "clinically constrained" generator. Its constraints are soft losses that are never verified.
- **Iliuță et al.** (ICE/ITMC 2025, IEEE 11106636). Full text read.
  - Method: a cGAN/VAE at 224 px, trained on a 5-class dataset of 3,662 images. One ophthalmologist gave qualitative feedback.
  - **No rule-based or automatic lesion check.** This makes it T3.
  - Useful for our introduction: their "mild" DR images are described as showing hard exudates as well as MAs, which breaks ICDR grade 1. The ophthalmologist also noted that some early-stage images showed "very few visible anomalies".
None of the 194 studies checks generated lesions against the ICDR rules for the intended grade.

| T1 candidate | Verdict |
|---|---|
| Yu et al., *Multiple Lesions Insertion* (MLI), Biomed Opt Express 12(5):2773, 2021. Read in full | **Not T1, but the closest prior design to our generator.** It Poisson-pastes real MA/HE/EX templates into 546 healthy Messidor images, avoiding vessels and the optic disc. The number of lesions per image is "manually selected" to differ by grade; no ICDR rule is written down. The output is used only for referable vs non-referable classification. No check after generation. It lists position/shape constraints and 5-grade work as future work. |
| C2-HDM: Clinical-Constrained Hierarchical Diffusion for Retinal Image Synthesis (Masum et al., Springer ISEM 2026, doi 10.1007/978-3-032-23547-3_28) | **Unread** (paywalled, no abstract indexed). "Clinical-constrained" could mean grading constraints. **Must read before claiming the gap.** |
| Generation, Analysis and Validation of Retinal Images Associated with DR Using Generative AI (IEEE ICE/ITMC 2025, doi 10.1109/ICE/ITMC65658.2025.11106636) | The abstract describes ophthalmologist validation of stage-specific features. This is an expert check, not a rule-based or automatic lesion check. **Full text unread.** |

## (b) Citation accuracy (23 references checked in OpenAlex: all exist, none retracted)
- DR-GAN is **IEEE JBHI 26(1):56–66** (online 2020, issue 2022). The gap doc has this right; one of my own notes said "TMI 2020", which is wrong.
- ICDR scale: cite the primary source, **Wilkinson et al., Ophthalmology 110(9):1677–1682, 2003**, not the Community Eye Health 2023 table.
- Full titles are needed for two papers:
  - Ilanchezian 2025: "*Development and validation of* an AI algorithm to generate realistic and meaningful counterfactuals…".
  - Tabuchi 2024: "*Using artificial intelligence to improve human performance:* efficient retinal disease detection training with synthetic images".
- Retinal-Lesions (Wei et al.) was published at **ICPR 2020**, pp. 7403–7410 (proceedings 2021). FGADR is IEEE TMI 40(3):818–828, 2021.
- **RetinaGAN is Hou 2023's own code** (the repo README names the paper). So our "dropped RetinaGAN" means that the closest lesion-map-per-grade generator could not be audited because its weights are offline. Say this in the paper, and ask the author for the weights.
- Ordinal Diffusion is Schmidt, Berens & Müller (arXiv 2602.24013, Zenodo); it is listed as accepted at MICCAI 2026. Check this at submission.

## (d) Must-cite papers found by this search (not in the gap doc)
- **Yu et al. 2021, MLI** (above). This is the prior work for lesion insertion and for lesion counts per grade.
- Zhou et al., MICCAI 2019, *High-resolution DR image synthesis manipulated by grading and lesions*. This is DR-GAN's conference version.
- Niu et al., AAAI 2019, *Pathological evidence exploration in deep retinal image diagnosis*.
- *Future image synthesis for DR based on lesion occurrence probability*, Electronics 2021. This is a lesion progression model.
- *Lesion-conditioned fundus image synthesis for DR using Pix2Pix*, 2026.
- MLGL (2023), AugPaste (2022/2024), Poisson-blending anomaly segmentation (MedIA 2022), FreeLesion (ICASSP 2025), VISION-GAN (2025), and mask-guided controllable generation (MTAP 2023). These are lesion pasting or mask-conditioned generation.
- The full list is in `included_studies.csv`, tiers T2 and T1.
