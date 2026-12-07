# Novelty check: lesion-level fidelity of fundus enhancement and image codecs (systematic search, 2026-12-06)

Protocol: `protocol.md` (v1 + deviations 1-4). Screening rules: `screening_rules.md`. Data: `runs/`.

## PRISMA 2020 flow
| Stage | n |
|---|---|
| Identified: PubMed 1,183; Europe PMC 1,174; arXiv 200; OpenAlex 1,475; citation chasing (SSGAN-ASP, DR-LDS) 118 | 4,150 |
| After de-duplication | 2,820 |
| Title/abstract screening, two blinded AI screeners (kappa 0.85, agreement 99.0%) | kept by both 82; disagreements 27 |
| Third pass: 27 disagreements adjudicated (12 kept); safety net re-read of 322 double-excluded processing-titled records (2 kept) | |
| Excluded at title/abstract | 2,724 |
| Assessed at full text / abstract level | 96 (T1 candidates 6, T2 48, T3 42) |
| Confirmed T1 (per-lesion MA retention through enhancement or codec, against expert masks) | **0** |

## Closest works and what they measure
| Work | Process | Lesion outcome | MAs? | Per lesion? | Unprocessed baseline? | Source read |
|---|---|---|---|---|---|---|
| OTRE (Zhu et al., IPMI 2023) | GAN/OT enhancers | U-Net EX+HE segmentation on IDRiD (AUC/PR/F1); expert "lesion structure changed ratio" on 50 images | Excluded: "only considered large blocks of lesions which were easy to train" | No (pixel/image) | No | full text |
| EyeBench (Zhu et al., arXiv 2025) | 12 enhancers | IDRiD EX+HE segmentation | Excluded ("larger, easier-to-train lesion types") [quote to verify] | No | No | full text (partial verbatim) |
| EyeBench-V2 (WACVW 2026) | 13 enhancers | IDRiD EX+HE segmentation; expert LPR on 157 images | "Only prominent lesion types (EX and HE) were considered" | No | No | full text |
| VAOT (WACVW 2026) | OT enhancer | same IDRiD EX+HE protocol | Not mentioned | No | No | full text |
| Wibowo & Erwin (IJEEEMI 2026) | HE/AHE/CLAHE | U-Net hard-exudate Dice, IDRiD | No | No | Yes | abstract |
| Tavakoli et al. (SPIE 2020) | two preprocessing pipelines | MA detection sens./spec. | Yes | per image | No | full text |
| ALES (J Med Imaging 2017; R2679; authors to check) | lesion-emphasis gamma correction | lesion CNR "boost ... by more than 30%" | lesions generally | lesion CNR (aggregate) | Yes | abstract |
| Basu et al. (Diabet Med 2003) | JPEG levels | grader "lesion counts", 290 images | not separated in abstract | counts per image | Yes | abstract |
| JPEG vs JPEG2000 study (Eye 2007; R0651; authors to check) | JPEG vs JPEG2000 | graders, lesion presence incl. "haemorrhages and/or microaneurysms"; HMA most affected at high compression | combined with haemorrhages | per image | Yes | abstract |
| Newsom et al. (BJO 2001) | JPEG 70-90% | DR grade sensitivity 0.38-0.65 vs 0.72 | No | No | Yes | abstract |
| Hänsgen, Undrill & Cree (CMPB 1998) | wavelet compression | automatic MA analysis | Yes | unknown | presumably | title only |
| R1880 (JNTETI 2018) | JPEG/PNG etc. | deep-learning MA detection accuracy | Yes | per image/patch | Yes | abstract |
| R1700 (IEEE CBMS 2004) | resolution (640x480 vs 1400x1200) | MA segmentation sens./spec. | Yes | per image | n/a (two cameras) | abstract |
| Watermark audit (J Imaging 2026; R0215) | block-DCT watermark (not an eligible process) | altered annotated pixels per class incl. MA | Yes | pixels per class | n/a | full text |
| DR-LDS (Alam et al., Discover AI 2026) | latent diffusion VAE | asserts VAE wash-out of MAs, not measured | asserted | No | No | earlier reading |

## What the evidence supports (novelty wording)
Safe to claim:
- "Published fundus-enhancement benchmarks (OTRE, EyeBench, EyeBench-V2, VAOT) evaluate lesions only through
  exudate and haemorrhage segmentation and explicitly leave out microaneurysms; none compares against the
  unenhanced image or reports results per lesion or by lesion size. To our knowledge, this is the first per-lesion
  measurement of microaneurysm retention through restoration enhancers (including SSGAN-ASP) and latent-diffusion
  autoencoders, using expert MA masks on two datasets."
- "Earlier telemedicine studies showed that strong JPEG compression reduces graders' detection of
  haemorrhages/microaneurysms and automated MA detection (1998-2018); we extend this to the latent autoencoders
  and working resolutions of current diffusion generators, at the level of individual MAs and by MA size."
Do NOT claim:
- first to measure lesion contrast/CNR after enhancement (ALES 2017 reported lesion CNR gains);
- first to show compression harms MA detection (Basu 2003, R0651 2007, Hänsgen 1998, R1880 2018);
- first lesion-aware enhancement evaluation (OTRE/EyeBench did EX/HE).

## Limitations
- AI screeners (two blinded + adjudicator); several judged off-topic records from titles, compensated by a
  322-record full re-read (deviation 2). Human check of T1 decisions by the author still required.
- Scopus/Web of Science not searched; IEEE covered through OpenAlex only.
- 15 papers assessed from abstract only (deviation 4).
