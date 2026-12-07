# Systematic search protocol: lesion-level fidelity of fundus enhancement and image codecs

Version 1, 2026-12-06. Written before any search was run. Not registered: PROSPERO accepts health-outcome reviews
only; OSF registration is optional (the author's choice). Changes made after the searches start go in the
deviations log at the end of this file.

Purpose: the related-work basis and novelty claim for the paper "Does anatomical structure preservation preserve
microaneurysms?" (SSGAN-ASP reproduction + MA retention through enhancement and latent codecs).

## Review questions
- **RQ1 (enhancement):** Has any study measured, at the level of individual lesions, whether fundus image
  enhancement or restoration (classical such as CLAHE, or learned such as GAN/diffusion/transformer enhancers)
  keeps, removes or invents diabetic retinopathy (DR) lesions, especially microaneurysms (MAs)?
- **RQ2 (codecs):** Has any study measured lesion-level fidelity of image compression or learned autoencoders
  (JPEG/JPEG2000, resizing, VAE/latent-diffusion autoencoders, learned codecs) on fundus images?
- **RQ3 (measures):** Which lesion-level outcome measures and datasets have been used (lesion segmentation or
  detection on processed images, per-lesion contrast/visibility, grader detection of lesions)?

## Eligibility (PICOS, adapted to a methods question)
| | Include | Exclude |
|---|---|---|
| Population | Colour fundus photographs (any disease, but outcome must involve DR lesions) | OCT, OCTA, fluorescein angiography, ultra-widefield only; other organs |
| Intervention | Enhancement, restoration, denoising, dehazing, illumination/contrast correction, super-resolution, lossy compression, resizing, or autoencoder/VAE/latent codec applied to fundus images | Generation of new images (covered by the 2026-11-07 review); classification/segmentation methods with no processing step under evaluation; enhancement used as an un-ablated preprocessing step |
| Comparator | Unprocessed or original image, or another method | – |
| Outcome | Any outcome involving DR lesions on the processed images | Only global metrics (PSNR, SSIM, IQA, FID), vessel/optic-disc outcomes or image-level grading |
| Design | Primary research: journal, conference, preprint. 1995-01-01 to 2026-12-06, English | Reviews, editorials, theses (reviews kept for citation chasing only) |

Records that apply an eligible process but report only global, vessel or grading outcomes are excluded with code
E5 and counted, because their number supports the "lesions are not measured" claim.

**Relevance tiers**, assigned at the full-text or abstract stage:
- **T1 core:** per-lesion measurement (each annotated lesion scored as kept or lost, or its contrast/visibility
  before vs after) of MAs or other DR lesions through an enhancer or codec. A T1 paper overlaps with our claim.
- **T2 close:** lesion segmentation/detection performance (Dice, AUC, sensitivity) on processed vs unprocessed
  images, or human grader lesion detection under compression; lesion hallucination/removal reported qualitatively.
- **T3 context:** eligible process, lesion outcome only mentioned in passing (e.g. example figures).

## Information sources
- PubMed (NCBI E-utilities), Europe PMC (adds preprints), arXiv (API), OpenAlex (indexes IEEE Xplore, Springer,
  Elsevier, MDPI and others).
- Backward and forward citation chasing via OpenAlex from: Wu et al. 2024 (SSGAN-ASP, IEEE TETCI) and Alam et al.
  2026 (DR-LDS), plus every T1 paper found.
- Not searched (no access from this setup): Scopus, Web of Science. Listed as a limitation.

## Search strings
Concept blocks, combined with AND, adapted to each source's syntax (exact phrases, to avoid the noise logged in the
2026-11-07 review):
- A, image: fundus OR retinal OR retina OR "diabetic retinopathy"
- B, process: enhancement OR "image enhancement" OR restoration OR denoising OR dehazing OR "contrast enhancement"
  OR "illumination correction" OR CLAHE OR "super-resolution" OR compression OR JPEG OR "JPEG 2000" OR codec
  OR autoencoder OR "variational autoencoder" OR VAE OR "latent diffusion" OR "latent space"
- C, lesion: microaneurysm* OR lesion* OR exudate* OR hemorrhage* OR haemorrhage* OR "diabetic retinopathy"

## Screening
- Deduplication by DOI, then normalised title (script reused from the 2026-11-07 review).
- Title/abstract screening by two independent AI screeners, blinded to each other, against `screening_rules.md`.
  Disagreements resolved by a third pass. Agreement reported as Cohen's kappa.
- Full text (or abstract + methods where the full text is closed) for every T1 and T2 candidate. Closed papers that
  could not be read are listed as an open item, never guessed.
- The author (human) checks every T1 decision before the novelty claim is written.

## Appraisal and synthesis
- No RoB 2 / ROBINS-I and no meta-analysis or GRADE: these are method papers, not intervention trials, and the
  outcomes are not poolable. Each T1/T2 paper is appraised with a short checklist: expert lesion annotations used?
  unprocessed baseline reported? lesion size reported? more than one dataset? uncertainty (CI or seeds) reported?
- Narrative synthesis (SWiM-style) by RQ and tier. Output: table of closest works (what they measure, datasets,
  finding) and the exact novelty sentence the evidence supports.
- Results reported as a PRISMA 2020 flow; excluded records listed with reasons.

## Deviations log

1. 2026-12-06, before screening: OpenAlex returned 12,305 records for the full blocks (it matches "retina"/"lesion"
   very broadly). For OpenAlex only, block A was narrowed to fundus image/photograph terms and block C to specific
   lesion terms (microaneurysm*, exudate*, haemorrhage*/hemorrhage*, "lesion segmentation", "lesion detection",
   "retinal lesions", "DR lesions", "small lesions"): 1,475 records. PubMed, Europe PMC and arXiv keep the full
   blocks, so classical compression/grading studies (indexed in PubMed) are still covered.
2. 2026-12-06, screening: several AI screeners judged clearly off-topic records (case reports, other organs) from
   the title or the start of the abstract instead of the full abstract. Compensation: a third pass re-read, in full,
   every double-excluded record whose title names a processing step (enhanc*, restor*, denois*, dehaz*, CLAHE,
   histogram equalisation, super-resolution, compress*, JPEG, codec, autoencoder, VAE, illumination, contrast,
   quality improvement) and whose title/abstract mentions fundus/retinal images and DR lesions (322 records).
3. Third pass for the 27 A/B disagreements: one independent adjudicating screener, blind to the A/B votes.
4. 2026-12-06, full text: read in full (arXiv HTML / publisher HTML) for R0019, R0086, R0034, R0159, R0007, R0215.
   Abstract only (paywall, institutional login, or a CAPTCHA that was not attempted) for R0833, R0651, R0796,
   R0967, R1184 (no abstract; title only), R1880, R1700, R2090, R2679, R0988, R1213, R0407, R1360, R1442, R1590.
   Remaining T2/T3 classified from title/abstract. **Open item:** the author can read the abstract-only papers via
   college access.
