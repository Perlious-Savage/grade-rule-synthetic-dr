# Title/abstract screening rules (from protocol v1, 2026-12-06)

Decide for each record whether it MAY be eligible. When in doubt, choose UNSURE (it goes to full-text check).

INCLUDE when the record is primary research that **applies an image-processing step to colour fundus photographs**
(enhancement, restoration, denoising, dehazing, illumination/contrast correction such as CLAHE, super-resolution,
lossy compression such as JPEG/JPEG2000, resizing/downsampling, or an autoencoder/VAE/latent codec) **AND reports an
outcome about diabetic retinopathy lesions on the processed images** (microaneurysms, haemorrhages, exudates or
"lesions": lesion segmentation/detection performance with vs without the step, lesion visibility/contrast,
lesions kept/lost/hallucinated, or human graders' detection of lesions after compression).

Tier, for INCLUDE or UNSURE:
- T1: per-lesion measurement: each annotated lesion is scored as kept/lost, or its contrast/visibility is compared
  before vs after the processing step.
- T2: lesion segmentation/detection performance (Dice, AUC, sensitivity, F1) compared between processed and
  unprocessed images (or between processing methods); graders' lesion detection under compression; lesion
  hallucination/removal by an enhancer reported (even qualitatively, if it is a stated finding in the abstract).
- T3: an eligible processing step whose abstract mentions lesions but gives no lesion-level comparison.

EXCLUDE codes (use the first that applies):
- E1 not colour fundus photography (OCT, OCTA, FFA, ultra-widefield only, other organs or modalities)
- E2 no processing step under evaluation: classification, segmentation or detection methods, or image generation/
  synthesis, where enhancement is at most an un-ablated preprocessing step (no with/without comparison stated)
- E3 not primary research (review, survey, editorial, commentary, protocol, dataset paper without such evaluation)
- E4 published before 1995 or not in English
- E5 eligible processing step, but outcomes are only global (PSNR, SSIM, IQA, FID, perceptual quality), vessel or
  optic-disc segmentation, or image-level DR grading/classification accuracy; no lesion outcome

Notes:
- "Enhancement" inside a lesion-detection paper is E2 unless the abstract states a comparison with vs without it
  (then T2).
- A paper proposing a fundus enhancement network and evaluating it with lesion segmentation is T2.
- Image-level DR grading accuracy alone after compression/enhancement is E5, not T2.

Output: one line per record, in input order, exactly this format and nothing else:
RID,DECISION,TIER_OR_CODE
where DECISION is INCLUDE, UNSURE or EXCLUDE; TIER_OR_CODE is T1/T2/T3 for INCLUDE/UNSURE and E1-E5 for EXCLUDE.
