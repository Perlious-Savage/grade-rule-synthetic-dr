# Title/abstract screening rules (from protocol v1, 2026-11-07)

Decide for each record whether it MAY be eligible. When in doubt, choose UNSURE (it goes to full-text check).

INCLUDE when the record is primary research that **generates, synthesises, translates or edits colour fundus
photographs so that they show diabetic retinopathy (DR) or DR lesions**, or **generates DR lesion maps/layouts**.
This covers GANs, diffusion models, VAEs, flows, ControlNet, inpainting, lesion pasting/compositing, counterfactual
explanations that produce images, and image-to-image translation that adds or removes DR lesions.
Also INCLUDE a study that **measures whether generative or latent compression (VAE/autoencoder) keeps microaneurysms or other DR lesions**.

Tier, for INCLUDE or UNSURE:
- T1: the abstract says generated images are checked against DR grading rules or criteria (ICDR/ETDRS lesion rules
  for the intended grade, lesion counts per grade, "grade-consistent lesions").
- T2: the generation is conditioned on lesion masks/maps/layouts, OR it generates lesion maps per grade, OR it
  evaluates lesions in the generated images (lesion segmentation/detection on synthetic images, lesion fidelity).
- T3: any other DR fundus image generation (judged by FID, realism, classifier accuracy or augmentation gains).

EXCLUDE codes (use the first that applies):
- E1 not colour fundus photography (OCT, OCTA, FFA, ultra-widefield only, other organs)
- E2 no image or lesion-map generation (classification, segmentation, enhancement, denoising, super-resolution,
  quality assessment, vessel-only synthesis, or GAN used only as a classifier/segmenter)
- E3 no DR content (other diseases only, healthy images only, vessels only)
- E4 not primary research (review, survey, editorial, commentary, dataset description without a generator)
- E5 published before 2017 or not in English

Output: one line per record, in input order, exactly this format and nothing else:
RID,DECISION,TIER_OR_CODE
where DECISION is INCLUDE, UNSURE or EXCLUDE; TIER_OR_CODE is T1/T2/T3 for INCLUDE/UNSURE and E1-E5 for EXCLUDE.
