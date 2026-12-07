# Systematic search protocol: grade-rule checking of synthetic DR fundus images

Version 1, 2026-11-07. Written before any search was run. Not registered: PROSPERO accepts health-outcome reviews only.
Changes made after the searches start are logged at the end of this file.

## Review questions
- **RQ1 (the gap):** Has any study checked whether the lesions in generated diabetic retinopathy (DR) fundus images
  satisfy the clinical grading rules (ICDR / ETDRS) for the grade the image was generated for?
- **RQ2 (closest designs):** Which studies generate DR images from lesion maps or layouts. How do they create the
  maps for each grade, and how do they check lesion fidelity?
- **RQ3 (microaneurysms):** Which studies measure whether generators, or the latent compression they use, keep
  microaneurysms?

## Eligibility (PICOS, adapted to a methods question)
| | Include | Exclude |
|---|---|---|
| Population | Colour fundus photographs with DR (any grade) | OCT, OCTA, fluorescein angiography, ultra-widefield, and other diseases only |
| Intervention | Any generative model that synthesises, translates or edits fundus images to show DR or its lesions, or that generates DR lesion maps/layouts. Covers GAN, diffusion, VAE, flow, ControlNet, inpainting and counterfactuals | Enhancement, denoising or super-resolution that does not create lesions. Segmentation or classification only |
| Comparator | Any, or none | – |
| Outcome | Any evaluation of the generated images (needed for the RQ2/RQ3 context). For RQ1, an evaluation of lesion content against grade definitions | – |
| Design | Primary research papers: journal, conference, preprint. 2017-01-01 to 2026-11-07, English | Reviews, editorials and theses (reviews are kept only for citation chasing) |

**Relevance tiers** are assigned at the full-text or abstract stage:
- **T1 core:** checks generated lesions against grade rules. A T1 paper would close the gap.
- **T2 close:** lesion-map- or lesion-conditioned DR generation with lesion-level evaluation, or per-grade map generation.
- **T3 context:** DR fundus generation evaluated only by realism or image metrics, or by downstream classifiers.

## Information sources
- PubMed (NCBI E-utilities)
- Europe PMC (includes preprints)
- arXiv (API)
- OpenAlex (indexes IEEE Xplore, Springer/MICCAI LNCS, Elsevier, MDPI and others)
- Backward and forward citation chasing from Asokan & Manju 2026, Hou et al. 2023 and Zhou et al. 2020 (DR-GAN), via OpenAlex
- Not searched (no access from this setup): Scopus, Web of Science. This is listed as a limitation.

## Search strings
Core concept blocks, combined with AND and adapted to each source's syntax:
- A, image: fundus OR retinal OR "diabetic retinopathy"
- B, generation: synthe* OR generat* OR GAN OR diffusion OR counterfactual OR "image-to-image" OR inpaint*
- C, DR content: "diabetic retinopathy" OR lesion* OR microaneurysm* OR hemorrhage* OR haemorrhage* OR exudate*

## Screening
- Title/abstract screening by two independent AI screeners, blinded to each other, against the table above. Disagreements are resolved by a third pass.
- Full text, or abstract plus method sections where the full text is not open, for every T1/T2 candidate.
- Counts are reported as a PRISMA 2020 flow. Excluded records are listed with reasons.
- No risk-of-bias tool and no meta-analysis: these are method papers, not trials. Synthesis is narrative (SWiM-style), organised by tier.

## Citation check (separate task)
Every paper the project already cites is checked for existence (DOI or venue), correct bibliographic details, and
whether the claim we attribute to it matches what the paper says.

## Deviations log
1. 2026-11-07, before screening: block B replaced by exact generative-model phrases ("generative adversarial", GAN,
   "diffusion model", "latent diffusion", ControlNet, "synthetic image(s)", "image synthesis", counterfactual,
   inpaint*, synthesi[sz]ed, ...). The broad block (synthe*/generat*/diffusion) returned 2,131 PubMed records,
   mostly generic uses of "generation"/"diffusion"; the exact block returned 264 PubMed records.
2. OpenAlex now needs an API key for cursor paging, so page-number paging was used instead (same results).
3. Full text was read only for T1 candidates. MLI (Yu 2021) was read in full. C2-HDM (Springer) and the
   ICE/ITMC 2025 paper could not be opened (paywall, or the reading tool was blocked): **open item**.
   T2/T3 studies were classified from title, abstract and our earlier reading; T3 was not read in full.
