# Full-text extraction notes (2026-12-06). Source of each item stated; quotes < 15 words.

## Enhancement benchmarks / enhancers evaluated on lesions (all read from arXiv HTML)
- R0019 OTRE (Zhu et al., IPMI 2023; arXiv 2302.03003 v4, full text). IDRiD lesion segmentation, EX and HE only;
  MA masks exist but unused: "we only considered large blocks of lesions which were easy to train".
  Pixel-level AUC/PR/F1; no unenhanced baseline row. Expert LCR/GESR on 50 images (per image).
- R0086 EyeBench (Zhu et al., arXiv 2502.14260 v1, first ~40k chars verbatim). IDRiD EX+HE only:
  "we focused only on larger, easier-to-train lesion types" [verify verbatim before citing]. No MA, no size, no baseline.
- R0034 EyeBench-V2 (WACVW 2026; arXiv 2604.03806 v1, Sec 1-4.3 + Tables 1-3 verbatim). "Only prominent lesion
  types (i.e., Hard Exudates (EX) and Hemorrhages (HE)) were considered." U-Net AUC/PR/F1, no unenhanced row,
  13 enhancers, SSGAN-ASP and CLAHE not included; expert LPR on 157 images (per image). No VAE/compression/resolution.
- R0159 VAOT (WACVW 2026; arXiv 2511.18763 v1, Tables verbatim). Same IDRiD EX/HE protocol; MA not mentioned.
  Notes GAN translators can "attenuate subtle lesions" (no measurement).
- R0007 Tavakoli 2020 (arXiv 2004.09493): MA detection after two preprocessing methods; no unprocessed arm;
  sensitivity ~90% vs 80%; per-image; no MA contrast/retention.
- R1590 Wibowo & Erwin 2026 (IJEEEMI; abstract only): HE/AHE/CLAHE x colour on IDRiD hard exudates, U-Net Dice;
  HE lowered Dice 0.04-0.06, CLAHE n.s.; no MA.

## Compression (codec side)
- R0967 Newsom 2001 BJO (abstract only): JPEG 90/80/70% on 49 images, graders; image-level grade sensitivity
  0.38/0.50/0.65 vs 0.72 uncompressed. No lesion-level outcome -> E5 at full text (abstract-based).

## Still to read (paywalled / bot-blocked): R0215, R0833, R0651, R1184, R1880, R1700, R2090, R2679, R0988,
## R1213, R0407, R1360, R1442, R0796
