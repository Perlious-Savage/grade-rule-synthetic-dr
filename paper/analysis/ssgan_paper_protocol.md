# SSGAN-ASP paper (Wu et al., IEEE TETCI 8(1):313-326, 2024, DOI 10.1109/TETCI.2023.3301337): evaluation protocol
Read in full on IEEE Xplore (college access), 2026-12-06. Short quotes only.

## Stated
- DRIVE: 20 test samples degraded with the Shen et al. [7] model (blur, retinal artifact, light transmission
  disturbance), applied singly or combined: 7 types x 20 = 140 degraded images. Other 20 DRIVE images train the
  segmentation network. -> same design as our nb05.
- PSNR/SSIM: on the 140 degraded DRIVE images vs ground truth; PIQE on EyeQ test (200 Usable + 100 Reject) and FGADR.
- Vessel Dice: "V-GAN [53] pre-trained on the DRIVE dataset" (we train our own segmenter on DRIVE train: difference).
- DR grading: CAB-Net fine-tuned on 1742 FGADR, quadratic kappa on 100 (we did not reproduce this).
- No unenhanced (degraded-input) baseline is reported in Table II/III.
- Training: 100 epochs, lr 1e-4 then linear decay from epoch 50, 512x512, batch 2, GTX 1080 Ti; weights
  rec 1.0, str 1.0, adv 0.1, fc 0.1, idt 1.0, clr 0.1 (matches our reproduction).
- Single run; no seeds or uncertainty reported.

## Not stated (cannot be matched)
- Degradation parameters / random seeds; image resolution for PSNR/SSIM; whether PSNR/SSIM are computed inside the
  FOV or on the full frame (black background inflates or deflates PSNR depending on masking); PIQE implementation.
- Internal inconsistency: Sec. IV-C says DRIVE low-quality images came from "an image blurring approach" only.

## Useful for our paper
- Conclusion (limitation): the structure filter "tends to confuse noise and small lesions" in very low-quality
  images -> direct motivation for measuring microaneurysm retention.
- Claims "both retinal and lesion structures" are preserved (Sec. I, III-A) but lesions are never measured:
  evidence is vessel Dice, image-quality metrics and DR grading kappa only.

## Consequence for step 4
Report SSGAN-ASP as a paired gain over the degraded input (paper/analysis/psnr_gain.py), per degradation type;
compare to the paper only on relative ranking and vessel Dice, not absolute PSNR/SSIM.
