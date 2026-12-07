"""Mitigation: fine-tune the SDXL VAE decoder on fundus images so microaneurysms survive the 512 px round trip.

Encoder frozen (latents unchanged, so a diffusion model trained on stock latents still works); decoder trained with
  L = mean(w * |x_hat - x|) + LAMBDA_HF * |HF(g_hat) - HF(g)|
where w = 1 + LESION_W inside dilated expert MA masks, g = green channel, HF(g) = g - GaussianBlur(g) (an
SSGAN-ASP-style structure term on the green channel).

Train: IDRiD train + DDR train/valid. Test: IDRiD test + DDR test (never seen in training). Reports, on test MAs,
the same lost rate as ma_codec_study.py for the stock and the tuned decoder, plus a false-dot check (contrast at
lesion-free spots must not rise) and global PSNR.

Run (GPU VM, kaggle auth): python decoder_finetune.py --work /content/work --out /content/out_ft
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy import ndimage

import ma_codec_study as mc

SIZE, STEPS, BATCH, LR = 512, 3000, 2, 1e-5
KL_W = 1e-6       # only used with --train-encoder: keeps the latent close to a Gaussian, as in SD VAE training
TRAIN_ENCODER = False
LESION_W, LAMBDA_HF = 10.0, 1.0


def hf(g, k=9, sigma=3.0):
    import torch
    import torch.nn.functional as F
    ax = torch.arange(k, device=g.device) - k // 2
    w = torch.exp(-ax.float() ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    blur = F.conv2d(F.conv2d(g, w.view(1, 1, 1, k), padding=(0, k // 2)), w.view(1, 1, k, 1), padding=(k // 2, 0))
    return g - blur


def to_t(imgs):
    import torch
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1


def main(work, out):
    import torch
    os.makedirs(out, exist_ok=True)
    data = mc.prepare_data(work)
    train = [d for d in data if d['split'] != 'test']
    test = [d for d in data if d['split'] == 'test']
    print(f'train {len(train)} images, test {len(test)} images', flush=True)

    # 512 px training tensors + lesion weight maps (MA dilated by 2 px at 1024 -> ~1 px at 512)
    x_tr = [mc.down(d['img'], SIZE) for d in train]
    w_tr = [1 + LESION_W * (mc.down(ndimage.binary_dilation(d['ma'], iterations=2).astype(np.uint8) * 255, SIZE) > 0)
            for d in train]

    vae = mc.load_vae('AutoencoderKL', 'stabilityai/sdxl-vae', None)
    vae.requires_grad_(False)
    vae.decoder.requires_grad_(True)
    if TRAIN_ENCODER:                       # the latent itself must keep the MA; breaks compatibility with stock latents
        vae.requires_grad_(True)
    vae.enable_gradient_checkpointing()
    params = [p for p in vae.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    vae.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        idx = rng.integers(0, len(x_tr), BATCH)
        flip = rng.random() < 0.5
        xs = [x_tr[i][:, ::-1] if flip else x_tr[i] for i in idx]
        ws = [w_tr[i][:, ::-1] if flip else w_tr[i] for i in idx]
        x = to_t([np.ascontiguousarray(a) for a in xs])
        w = torch.from_numpy(np.stack([np.ascontiguousarray(a) for a in ws])).float().cuda()[:, None]
        with torch.set_grad_enabled(TRAIN_ENCODER):
            post = vae.encode(x).latent_dist
            z = post.sample() if TRAIN_ENCODER else post.mode()
        y = vae.decode(z).sample
        loss = (w * (y - x).abs()).mean() + LAMBDA_HF * (hf(y[:, 1:2]) - hf(x[:, 1:2])).abs().mean()
        if TRAIN_ENCODER:
            # SD weights KL 1e-6 against a pixel loss SUMMED over the image; ours is a mean, so divide by the pixel count
            loss = loss + KL_W * post.kl().mean() / x[0].numel()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 250 == 0 or step == 1:
            print(f'step {step}/{STEPS} loss {loss.item():.4f} ({(time.time() - t0) / step:.2f} s/step)', flush=True)
    vae.eval()
    torch.save((vae if TRAIN_ENCODER else vae.decoder).state_dict(), f'{out}/sdxl_{"vae" if TRAIN_ENCODER else "decoder"}_fundus.pt')

    # evaluation on held-out test images: stock vs tuned decoder at 512 px
    regions = [mc.ma_regions(d['ma'], d['lesions'], d['fov']) for d in test]
    base = [mc.ma_stats(d['img'][..., 1].astype(np.float32), r) for d, r in zip(test, regions)]
    vis = [(b[:, 0] > 0) & (b[:, 2] >= 1) for b in base]
    # false-dot check: the same MA shapes shifted 60 px to lesion-free FOV spots
    fake = [mc.ma_regions(np.roll(d['ma'], 60, axis=1) & d['fov'] & ~ndimage.binary_dilation(d['lesions'], iterations=8),
                          d['lesions'], d['fov']) for d in test]

    stock = mc.load_vae('AutoencoderKL', 'stabilityai/sdxl-vae', None)
    rows, summ = [], []
    tuned = 'sdxl-vae@512 fundus-encoder+decoder' if TRAIN_ENCODER else 'sdxl-vae@512 fundus-decoder'
    for name, model in [('sdxl-vae@512 stock', stock), (tuned, vae)]:
        lost, n, fake_c, psnr = 0, 0, [], []
        for d, r, b, v, fr, y in zip(test, regions, base, vis, fake,
                                     mc.vae_roundtrip(model, (d['img'] for d in test), SIZE)):
            a = mc.ma_stats(y[..., 1].astype(np.float32), r)
            ret = a[v, 0] / b[v, 0]
            lost += int((ret < mc.LOST_RETENTION).sum()); n += int(v.sum())
            rows += [(name, d['dataset'], d['name'], float(q)) for q in ret]
            fake_c += list(mc.ma_stats(y[..., 1].astype(np.float32), fr)[:, 0] -
                           mc.ma_stats(d['img'][..., 1].astype(np.float32), fr)[:, 0])
            m = d['fov']
            mse = ((y[m].astype(np.float32) - d['img'][m].astype(np.float32)) ** 2).mean()
            psnr.append(10 * np.log10(255 ** 2 / max(mse, 1e-6)))
        summ.append({'decoder': name, 'test_ma': n, 'lost_rate': lost / max(n, 1),
                     'median_retention': float(np.median([q for (nm, _, _, q) in rows if nm == name])),
                     'fake_spot_contrast_change': float(np.mean(fake_c)), 'psnr_fov': float(np.mean(psnr))})
        print(summ[-1], flush=True)
    pd.DataFrame(rows, columns=['decoder', 'dataset', 'image', 'retention']).to_csv(f'{out}/per_ma_ft.csv', index=False)
    pd.DataFrame(summ).to_csv(f'{out}/summary_ft.csv', index=False)
    open(f'{out}/DONE', 'w').write('ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='/content/work')
    ap.add_argument('--out', default='/content/out_ft')
    ap.add_argument('--train-encoder', action='store_true')
    a = ap.parse_args()
    TRAIN_ENCODER = a.train_encoder
    main(a.work, a.out)
