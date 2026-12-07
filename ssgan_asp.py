"""SSGAN-ASP reproduction (Wu et al., IEEE TETCI 2024, DOI 10.1109/TETCI.2023.3301337).

Networks and most losses come from the authors' public code snapshot, cloned at run time:
github.com/cxxxin/ssstylegan-asp, commit c26db31 ("version 1216"). Where the snapshot disagrees with the
paper, the paper wins (each is logged in the reproducibility table):
  - structure loss L_str: green channel, and gradients reach G (the snapshot detaches the fake image,
    so its L_str never trains G)
  - colour loss L_clr: the paper's differentiable, FOV-masked channel-ratio loss (eq. 12); the snapshot's
    version casts to int and uses integer division, so it has no gradient
  - the discriminator also sees the real low-quality inputs (eq. 8; snapshot flag adv_input=False)
  - loss weights, batch size 2, Adam default betas, lr 1e-4
Details the paper does not give come from the snapshot: G and D, HFC filter (53 px, sigma 9, x4, clamp),
L_rec = 0.025 MS-SSIM + 0.975 Gaussian-weighted L1 (x200), VGG-19 relu1_1..relu5_1 with InstanceNorm,
3-scale identity L1, image pool of 50, weight decay 1e-4, kaiming init, linear lr decay from epoch 50,
epoch = min(#paired, #unpaired) batches, horizontal flips on the unpaired images.
"""
import importlib.util
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

PAPER = dict(lambda_rec=1.0, lambda_str=1.0, lambda_adv=0.1, lambda_fc=0.1, lambda_idt=1.0, lambda_clr=0.1,
             batch_size=2, lr_g=1e-4, lr_d=1e-4, betas=(0.9, 0.999), weight_decay=1e-4,
             epochs=100, decay_start=50, pool_size=50, adv_input=True, clr_eps=5e-2, clr_ratio_max=20.0)
# clr_eps: the paper gives none. Measured on real EyePACS images (5 images x 3 degradations), a perfect restoration
# costs a median 5.6 with eps=0.05 (x0.1 weight = 0.56, the scale of the other losses) but 93 with eps=0.01
# (15x larger, dominating training). The paper sets weights "according to their magnitudes", so 0.05.


_VGG19 = torchvision.models.vgg19   # the real one, captured once so repeated loads never wrap the wrapper


def load_authors_code(repo):
    """Import the snapshot's modules by file path (their generic names models/losses/utils would clash).
    Their VGG19 call uses `pretrained=True`, which current torchvision no longer takes."""
    torchvision.models.vgg19 = lambda pretrained=False, **kw: _VGG19(weights='DEFAULT' if pretrained else None, **kw)
    mods = {}
    for name in ['models', 'losses', 'HFC_Filter', 'utils']:
        spec = importlib.util.spec_from_file_location(f'ssganasp_{name}', f'{repo}/{name}.py')
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    return mods


class SeparableHFC(torch.nn.Module):
    """The snapshot's HFCFilter (replicate pad, 2-D Gaussian, ratio * (x - blur), clamp to [-1, 1]) computed as two
    1-D convolutions. The 2-D kernel is the outer product of two 1-D Gaussians, so the output is the same; at 53 px it
    is ~26x fewer operations (the 2-D version doubled the epoch time on an A100)."""

    def __init__(self, width=53, sigma=9, ratio=4.0):
        super().__init__()
        import cv2
        g = torch.tensor(cv2.getGaussianKernel(width, sigma), dtype=torch.float32)
        self.register_buffer('kv', g.view(1, 1, width, 1))
        self.register_buffer('kh', g.view(1, 1, 1, width))
        self.pad, self.ratio = width // 2, ratio

    def forward(self, x):
        c = x.shape[1]
        low = F.pad(x, (self.pad,) * 4, mode='replicate')
        low = F.conv2d(low, self.kv.expand(c, 1, -1, -1), groups=c)
        low = F.conv2d(low, self.kh.expand(c, 1, -1, -1), groups=c)
        return (self.ratio * (x - low)).clamp(-1.0, 1.0)


def color_loss(x, y, mask, eps, ratio_max):
    """Paper eq. 12 on [0,1] images: squared sum of |channel-ratio differences| between input x and output y,
    averaged over the field of view. ponytail: eps and the ratio cap keep near-black pixels from exploding;
    both are logged reproducibility choices."""
    def ratios(im):
        r, g, b = im.clamp(0, 1).unbind(1)
        return [(p / (q + eps)).clamp(max=ratio_max) for p, q in [(r, g), (r, b), (g, b)]]
    d = sum((a - b).abs() for a, b in zip(ratios(x), ratios(y))) ** 2
    m = mask[:, 0]
    return (d * m).sum() / m.sum().clamp(min=1)


class SSGANASP:
    """One training step = Algorithm 1 of the paper: a D update, then one G update on both branches."""

    def __init__(self, repo, device='cuda', use_str=True, use_clr=True, **overrides):
        self.cfg = {**PAPER, **overrides, 'use_str': use_str, 'use_clr': use_clr}
        self.device = torch.device(device)
        m = load_authors_code(repo)
        self.G = m['models'].Generator(conv_dim=32, norm_fun='InstanceNorm', act_fun='LeakyReLU',
                                       use_sn=False).to(self.device)
        self.D = m['models'].Discriminator(conv_dim=32, norm_fun='InstanceNorm', act_fun='LeakyReLU',
                                           use_sn=True, adv_loss_type='rals').to(self.device)
        for net in (self.G, self.D):
            net.apply(_kaiming)
        c = self.cfg
        self.opt_g = torch.optim.Adam(self.G.parameters(), c['lr_g'], betas=c['betas'], weight_decay=c['weight_decay'])
        self.opt_d = torch.optim.Adam(self.D.parameters(), c['lr_d'], betas=c['betas'], weight_decay=c['weight_decay'])
        decay = lambda ep: max(0.0, 1.0 - max(0, ep + 1 - c['decay_start']) / (c['epochs'] - c['decay_start']))
        self.sched = [torch.optim.lr_scheduler.LambdaLR(o, decay) for o in (self.opt_g, self.opt_d)]
        L = m['losses']
        if self.device.type == 'cuda':
            self.rec = L.MS_SSIM_L1_LOSS(cuda_dev=self.device.index or 0)
        else:  # ponytail: CPU smoke tests only; the class hard-codes .cuda()
            orig, torch.Tensor.cuda = torch.Tensor.cuda, lambda t, *a, **k: t
            try:
                self.rec = L.MS_SSIM_L1_LOSS()
            finally:
                torch.Tensor.cuda = orig
        self.fc = L.PerceptualLoss()
        self.idt = L.IdentityLoss()
        self.gan = L.GANLoss('rals')
        self.hfc = SeparableHFC(53, sigma=9, ratio=4.0).to(self.device)   # = snapshot's HFCFilter(53, nsig=9)
        self.pool = m['utils'].ImagePool(c['pool_size'])
        self.epoch = 0

    def step(self, lq_p, hq_p, mask_p, lq_u, hq_u, mask_u, les_p=None):
        """Tensors in [-1, 1] (masks in {0, 1}); returns the loss values. les_p: GT lesion masks of the paired
        images for subclasses (LA-SSGAN), ignored here."""
        c = self.cfg
        keep = lambda out, inp, mask: torch.where(mask > 0, out, inp)   # outside the FOV = input, as add_mask does
        fake_p = keep(self.G(lq_p)[0], lq_p, mask_p)
        fake_u = keep(self.G(lq_u)[0], lq_u, mask_u)

        self.opt_d.zero_grad(set_to_none=True)
        real_preds = self.D(hq_u)
        d_loss = self.gan(real_preds, self.D(self.pool.query(fake_u).detach()), None, for_discriminator=True)
        if c['adv_input']:
            d_loss = d_loss + self.gan(real_preds, self.D(lq_u), None, for_discriminator=True)
        d_loss.sum().backward()
        self.opt_d.step()

        self.opt_g.zero_grad(set_to_none=True)
        losses = {
            'rec': c['lambda_rec'] * self.rec(fake_p, hq_p).sum(),
            'str': c['lambda_str'] * F.l1_loss(self.hfc(fake_p[:, 1:2]), self.hfc(hq_p[:, 1:2])) if c['use_str'] else 0,
            'adv': c['lambda_adv'] * self.gan(self.D(hq_u), self.D(fake_u), None, for_discriminator=False).sum(),
            'fc': c['lambda_fc'] * self.fc((fake_u + 1) / 2, (lq_u + 1) / 2),
            'idt': c['lambda_idt'] * self.idt(self.G(hq_u)[0], hq_u),
            'clr': c['lambda_clr'] * color_loss((lq_u + 1) / 2, (fake_u + 1) / 2, mask_u, c['clr_eps'],
                                                c['clr_ratio_max']) if c['use_clr'] else 0,
            **self.extra_losses(fake_p, hq_p, les_p),
        }
        g_loss = sum(losses.values())
        g_loss.backward()
        self.opt_g.step()
        val = lambda v: v.item() if torch.is_tensor(v) else float(v)
        return {'d': val(d_loss.sum()), 'g': val(g_loss), **{k: val(v) for k, v in losses.items()}}

    def extra_losses(self, fake_p, hq_p, les_p):
        return {}

    def end_epoch(self):
        self.epoch += 1
        for s in self.sched:
            s.step()

    def state(self):
        return {'G': self.G.state_dict(), 'D': self.D.state_dict(), 'opt_g': self.opt_g.state_dict(),
                'opt_d': self.opt_d.state_dict(), 'sched': [s.state_dict() for s in self.sched],
                'epoch': self.epoch, 'cfg': self.cfg}

    def load(self, st):
        self.G.load_state_dict(st['G'])
        self.D.load_state_dict(st['D'])
        self.opt_g.load_state_dict(st['opt_g'])
        self.opt_d.load_state_dict(st['opt_d'])
        for s, ss in zip(self.sched, st['sched']):
            s.load_state_dict(ss)
        self.epoch = st['epoch']

    @torch.no_grad()
    def enhance(self, imgs_uint8, masks, batch=8):
        """RGB uint8 HxWx3 images -> enhanced uint8 images (outside the FOV left as input)."""
        self.G.eval()
        out = []
        for i in range(0, len(imgs_uint8), batch):
            x = torch.as_tensor(np.stack(imgs_uint8[i:i + batch])).permute(0, 3, 1, 2).float().div(127.5).sub(1)
            mk = torch.as_tensor(np.stack(masks[i:i + batch]))[:, None].float()
            x, mk = x.to(self.device), mk.to(self.device)
            y = torch.where(mk > 0, self.G(x)[0], x)
            out += list(((y + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
        self.G.train()
        return out


def load_enhancer(repo, g_path, device='cuda'):
    """Frozen generator from G_final.pt -> enhance(imgs_uint8, masks), without building D, VGG or the losses."""
    m = SSGANASP.__new__(SSGANASP)
    m.device = torch.device(device)
    m.G = load_authors_code(repo)['models'].Generator(conv_dim=32, norm_fun='InstanceNorm', act_fun='LeakyReLU',
                                                      use_sn=False).to(m.device)
    m.G.load_state_dict(torch.load(g_path, map_location=m.device))
    return m.enhance


def _kaiming(m):
    """The snapshot's init_weights('kaiming'): conv/linear weights kaiming-normal, biases 0, norm weights ~N(1, 0.02)."""
    name = m.__class__.__name__
    if hasattr(m, 'weight') and m.weight is not None and ('Conv' in name or 'Linear' in name):
        torch.nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if getattr(m, 'bias', None) is not None:
            torch.nn.init.zeros_(m.bias)
    elif ('BatchNorm2d' in name or 'InstanceNorm2d' in name) and getattr(m, 'weight', None) is not None:
        torch.nn.init.normal_(m.weight, 1.0, 0.02)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)


def to_tensor(imgs_uint8, masks, device, flip=False):
    """Batch of RGB uint8 images + masks -> [-1,1] tensor and {0,1} mask tensor (optional joint h-flip)."""
    x = torch.as_tensor(np.stack(imgs_uint8)).permute(0, 3, 1, 2).float().div(127.5).sub(1)
    mk = torch.as_tensor(np.stack(masks))[:, None].float()
    if flip:
        f = torch.rand(len(x)) < 0.5
        x[f], mk[f] = x[f].flip(-1), mk[f].flip(-1)
    return x.to(device, non_blocking=True), mk.to(device, non_blocking=True)


def train(model, paired, unpaired_lq, unpaired_hq, ckpt_dir, log_path, seed=0, save_every=5, on_epoch=None):
    """paired: list of (lq_uint8, hq_uint8, mask[, lesion masks HxWxK uint8 or None]); unpaired_*: lists of
    (img_uint8, mask).
    Resumes from ckpt_dir/last.pt if present. epoch = min(#paired, #unpaired LQ) // batch steps."""
    bs = model.cfg['batch_size']
    last = os.path.join(ckpt_dir, 'last.pt')
    os.makedirs(ckpt_dir, exist_ok=True)
    if os.path.exists(last):
        model.load(torch.load(last, map_location=model.device, weights_only=False))
    steps = min(len(paired), len(unpaired_lq)) // bs
    n_les = next((p[3].shape[2] for p in paired if len(p) > 3 and p[3] is not None), None)   # LA-SSGAN only
    rng = random.Random(seed + model.epoch)
    torch.manual_seed(seed + model.epoch)
    t0 = time.time()
    while model.epoch < model.cfg['epochs']:
        pi, li = rng.sample(range(len(paired)), steps * bs), rng.sample(range(len(unpaired_lq)), steps * bs)
        hi = [rng.randrange(len(unpaired_hq)) for _ in range(steps * bs)]
        sums = {}
        for s in range(steps):
            b = slice(s * bs, (s + 1) * bs)
            lq_p, _ = to_tensor([paired[i][0] for i in pi[b]], [paired[i][2] for i in pi[b]], model.device)
            hq_p, mask_p = to_tensor([paired[i][1] for i in pi[b]], [paired[i][2] for i in pi[b]], model.device)
            lq_u, mask_u = to_tensor([unpaired_lq[i][0] for i in li[b]], [unpaired_lq[i][1] for i in li[b]],
                                     model.device, flip=True)
            hq_u, _ = to_tensor([unpaired_hq[i][0] for i in hi[b]], [unpaired_hq[i][1] for i in hi[b]],
                                model.device, flip=True)
            les_p = None
            if n_les:                              # LA-SSGAN: GT lesion masks, zeros + flag for pairs without them
                ls = [paired[i][3] for i in pi[b]]
                m = np.stack([l if l is not None else np.zeros(tuple(lq_p.shape[2:]) + (n_les,), np.uint8) for l in ls])
                les_p = (torch.as_tensor(m).permute(0, 3, 1, 2).float().div(255).to(model.device),
                         torch.tensor([l is not None for l in ls], device=model.device))
            for k, v in model.step(lq_p, hq_p, mask_p, lq_u, hq_u, mask_u, les_p).items():
                sums[k] = sums.get(k, 0.0) + v
        model.end_epoch()
        row = {'epoch': model.epoch, 'minutes': round((time.time() - t0) / 60, 1),
               'lr_g': model.opt_g.param_groups[0]['lr'], **{k: v / steps for k, v in sums.items()}}
        with open(log_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(row, flush=True)
        if model.epoch % save_every == 0 or model.epoch == model.cfg['epochs']:
            torch.save(model.state(), last + '.tmp')
            os.replace(last + '.tmp', last)
        if on_epoch:
            on_epoch(model)
    return model
