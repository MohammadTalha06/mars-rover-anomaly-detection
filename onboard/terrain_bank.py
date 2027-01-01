"""The memory of what normal ground looks like.

It is a pile of feature vectors from patches of terrain. A new patch is scored
by how far it is from its closest matches in the pile.

For the first `bank_warmup_frames` frames it only learns. After that it accepts
new patches only if they already look very normal, so slow changes in light are
absorbed but an object in view for a long time is not.
"""
import torch

from config import cfg


class TerrainBank:
    def __init__(self, dim, device):
        self.device = device
        self.vectors = torch.zeros((0, dim), device=device)
        self.frames_seen = 0
        self.frozen = False

    def end_frame(self):
        self.frames_seen += 1
        if not self.frozen and self.frames_seen >= cfg.bank_warmup_frames:
            self.frozen = True
            mode = (f'TRICKLING (updates admitted below {cfg.bank_trickle_max})'
                    if cfg.bank_trickle_max > 0 else 'HARD FROZEN (no more updates)')
            print(f'[Bank] warmup done after {self.frames_seen} frames '
                  f'({self.count} vectors) — now {mode}')

    def add(self, feats):
        feats = feats.detach()
        if feats.shape[0] == 0:
            return
        self.vectors = torch.cat([self.vectors, feats], dim=0)
        if self.vectors.shape[0] > cfg.bank_max:
            self.vectors = self.vectors[-cfg.bank_max:]

    def maybe_add(self, feats, scores):
        if feats.shape[0] == 0:
            return
        if not self.frozen:
            self.add(feats[scores < cfg.bank_update_max])
        elif cfg.bank_trickle_max > 0:
            self.add(feats[scores < cfg.bank_trickle_max])

    def ready(self):
        return self.vectors.shape[0] >= cfg.bank_min

    @property
    def count(self):
        return self.vectors.shape[0]

    def score(self, query):
        """Distance to the average of the top-k matches. 0 = seen before, higher = unfamiliar."""
        sims = query @ self.vectors.T
        k = min(cfg.topk, self.vectors.shape[0])
        top, _ = sims.topk(k, dim=1)
        return 1.0 - top.mean(dim=1)

    def dump(self, path, camera=None):
        """Save the bank so a run can be inspected later."""
        import numpy as np
        vecs = self.vectors
        if vecs.shape[0] == 0:
            return None
        if vecs.shape[0] > cfg.bank_dump_max:
            vecs = vecs[-cfg.bank_dump_max:]
        np.savez_compressed(
            path,
            vectors=vecs.detach().cpu().numpy().astype('float16'),
            camera=str(camera or ''),
            frames_seen=int(self.frames_seen),
            frozen=bool(self.frozen),
            total_before_cap=int(self.vectors.shape[0]),
            bank_update_max=float(cfg.bank_update_max),
            bank_trickle_max=float(cfg.bank_trickle_max),
            bank_warmup_frames=int(cfg.bank_warmup_frames),
        )
        return path
