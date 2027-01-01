"""Stage 1: turn each crop into a MobileCLIP fingerprint and drop background.

A crop is dropped when it matches a description like "empty blue sky" closely
enough. The reason is written to the manifest and no file is deleted.
"""
import os

import numpy as np

from config import cfg
import s0_ingest

_STATE = {}


def _load_model():
    if 'model' in _STATE:
        return _STATE
    try:
        import open_clip
        import torch
    except ImportError as e:
        raise SystemExit(f'[encode] needs torch and open_clip_torch ({e})')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.clip_model, pretrained=cfg.clip_pretrained)
    _STATE.update(model=model.to(device).eval(), preprocess=preprocess,
                  tokenizer=open_clip.get_tokenizer(cfg.clip_model),
                  device=device)
    print(f'[encode] {cfg.clip_model} ready on {device}')
    return _STATE


def encode_texts(texts):
    import torch
    st = _load_model()
    with torch.no_grad():
        e = st['model'].encode_text(st['tokenizer'](list(texts)).to(st['device']))
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def encode_images(images):
    import torch
    st = _load_model()
    with torch.no_grad():
        batch = torch.stack([st['preprocess'](im) for im in images])
        e = st['model'].encode_image(batch.to(st['device']))
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def run(run_name):
    from PIL import Image
    rows = s0_ingest.load_manifest(run_name)
    concepts = encode_texts(cfg.reject_concepts)
    embs = np.zeros((len(rows), concepts.shape[1]), dtype=np.float32)

    # Clear old answers first. Running this stage twice on one manifest used to
    # crash on a reject_reason left over from the first time.
    for row in rows:
        row.update(reject=None, reject_best_concept=None, reject_best_sim=None,
                   reject_reason=None if row['status'] == 'ok'
                   else 'missing_crop')

    todo = [i for i, r in enumerate(rows) if r['status'] == 'ok']
    encoded = []
    for start in range(0, len(todo), max(1, cfg.encode_batch_size)):
        images, idx = [], []
        for i in todo[start:start + max(1, cfg.encode_batch_size)]:
            try:
                images.append(Image.open(rows[i]['crop_path']).convert('RGB'))
                idx.append(i)
            except OSError as exc:
                rows[i]['reject_reason'] = f'unreadable_crop: {exc!r}'
        if images:
            embs[idx] = encode_images(images)
            encoded += idx

    for i in encoded:
        sims = concepts @ embs[i]
        best = int(np.argmax(sims))
        is_bg = float(sims[best]) >= cfg.reject_threshold
        rows[i].update(
            reject=is_bg,
            reject_reason=cfg.reject_concepts[best] if is_bg else None,
            reject_best_concept=cfg.reject_concepts[best],
            reject_best_sim=round(float(sims[best]), 4))

    np.save(os.path.join(s0_ingest.run_dir(run_name), 'embeddings.npy'), embs)
    s0_ingest.save_manifest(rows, run_name)
    n_rej = sum(1 for r in rows if r['reject'])
    print(f'[reject] {n_rej} of {len(encoded)} crops are background, '
          f'{len(encoded) - n_rej} left')
    if len(encoded) < len(todo):
        print(f'[reject] WARNING: {len(todo) - len(encoded)} crops could not '
              f'be opened')
    return rows
