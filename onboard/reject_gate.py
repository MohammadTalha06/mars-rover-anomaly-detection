"""Optional last filter that drops crops MobileCLIP thinks are just ground.

OFF by default. With a margin of 0.05 it deleted the drill and the gold
cylinder. 0.20 lost nothing real in testing, but nobody has measured how much
junk it removes. Very confident detections are always kept.
"""
from config import cfg

_state = {'tried': False, 'model': None, 'tokenizer': None,
          'preprocess': None, 'text_feats': None, 'device': None,
          'error': None, 'n_object': 0}


def available():
    return bool(cfg.reject_gate_enabled and _state['model'] is not None)


def load(device='cpu', log=None):
    if _state['tried']:
        return available()
    _state['tried'] = True
    if not cfg.reject_gate_enabled:
        return False

    backend = cfg.reject_gate_backend
    if backend != 'mobileclip':
        _state['error'] = f'unknown reject_gate_backend: {backend!r}'
        if log:
            log.warn('reject_gate', _state['error'])
        return False

    try:
        import open_clip
        import torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            cfg.reject_gate_model, pretrained=cfg.reject_gate_pretrained,
            device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(cfg.reject_gate_model)

        prompts = (list(cfg.reject_gate_object_concepts)
                   + list(cfg.reject_gate_terrain_concepts))
        with torch.no_grad():
            tf = model.encode_text(tokenizer(prompts).to(device))
            tf = tf / tf.norm(dim=-1, keepdim=True)

        _state.update(model=model, tokenizer=tokenizer,
                      preprocess=preprocess, text_feats=tf, device=device,
                      n_object=len(cfg.reject_gate_object_concepts))
        if log:
            log.event('reject_gate_loaded', backend=backend,
                      model=cfg.reject_gate_model,
                      pretrained=cfg.reject_gate_pretrained,
                      margin=cfg.reject_gate_margin)
        return True
    except Exception as exc:
        _state['error'] = f'{type(exc).__name__}: {exc}'
        if log:
            log.warn('reject_gate',
                     f'unavailable, gate stays OFF ({_state["error"]})')
        return False


def score_crop(image_pil, bbox):
    if not available():
        return None
    try:
        import torch
        x1, y1, x2, y2 = bbox
        crop = image_pil.crop((x1, y1, x2, y2))
        if min(crop.size) < 224:
            s = 224.0 / min(crop.size)
            crop = crop.resize((max(224, int(crop.size[0] * s)),
                                max(224, int(crop.size[1] * s))))
        tensor = _state['preprocess'](crop).unsqueeze(0).to(_state['device'])
        with torch.no_grad():
            f = _state['model'].encode_image(tensor)
            f = f / f.norm(dim=-1, keepdim=True)
            sims = (f @ _state['text_feats'].T).squeeze(0)
        n = _state['n_object']
        return float(sims[:n].max()), float(sims[n:].max())
    except Exception:
        return None


def filter_detections(dets, image_pil, log=None):
    if not available():
        for d in dets:
            d['reject_gate'] = None
        return list(dets), []

    kept, dropped = [], []
    for d in dets:
        scored = score_crop(image_pil, d['bbox'])
        if scored is None:
            d['reject_gate'] = None
            kept.append(d)
            continue
        obj_s, terr_s = scored
        margin = terr_s - obj_s
        would_drop = margin > cfg.reject_gate_margin
        protected = d.get('confidence', 0.0) >= cfg.reject_gate_protect_above
        d['reject_gate'] = {
            'object_score': round(obj_s, 4),
            'terrain_score': round(terr_s, 4),
            'margin': round(margin, 4),
            'would_drop': would_drop,
            'protected': bool(protected),
            'backend': cfg.reject_gate_backend,
        }
        if would_drop and not protected:
            dropped.append(d)
        else:
            kept.append(d)

    if dropped and log:
        log.event('reject_gate_dropped', n=len(dropped),
                  margins=[d['reject_gate']['margin'] for d in dropped])
    return kept, dropped
