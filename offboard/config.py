"""Every setting for the offboard half, in one place."""
import os
from dataclasses import dataclass


@dataclass
class OffboardConfig:
    work_dir: str = 'offboard_output'

    # ── Stage 1: drop obvious background ──────────────────────────────────
    clip_model: str = 'MobileCLIP-S1'
    clip_pretrained: str = 'datacompdr'
    encode_batch_size: int = 16
    reject_concepts: tuple = (
        'a photo of empty blue sky',
        'a photo of bare rocky ground',
        'a photo of sandy terrain',
        'a photo of a shadow on the ground',
        'a photo of a distant hillside slope',
        'a photo of blurry out-of-focus terrain',
        'a photo of a grey ArUco fiducial marker mounted on a thin metal post',
        'a photo of part of a rover chassis',
    )
    # Raised from 0.24, which threw away a power drill.
    reject_threshold: float = 0.26

    # ── Stage 2: merge sightings of the same object ───────────────────────
    # With a position for both crops they must be close, and look alike.
    dedup_object_radius_m: float = 1.5
    dedup_object_radius_per_m: float = 0.15     # positions get worse with range
    dedup_truncated_radius_mult: float = 2.0
    dedup_confirm_threshold: float = 0.80
    # Without positions: the rover must not have moved far, and the crops must
    # look more alike.
    dedup_threshold: float = 0.88
    dedup_max_dist_m: float = 3.0
    # How strongly "too far apart" counts against a merge. Not tuned.
    dedup_far_penalty: float = 0.20

    # Which crop represents the object
    pick_w_sharpness: float = 0.6
    pick_w_confidence: float = 0.4
    alternates_per_cluster: int = 2

    # ── Stage 3: cut the crop closer to the object ────────────────────────
    tighten_enabled: bool = True
    tighten_backend: str = 'auto'               # 'auto', 'edgesam' or 'sam2'
    edgesam_checkpoint: str = os.environ.get(
        'EDGESAM_CHECKPOINT', 'checkpoints/edge_sam_3x.pth')
    edgesam_model_type: str = 'edge_sam'
    sam2_checkpoint: str = os.environ.get(
        'SAM2_CHECKPOINT', 'checkpoints/sam2_hiera_base_plus.pt')
    sam2_model_cfg: str = 'sam2_hiera_b+.yaml'
    tighten_pad_frac: float = 0.08

    # ── Stage 4: name and describe with Gemini ────────────────────────────
    vlm_model: str = 'gemini-flash-lite-latest'
    vlm_send_alternates: bool = True
    # Ask again before dismissing something. Answers vary from call to call.
    report_reverify_dismissed: bool = True
    report_checkpoint_every: int = 10

    # Wait between calls. It shrinks while calls succeed and grows when the
    # free tier says "too many requests".
    pacing_start_s: float = 4.5
    pacing_min_s: float = 2.5
    pacing_max_s: float = 15.0
    pacing_decay: float = 0.9
    pacing_decay_after: int = 8
    pacing_backoff: float = 1.6


cfg = OffboardConfig()
