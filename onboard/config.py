"""Every setting for the onboard detector, in one place.

"Tested" means it was compared with other values on the same 781 saved frames.
Everything else is a reasonable starting point that nobody has tuned.
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Features ──────────────────────────────────────────────────────────
    dino_model_id: str = 'facebook/dinov3-vits16-pretrain-lvd1689m'
    patch: int = 16
    size: int = 608                     # 608 / 16 = a 38 x 38 grid

    @property
    def grid(self):
        assert self.size % self.patch == 0
        return self.size // self.patch

    # ── Is a patch unfamiliar? ────────────────────────────────────────────
    candidate_thresh: float = 0.12      # low on purpose, later checks clean up
    topk: int = 5

    # ── Terrain bank ──────────────────────────────────────────────────────
    bank_warmup_frames: int = 20
    bank_update_max: float = 0.20       # most unfamiliar patch learned in warm-up
    bank_trickle_max: float = 0.08      # the same limit after warm-up, much stricter
    bank_max: int = 4000
    bank_min: int = 150
    save_terrain_bank: bool = True      # saved at the end of a run, for inspection
    bank_dump_max: int = 4000

    # ── Patches to boxes ──────────────────────────────────────────────────
    min_box_area: int = 1500            # tested: 1800 starts losing the hammer
    max_box_frac: float = 0.45
    dilate_px: int = 23
    merge_gap_px: int = 30
    merge_max_expansion: float = 2.0    # stops two objects becoming one box

    # ── The six checks. Weights are rescaled, they need not add up to 1 ───
    w_appearance: float = 0.30
    w_context: float = 0.30             # tested: this is what keeps the wrench
    w_temporal: float = 0.15
    w_texture: float = 0.15
    w_geometry: float = 0.10            # tested: 0.25 helped nothing, 0 lost a hammer
    w_colour: float = 0.075

    # Keep a detection at or above this score. Tested: the only value that kept
    # every known object.
    rejection_thresh: float = 0.38

    # ── Settings for each check ───────────────────────────────────────────
    temporal_grace: int = 3             # first sightings aren't punished
    temporal_iou_match: float = 0.20
    temporal_center_frac: float = 0.12
    temporal_saturate: int = 6
    temporal_max_age: int = 8
    temporal_geometry_gate: float = 0.50

    geometry_min_side: int = 28
    geometry_sharpen_high: float = 1.6
    geometry_sharpen_low: float = 0.6   # gentle, a low shape score proves little
    no_contour_confidence: float = 0.5

    ring_frac: float = 0.35             # width of the "surroundings" band
    texture_energy_weight: float = 0.6
    texture_orient_weight: float = 0.4
    texture_energy_decades: float = 2.0
    texture_orient_chi2_scale: float = 0.5
    context_isolation_weight: float = 0.6
    context_compactness_weight: float = 0.4
    colour_reg_lambda: float = 4.0
    colour_trim_pct: float = 10.0
    colour_max_px: int = 4000

    calib_window: int = 200
    calib_min_samples: int = 30
    calib_guard_raw_floor: float = 0.60

    # ── Sky model ─────────────────────────────────────────────────────────
    trusted_region_mode: str = 'horizon_model'      # or 'fixed_bands'
    horizon_suppression: bool = True
    horizon_model_id: str = 'nvidia/segformer-b0-finetuned-ade-512-512'
    horizon_sky_class_index: int = 2                # 'sky' in ADE20K
    horizon_sky_confidence: float = 0.8
    horizon_ground_confidence: float = 0.2
    horizon_sky_overlap: float = 0.9    # drop a box that is at least this much sky
    horizon_stride: int = 3             # live only: reuse the map for 3 frames

    # ── Sky silhouettes ───────────────────────────────────────────────────
    sky_silhouette_enabled: bool = True
    sky_silhouette_min_sky_frac: float = 0.05
    sky_silhouette_dilate_patches: int = 2
    sky_silhouette_appearance_raw: float = 0.18
    sky_silhouette_dedup_iou: float = 0.3

    # ── Markers ───────────────────────────────────────────────────────────
    aruco_margin_px: int = 45

    # ── Camera position, measured from the rover model ────────────────────
    object_pos_enabled: bool = True
    camera_hfov_deg: float = 69.0
    camera_height_m: float = 0.4155
    camera_pitch_deg: float = 0.0       # level. Negative would mean tilted down
    camera_yaw_offsets_deg: dict = field(default_factory=lambda: {
        'front': 0.0,
        'left': 90.0,
        'rear': 180.0,
        'right': -90.0,
    })
    object_pos_max_range_m: float = 25.0
    object_pos_edge_margin_px: int = 4

    # ── Optional ground filter, see reject_gate.py before turning it on ───
    reject_gate_enabled: bool = False
    reject_gate_backend: str = 'mobileclip'
    reject_gate_model: str = 'MobileCLIP2-S0'
    reject_gate_pretrained: str = 'dfndr2b'
    reject_gate_margin: float = 0.20    # tested: 0.05 deleted the drill
    reject_gate_protect_above: float = 0.80
    reject_gate_object_concepts: list = field(default_factory=lambda: [
        'a photo of a manufactured object',
        'a photo of a piece of equipment',
        'a photo of a metal tool',
        'a photo of a plastic or metal container',
        'a photo of a machine on the ground',
    ])
    reject_gate_terrain_concepts: list = field(default_factory=lambda: [
        'a photo of bare rocky ground',
        'a photo of a rock',
        'a photo of sand and gravel',
        'a photo of empty sky',
        'a photo of a dusty slope',
    ])

    # ── Live mode ─────────────────────────────────────────────────────────
    camera_topics: list = field(default_factory=lambda: [
        '/cam_front/color/image_raw',
        '/cam_rear/color/image_raw',
        '/cam_left/color/image_raw',
        '/cam_right/color/image_raw',
    ])
    default_topic: str = '/cam_front/color/image_raw'
    odom_topic: str = '/odometry/filtered'
    live_stride: int = 3                # process every 3rd frame
    live_save_every: int = 3            # save every 3rd processed frame
    trail_every_odom: int = 10          # one path point per 10 odometry messages

    # ── Output ────────────────────────────────────────────────────────────
    output_dir: str = 'criss_output'
    run_log_enabled: bool = True
    run_log_name: str = 'run_log.jsonl'

    # Limits for the silhouette check. 0 means off, and they should stay off
    # unless you confirm the hammer survives.
    sky_silhouette_min_area_frac: float = 0.0
    sky_silhouette_max_aspect: float = 0.0
    sky_silhouette_min_enclosed_sides: int = 0


cfg = Config()
