from copy import deepcopy
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from motionbench.camera import fit_camera, fit_similarity
from motionbench.containers import Reading, Reference
from motionbench.instrument import background_points, reading_from_tracks
from motionbench.metrics.instruction_rules import event_happens, lr_outcome, moved, nothing_holds
from moplan.artifact_identity import digest
from scripts import motion_plan as mp
from scripts.control import reward as rw


def camera_case(scale=1.2, angle=25.0, motion=(0.0, 0.0)):
    masks = np.zeros((1, 256, 448), bool)
    masks[0, 170:186, 315:333] = True
    pos0 = rw.mask_centroids(masks)
    points, kind = background_points(masks)
    theta = np.radians(angle)
    matrix = scale * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = np.array([224.0, 128.0])
    translation = center - matrix @ center + [12, -7]
    tracks = np.stack((points, points @ matrix.T + translation))
    centroid = np.stack((pos0, (pos0 + motion) @ matrix.T + translation))
    visible = np.ones(tracks.shape[:2], bool)
    reading = reading_from_tracks(np.array([0.0, 1.0]), centroid, np.ones((2, 1)) * masks.sum(),
                                  tracks, visible, kind, 1.0)
    return masks, points, kind, tracks, visible, centroid, reading


@pytest.mark.parametrize("motion", [(0.0, 0.0), (40.0, 0.0), (0.0, -30.0)])
def test_inverse_camera_matches_reading_reward_and_analysis(motion):
    from scripts.motionbench.camera_patterns import series

    masks, points, kind, tracks, visible, centroid, reading = camera_case(motion=motion)
    expected = np.array(motion)
    np.testing.assert_allclose(reading.compensated()[0, 1], expected, atol=1e-10)
    assert moved(reading, 0) == (np.linalg.norm(expected) >= 16)
    assert lr_outcome(reading, 0) == ("right" if motion[0] else "none" if not motion[1] else "other")
    owner = np.where(kind == 0, -1, -2)
    scene = rw.build_scene(points, owner, [0], masks, tracks, visible, np.array([0., 1.]), 1., fps=1.,
                           object_disp=centroid - centroid[:1], object_ok=np.ones((2, 1), bool),
                           object_times=np.array([0., 1.]), object_pos0=centroid[0])
    np.testing.assert_allclose(scene["real"][0, 0], expected, atol=1e-5)
    result = rw.score(scene, tracks, visible, np.array([0., 1.]), object_disp=centroid-centroid[:1],
                      object_ok=np.ones((2, 1), bool), object_times=np.array([0., 1.]))
    assert result["reward"] == pytest.approx(1.0)
    analysis = series(reading.times, reading.disp, reading.ok, reading.pos0, reading.bg_disp, reading.bg_ok, masks, ["actor"])
    assert analysis["rec"]["obj_peak"] == pytest.approx(np.linalg.norm(expected), abs=1e-8)


def test_similarity_rejects_missing_and_degenerate_background():
    _, points, _, tracks, _, _, _ = camera_case()
    assert fit_similarity(points[:7], tracks[1, :7])[0] is None
    assert fit_similarity(np.ones((10, 2)), np.ones((10, 2)))[0] is None
    fit, _, _ = fit_camera(points[:7], (tracks[:, :7] - tracks[:1, :7]).transpose(1, 0, 2), np.ones((7, 2), bool))
    assert np.isnan(fit[1, 0])


def test_similarity_trims_outliers_and_refits():
    rng = np.random.default_rng(17)
    points = rng.uniform(0, 400, (100, 2))
    destination = 1.1 * points + [20, -15]
    destination[-10:] += rng.normal(0, 60, (10, 2))
    affine, count = fit_similarity(points, destination)
    assert 60 <= count < 100
    np.testing.assert_allclose(affine, [[1.1, 0, 20], [0, 1.1, -15]], atol=1e-10)


def test_missing_camera_does_not_count_as_static():
    masks, _, kind, tracks, visible, centroid, _ = camera_case()
    visible[1] = False
    reading = reading_from_tracks(np.array([0., 1.]), centroid, np.ones((2, 1)) * masks.sum(), tracks, visible, kind, 1.)
    assert not reading.compensated_ok.any()
    assert event_happens(reading, 0, "slides") is None
    assert nothing_holds(reading, 0, "does not move") is None
    assert lr_outcome(reading, 0) is None


def test_unscorable_reward_is_excluded_from_aggregation():
    from scripts.control.score_generated import summarise

    masks, points, kind, tracks, visible, _, _ = camera_case()
    owner = np.where(kind == 0, -1, -2)
    scene = rw.build_scene(points, owner, [], masks[:0], tracks, visible, np.array([0., 1.]), 1., fps=1.)
    visible[1] = False
    result = rw.score(scene, tracks, visible, np.array([0., 1.]))
    assert result["reward"] is None and result["scorable"] is False
    summary = summarise([result])
    assert summary["n"] == 0 and summary["unscorable"] == 1 and summary["reward"] is None


def test_camera_roundtrip_and_legacy_rejection(tmp_path):
    *_, reading = camera_case(motion=(40, 0))
    ref = Reference(reading, np.array([True]), np.array([False]))
    path = tmp_path / "reading.npz"
    ref.to_npz(path)
    loaded = Reference.from_npz(path).reading
    np.testing.assert_allclose(loaded.compensated(), reading.compensated())
    with np.load(path) as source:
        old = {key: source[key] for key in source.files if not key.startswith("camera_")}
    np.savez(path, **old)
    with pytest.raises(ValueError, match="remeasure"):
        Reading.from_npz(path)


def test_exact_known_anchor_after_unknown():
    masks = np.ones((1, 8, 8), bool)
    affine = np.repeat(mp.IDENTITY[None, None], 3, axis=1)
    affine[0, :, 0, 2] = [10, 20, 30]
    plan = mp.from_instance_affines("test", masks, affine, [1., 2., 3.])
    obj = plan.objects[0]
    obj.known[:] = [False, True, True]
    value, known = mp.affine_at(obj, plan.anchors, 2.)
    assert known and value[0, 2] == 20
    assert not mp.affine_at(obj, plan.anchors, 1.5)[1]
    assert not mp.affine_at(obj, plan.anchors, 1.)[1]
    assert not mp.affine_at(obj, plan.anchors, 4.)[1]


def test_cache_identity_and_requested_ids(tmp_path):
    from scripts.inference_cache_guard import bind_work, missing_ids

    identity = {"frames": 37, "rows": [{"sample_id": "wanted", "caption": "falls"}], "image": "a"}
    bind_work(tmp_path, identity)
    bind_work(tmp_path, deepcopy(identity))
    for key, value in (("frames", 41), ("rows", [{"sample_id": "wanted", "caption": "rolls"}]), ("image", "b")):
        changed = {**identity, key: value}
        with pytest.raises(ValueError, match="new WORK"):
            bind_work(tmp_path, changed)
    (tmp_path / "unrelated.pt").write_bytes(b"x")
    assert missing_ids(tmp_path, ["wanted"]) == ["wanted"]
    (tmp_path / "wanted.pt").write_bytes(b"y")
    assert missing_ids(tmp_path, ["wanted"]) == []
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "old.pt").write_bytes(b"z")
    with pytest.raises(ValueError, match="no input identity"):
        bind_work(legacy, identity)


def test_batch_launcher_refuses_legacy_receipts_and_unrelated_files(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    work, checkpoint, model = (tmp_path / name for name in ("work", "weights/stage1", "wan"))
    for folder in (work, checkpoint, model):
        folder.mkdir(parents=True)
    for name in ("backend_params.pt", "decoder.pt", "resolved_config.yaml", "prior_latent.pt"):
        (checkpoint / name).write_bytes(b"checkpoint")
    (model / "model_index.json").write_text("{}")
    image, sam = tmp_path / "image.png", tmp_path / "sam.pt"
    image.write_bytes(b"image")
    sam.write_bytes(b"sam")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "first_frame_path", "caption"])
        writer.writeheader()
        writer.writerow(dict(sample_id="wanted", first_frame_path=str(image), caption="falls"))
    for folder in ("masks/k16", "stage1/flows", "cache_base", "cache_pred", "cache"):
        target = work / folder
        target.mkdir(parents=True)
        (target / "unrelated.pt").write_bytes(b"old")
    (work / "cache_pred/PREDICTION_RECEIPT.json").write_text("{}")
    (work / "cache/HOLD_KNOWN_RECEIPT.json").write_text("{}")
    env = {**os.environ, "PYTHON": sys.executable, "WAN_MODEL_DIR": str(model),
           "MOPLAN_WEIGHTS": str(checkpoint.parent), "STAGE1_CKPT": str(checkpoint),
           "SAM2_CHECKPOINT": str(sam), "MANIFEST": str(manifest), "WORK": str(work),
           "GPUS": "0", "STAGE1_GPUS": "0"}
    env.pop("MASKS_DIR", None)
    result = subprocess.run(["bash", "launch/infer_batch_caches.sh"], cwd=repo, env=env,
                            capture_output=True, text=True)
    assert result.returncode != 0 and "no input identity" in result.stderr
    assert "[caches] done" not in result.stdout


def test_staged_signature_tracks_settings_and_file_contents(tmp_path):
    from scripts.infer_stage2_cond_v2 import generation_signature, require_signature

    cache, image, plan = [tmp_path / name for name in ("cache.pt", "image.png", "plan.npz")]
    for path in (cache, image, plan):
        path.write_bytes(b"original")
    inputs = dict(common="checkpoint-and-model", cache_path=cache, image_path=image, plan_path=plan,
                  steps=40, prompt="falls", negative_prompt="blur", guidance_scale=5., frames=37)
    signature = generation_signature(**inputs)
    require_signature(signature, generation_signature(**inputs), "test")
    for key, value in (("steps", 30), ("prompt", "rolls"), ("negative_prompt", "noise"), ("guidance_scale", 6.),
                       ("common", "new-checkpoint"), ("frames", 41)):
        with pytest.raises(RuntimeError, match="--overwrite"):
            require_signature(signature, generation_signature(**{**inputs, key: value}), "test")
    for path in (cache, image, plan):
        path.write_bytes(b"changed")
        with pytest.raises(RuntimeError):
            require_signature(signature, generation_signature(**inputs), "test")
        path.write_bytes(b"original")


def test_pool_identity_covers_middle_ids_and_order():
    assert digest(["a", "b", "c", "z"]) != digest(["a", "x", "c", "z"])
    assert digest(["a", "b", "c", "z"]) != digest(["a", "c", "b", "z"])


def test_removed_mask_losses_are_not_evaluated():
    from moplan.flow_dit_losses import flow_space_losses

    flow = torch.zeros(1, 2, 2, 8, 8, requires_grad=True)
    prediction = dict(flow=flow, visibility_logits=torch.zeros(1, 2, 1, 8, 8),
                      gate_logits=torch.zeros(1, 2, 1, 8, 8),
                      object_mask_logits=torch.full((1, 1, 8, 8), float("nan")),
                      slot_masks=torch.full((1, 2, 8, 8), float("nan")))
    batch = dict(flow=torch.ones_like(flow) * .1, object_mask=torch.ones(1, 1, 8, 8),
                 visibility=torch.ones(1, 2, 1, 8, 8), instance_id=torch.ones(1, 1, 8, 8))
    result = flow_space_losses(prediction, batch, {}, width=8, height=8)
    assert "slot_mask" not in result and "object_mask" not in result
    assert torch.isfinite(result["aux_total"])
    result["aux_total"].backward()
    assert flow.grad.abs().sum() > 0


def test_oracle_decoder_has_no_untrained_mask_parameters_in_backward():
    from moplan.flow_dit_slots import SlotTransformDecoder, freeze_unused_mask_heads

    decoder = SlotTransformDecoder(latent_channels=4, hidden=32, horizons=2, out_size=16, depth=1,
                                   num_slots=2, image_widths=(8, 16, 32), slot_hidden=32,
                                   oracle_instance_masks=True, temporal_slots=True, visibility_from_motion=True)
    for name, parameter in decoder.named_parameters():
        if name.startswith(("visibility_fuse.", "visibility_up.", "visibility_head.")):
            parameter.requires_grad_(False)
    freeze_unused_mask_heads(decoder, visibility_weight=0, freeze_visibility=True)
    masks = torch.zeros(1, 2, 16, 16)
    masks[:, 0, :8] = 1
    masks[:, 1, 8:] = 1
    prediction = decoder(torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 4, 4), torch.randn(1, 3, 16, 16),
                         instance_masks=masks)
    (prediction["flow"] - .1).square().mean().backward()
    unused = [name for name, parameter in decoder.named_parameters() if parameter.requires_grad and parameter.grad is None]
    assert not unused
