import h5py
import numpy as np
import pytest
import torch

from adlr_rwm.data import RWMDataset


@pytest.mark.parametrize("preload", [True, False])
def test_dataset_canonicalizes_quaternion_scale_and_sign(tmp_path, preload):
    recording = tmp_path / "recording.hdf5"
    pose_field = "states/rigid_object/object/root_pose"
    unit = np.array([[0, 0, 0, 1], [0, 0, 0.6, 0.8], [0, 0, 0.8, 0.6], [0, 0, 1, 0]], dtype=np.float32)
    xyz = np.arange(12, dtype=np.float32).reshape(4, 3)
    gripper = np.array([[1], [30], [-1], [-20]], dtype=np.float32)
    pose = np.concatenate((xyz, unit * np.array([[2], [-3], [4], [-5]], dtype=np.float32)), axis=1)
    action = np.concatenate((xyz, unit * np.array([[7], [5], [-2], [4]], dtype=np.float32), gripper), axis=1)
    with h5py.File(recording, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo[pose_field] = pose
        demo["actions"] = action

    dataset = RWMDataset(recording, 1, 2, state_fields=(pose_field,), preload=preload)
    window = dataset[1]
    canonical_poses = torch.from_numpy(np.concatenate((xyz, unit), axis=1))
    canonical_actions = torch.from_numpy(np.concatenate((xyz, unit, gripper), axis=1))
    torch.testing.assert_close(window["state"], canonical_poses[1:])
    torch.testing.assert_close(window["action"], canonical_actions[1:])
    long_window = dataset.with_forecast_horizon(3)[0]
    torch.testing.assert_close(long_window["state"], canonical_poses)
    torch.testing.assert_close(long_window["action"], canonical_actions)
    stats = dataset.compute_statistics()
    for field, canonical in (("state", canonical_poses), ("action", canonical_actions)):
        mean, std = stats[field]
        torch.testing.assert_close(mean, canonical.mean(dim=0))
        torch.testing.assert_close(std, canonical.std(dim=0))

    with h5py.File(recording, "r") as handle:
        np.testing.assert_array_equal(handle["data/demo_0/actions"][:], action)
        np.testing.assert_array_equal(handle[f"data/demo_0/{pose_field}"][:], pose)


@pytest.mark.parametrize("invalid", [0.0, float("nan")])
def test_dataset_identifies_invalid_recorded_quaternions(tmp_path, invalid):
    recording = tmp_path / "recording.hdf5"
    with h5py.File(recording, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo["state"] = np.ones((2, 1), dtype=np.float32)
        action = np.zeros((2, 8), dtype=np.float32)
        action[:, 6] = [1, invalid]
        demo["actions"] = action

    dataset = RWMDataset(recording, 1, 1, state_fields=("state",), preload=False)
    with pytest.raises(ValueError, match=r"recording.hdf5:/data/demo_0/actions.*row 1"):
        dataset[0]
