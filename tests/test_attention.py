"""Head-pose estimation (keypoint + mesh geometry) and face-to-track matching."""
import numpy as np
import pytest

from tier1_node.attention_teacher import (CHIN, FOREHEAD, L_EYE, R_EYE, blur_faces, head_pose,
                                          head_pose_keypoints, match_faces_to_tracks)


def kp(yaw_deg=0.0, pitch_deg=0.0, s=10.0):
    """Project a simple 3-D face model (cm) rotated by yaw/pitch; returns r_eye, l_eye, nose, mouth (px)."""
    pts = np.array([[-3.2, 0, 0], [3.2, 0, 0], [0, 4.0, 2.0], [0, 7.0, 0]])  # y down, z toward camera
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    q = pts @ (Rx @ Ry).T
    return [tuple(100 + s * v[:2]) for v in q]


@pytest.mark.parametrize("yaw", [0, 15, -25, 40])
def test_keypoint_yaw(yaw):
    est, _ = head_pose_keypoints(*kp(yaw_deg=yaw))
    assert est == pytest.approx(yaw, abs=6)


def test_keypoint_frontal_and_pitch_sign():
    y, p = head_pose_keypoints(*kp())
    assert abs(y) < 1 and abs(p) < 1
    assert abs(head_pose_keypoints(*kp(pitch_deg=30))[1]) > 15


def test_mesh_normal_pose():
    pts = np.zeros((468, 3))
    pts[L_EYE], pts[R_EYE] = [-30, 0, 0], [30, 0, 0]
    pts[FOREHEAD], pts[CHIN] = [0, -40, 0], [0, 60, 0]
    yaw, pitch = head_pose(pts)
    assert abs(yaw) < 1 and abs(pitch) < 1
    pts[R_EYE] = [30 * np.cos(np.radians(40)), 0, 30 * np.sin(np.radians(40))]
    pts[L_EYE] = [-30 * np.cos(np.radians(40)), 0, -30 * np.sin(np.radians(40))]
    assert abs(head_pose(pts)[0]) > 30


def test_match_faces_to_tracks():
    tracks = [(1, np.array([0, 0, 100, 300])), (2, np.array([400, 0, 500, 300]))]
    faces = [{"bbox": (30, 10, 70, 60), "looking": True}, {"bbox": (900, 900, 950, 950), "looking": True}]
    assert match_faces_to_tracks(tracks, faces, 150) == {1: True, 2: False}


def test_blur_faces_changes_only_face_region():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    out = blur_faces(img.copy(), [{"bbox": (10, 10, 60, 60)}])
    assert not np.array_equal(out[10:60, 10:60], img[10:60, 10:60])
    assert np.array_equal(out[70:, 70:], img[70:, 70:])
