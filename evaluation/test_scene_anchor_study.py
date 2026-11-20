import numpy as np
import pytest

from scene_anchor_study import score_assignment


def test_assignment_scores_against_role_labels_instead_of_assuming_left_to_right():
    refs = np.array([[1.0, 0.0], [0.0, 1.0]])
    faces = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = score_assignment(refs, faces, ["maya", "jonah"], {"maya": 1, "jonah": 0})
    assert result["assigned_face"] == {"maya": 1, "jonah": 0}
    assert result["role_agreement"] == {"maya": True, "jonah": True}


def test_unavailable_role_is_null_and_no_faces_are_not_successes():
    refs = np.eye(2)
    result = score_assignment(refs, np.empty((0, 2)), ["maya", "jonah"], {"maya": None, "jonah": None})
    assert result["assigned_face"] == {}
    assert result["role_agreement"] == {"maya": None, "jonah": None}
    result = score_assignment(refs, [[0, 1]], ["maya", "jonah"], {"maya": 0, "jonah": None})
    assert result["role_agreement"] == {"maya": False, "jonah": None}


def test_global_one_to_one_assignment_and_bad_dimensions():
    refs = np.eye(2)
    faces = np.array([[.9, .8], [.7, .1]])
    result = score_assignment(refs, faces, ["maya", "jonah"], {"maya": 1, "jonah": 0})
    assert result["assigned_face"] == {"maya": 1, "jonah": 0}
    with pytest.raises(ValueError):
        score_assignment(refs, np.zeros((2, 3)), ["maya", "jonah"], {"maya": 0, "jonah": 1})
