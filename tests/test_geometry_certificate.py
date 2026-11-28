import numpy as np
import pytest

from reference.geometry_certificate import (
    certify_microcluster_assignment,
    radius_upper_bound_from_sse,
)


def test_certifies_ball_strictly_inside_nearest_centre_region():
    mu = np.array([-0.42, 0.20])
    centers = np.array([[-1.0, 0.0], [1.0, 0.0]])
    result = certify_microcluster_assignment(mu, 0.35, centers)
    assert result.certified
    assert result.assigned_center == 0
    assert result.minimum_margin > 0.0
    assert result.checked_competitors == 1


def test_does_not_certify_when_ball_reaches_voronoi_boundary():
    mu = np.array([-0.10, 0.0])
    centers = np.array([[-1.0, 0.0], [1.0, 0.0]])
    result = certify_microcluster_assignment(mu, 0.20, centers)
    assert not result.certified
    assert result.minimum_margin <= 0.0


def test_ties_are_not_certified_under_strict_inequality():
    mu = np.array([0.0, 0.0])
    centers = np.array([[-1.0, 0.0], [1.0, 0.0]])
    result = certify_microcluster_assignment(mu, 0.0, centers)
    assert not result.certified


def test_radius_bound_from_sse():
    assert radius_upper_bound_from_sse(9.0) == 3.0
    with pytest.raises(ValueError):
        radius_upper_bound_from_sse(-1.0)


def test_validates_radius_and_shapes():
    centers = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        certify_microcluster_assignment(np.array([0.0, 0.0]), -0.1, centers)
    with pytest.raises(ValueError):
        certify_microcluster_assignment(np.array([0.0]), 0.1, centers)


def test_can_check_explicit_current_assignment():
    mu = np.array([0.9, 0.0])
    centers = np.array([[0.0, 0.0], [1.0, 0.0]])
    result = certify_microcluster_assignment(mu, 0.05, centers, assigned_center=0)
    assert result.assigned_center == 0
    assert not result.certified
