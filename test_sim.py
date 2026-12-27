import os
import numpy as np
import pytest
from backends import HERE, run_c, run_cuda, run_numpy
from sim_numpy import D, DX, R, make_start, make_test_map

needs_gpu = pytest.mark.skipif(
    not os.path.exists(os.path.join(HERE, "libsim_cuda.so")), reason="no GPU version built")
VERSIONS = [run_numpy, run_c, pytest.param(run_cuda, marks=needs_gpu)]

@pytest.fixture
def world():
    land = make_test_map(256)
    return make_start(land), land

@pytest.mark.parametrize("run", VERSIONS)
def test_nobody_in_the_sea(run, world):
    u, land = world
    assert np.all(run(u, land, 600)[land == 0] == 0)

@pytest.mark.parametrize("run", VERSIONS)
def test_population_stays_between_0_and_1(run, world):
    u, land = world
    out = run(u, land, 600)
    assert out.min() >= 0 and out.max() <= 1.000001

@pytest.mark.parametrize("run", VERSIONS)
def test_empty_map_stays_empty(run, world):
    u, land = world
    assert np.all(run(np.zeros_like(u), land, 50) == 0)

@pytest.mark.parametrize("run", VERSIONS)
@pytest.mark.parametrize("steps", [0, 1, 2, 301])
def test_same_result_as_numpy(run, steps, world):
    u, land = world
    assert np.abs(run(u, land, steps) - run_numpy(u, land, steps)).max() < 1e-6

@pytest.mark.parametrize("run", VERSIONS[1:])
def test_speed_of_the_front(run):
    """A straight front should move at about 2 * sqrt(R * D) km per year."""
    land = np.ones((512, 512), dtype=np.float32)
    land[0] = land[-1] = land[:, 0] = land[:, -1] = 0
    u = np.zeros_like(land)
    u[:, :10] = land[:, :10]
    a = run(u, land, 1500)
    b = run(a, land, 1500)
    km = ((b[256] > 0.5).sum() - (a[256] > 0.5).sum()) * DX
    assert km / 1500 == pytest.approx(2 * (R * D) ** 0.5, rel=0.05)
