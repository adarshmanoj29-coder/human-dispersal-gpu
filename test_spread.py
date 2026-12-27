import os
import numpy as np
import pytest
from compare import compare
from europe import load_sites, make_europe, make_move, to_land_cell
from spread import HERE, simulate

SYRIA, CYPRUS = (35.87, 38.40), (35.0, 33.2)
needs_gpu = pytest.mark.skipif(
    not os.path.exists(os.path.join(HERE, "libspread_cuda.so")), reason="no GPU version built")

@pytest.fixture(scope="module")
def grow():
    return make_europe()[0]

def cyprus(arrival, grow):
    row, col = to_land_cell([CYPRUS[0]], [CYPRUS[1]], grow)
    return float(arrival[row[0], col[0]])

@needs_gpu
def test_gpu_and_c_agree(grow):
    move = make_move(grow, sea=20, north=0.4)
    a = simulate(SYRIA, grow, move, years=1500)
    b = simulate(SYRIA, grow, move, years=1500, gpu=False)
    assert np.abs(a - b).max() < 1

def test_boats_are_needed_for_an_island(grow):
    no_boats = simulate(SYRIA, grow, make_move(grow, boat_km=0), years=1500, gpu=False)
    boats = simulate(SYRIA, grow, make_move(grow, boat_km=100), years=1500, gpu=False)
    assert cyprus(no_boats, grow) == -1
    assert cyprus(boats, grow) > 0

def test_faster_boats_arrive_earlier(grow):
    slow = simulate(SYRIA, grow, make_move(grow, sea=1, boat_km=100), years=1500, gpu=False)
    fast = simulate(SYRIA, grow, make_move(grow, sea=20, boat_km=100), years=1500, gpu=False)
    assert 0 < cyprus(fast, grow) < cyprus(slow, grow)

def test_nobody_arrives_where_nobody_can_go(grow):
    move = make_move(grow, sea=20)
    a = simulate(SYRIA, grow, move, years=500, gpu=False)
    assert np.all(a[move == 0] == -1)

def test_compare_finds_a_known_start_date(grow):
    sites = load_sites(grow)
    arrival = np.zeros_like(grow) + 1000
    arrival[:, 320:] = 200
    sites["years_ago"] = 10000 - arrival[sites.row, sites.col]
    start, error, typical = compare(arrival, sites)
    assert start == pytest.approx(10000) and typical == pytest.approx(0, abs=1e-3)
