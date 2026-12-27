# human-dispersal-gpu

![tests](https://github.com/adarshmanoj29-coder/human-dispersal-gpu/actions/workflows/tests.yml/badge.svg)

How did farming spread from the Near East to Europe? This project simulates it
on a GPU (CUDA), compares 80 simulations with 728 archaeological sites, and
tests the best one on regions it has not seen.

![Simulated arrival of farming and archaeological sites](docs/farming.png)

*Map: best simulation. Dots: dated early farming sites. The closer the colours,
the better the simulation.*

## Main result

| Typical error in years | All sites | Hidden regions |
|---|---|---|
| Distance from the start only (straight line) | 829 | 865 |
| Simulation with sea travel | 772 | **797** |

- On hidden regions the simulation is better by 14 to 135 years (95% range from
  resampling the regions). The gain is small, but it is there.
- Travel by sea matters most. Without faster sea travel the simulation is no
  better than a straight line (847 against 840 years, both starting in Syria).
- Slower spread in the north, which I expected to help, made almost no
  difference (782 against 784 years).
- Two starting places fit almost equally well: Ali Kosh in Iran (772) and Abu
  Hureyra in Syria (782). This test cannot tell which one is right.
- No smooth model can get close to zero: sites less than 50 km apart already
  differ from each other by about 620 years.

## The model

The map has 640 x 640 squares of 10 km. Each step, the population of a square
grows until it is full, and some people move to the four neighbouring squares
(Fisher-KPP equation). People can travel on the sea up to 50 km from a coast,
but they cannot live there. The scan covers:

- how fast people spread on land (D = 2 to 6 km^2 per year)
- how much faster they spread on the sea (10 to 80 times)
- five possible starting places from the original study [1]

The start date is fitted for each simulation. Growth is fixed at 2% per year,
as in [2]. To test the result, whole regions of 5 x 5 degrees are hidden, the
best simulation is chosen without them, and then it predicts them.

## Why a GPU

A published study of the same question [3] needed thousands of simulations, but
one took about 10 seconds, so the authors replaced the simulation with a
statistical approximation. Here one simulation of 9,000 years takes 0.37 s on a
Tesla T4, so a scan can simply run them all. (Different model and hardware, so
this is not a direct speed comparison.)

| One simulation of 9,000 years | Time |
|---|---|
| C, 2 CPU cores | 3.27 s |
| CUDA, Tesla T4 | 0.37 s (8.9 times faster) |

The arrival year is recorded on the GPU, so only the final map is copied back.

A simpler model written in NumPy, C and CUDA (`sim_*`, `benchmark.py`) shows
how the speed depends on the size of the map. The GPU is only 1.6 times faster
than C on 128 x 128 squares, but 13.5 times faster on 4096 x 4096:

![Benchmark](docs/benchmark.png)

## Two speed-ups that were too good

Both times the GPU first looked much faster than it is, because the C version
was slow for a reason that had nothing to do with the hardware:

1. **52 times, really about 10.** Far away from the people the population is
   smaller than 1e-38. CPUs handle such denormal numbers very slowly. Treating
   them as zero made C 5 times faster with the same result.
2. **42 times, really about 9.** The compiler did not vectorise the loop that
   records the arrival year. One `omp simd` line fixed it (17.75 s to 3.27 s).

The CPU side has only 2 cores. A server CPU would be much closer to the GPU.

## Run it

Needs gcc and Python, and nvcc with an NVIDIA GPU for the CUDA version.

    pip install -r requirements.txt
    bash build.sh                 # other GPUs: ARCH=sm_89 bash build.sh
    python -m pytest -q
    python scan.py                # 80 simulations, about 4 minutes on a T4
    python evaluate.py            # writes docs/results.json and docs/farming.png

Without a GPU everything runs with the C version, but the scan takes much
longer. `scan.slurm` runs the scan as a job array with one GPU per sea value. It
follows the public documentation of the GEANY cluster and has not been tested
on a cluster.

28 tests check that C, CUDA and NumPy agree, that the front moves at the speed
the theory predicts, and that islands are only reached by boat. GitHub runs
those that need no GPU after every push.

## Files

| File | Purpose |
|---|---|
| `spread_cuda.cu`, `spread_c.c`, `spread.py` | the simulation |
| `europe.py`, `world.py` | map, coastline, projection |
| `scan.py`, `scan.slurm` | run many simulations |
| `compare.py`, `evaluate.py` | compare with the sites, test on hidden regions |
| `prepare_sites.py`, `sites.csv` | the archaeological data |
| `sim_*`, `backends.py`, `benchmark.py`, `arrival.py` | the simpler first model |

## Limits

- The model knows only land, sea and latitude. There are no mountains, rivers,
  climate or people who already lived there.
- Large lakes and the Caspian Sea are treated like the sea.
- The coastline is today's.
- Only five starting places and a few values were tried, so the best one is the
  best of these, not the best possible.
- The site list is from 2005. Newer data exist.

## Sources

1. Sites: R. Pinhasi, J. Fort, A. J. Ammerman (2005), Tracing the origin and
   spread of agriculture in Europe, PLoS Biology 3(12): e410, Table S1, CC BY.
   https://doi.org/10.1371/journal.pbio.0030410 (`sites.csv` is a cleaned
   version without the sites on the Arabian Peninsula)
2. Davison et al., Environmental effects on the spread of the Neolithic.
   https://arxiv.org/abs/q-bio/0505013
3. Inference for population dynamics in the Neolithic period.
   https://arxiv.org/abs/1301.1525
4. Coastline: Natural Earth, 1:50m land (public domain).

Built with AI coding support.
