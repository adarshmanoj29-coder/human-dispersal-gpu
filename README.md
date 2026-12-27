# human-dispersal-gpu

A simulation of how a population spreads over a map, written three times:
in Python (NumPy), in C (OpenMP) and in CUDA for the GPU. All three give the
same result, so their speed can be compared fairly.

![Simulated arrival time](docs/arrival.png)

15,000 years on a map with 2048 x 2048 squares (10 km each) took 6.7 seconds
on a Tesla T4.

## The model

Every square of the map does two things each year: its population grows until
the square is full, and some people move to the four neighbouring squares.
Nobody can enter the sea. This is the Fisher-KPP equation:

    du/dt = D * (spread to neighbours) + R * u * (1 - u)

The values are R = 0.02 per year and D = 15 km^2 per year. A study of early
farming in Europe uses 0.02 and 12.5 [2]. In theory the front moves at
2 * sqrt(R * D) = 1.1 km per year, close to the published estimate of about
1 km per year for that spread [1, 2].

## Results

Million squares per second. Median of 3 runs, including the time to copy the
data to the GPU and back. Google Colab: Tesla T4 and 2 CPU cores.

| Map | NumPy | C, 2 cores | GPU | GPU vs C |
|---|---|---|---|---|
| 128 x 128 | 101 | 1492 | 2384 | 1.6x |
| 256 x 256 | 98 | 1352 | 5531 | 4.1x |
| 512 x 512 | 73 | 1502 | 7974 | 5.3x |
| 1024 x 1024 | 72 | 1166 | 10063 | 8.6x |
| 2048 x 2048 | 40 | 1031 | 10764 | 10.4x |
| 4096 x 4096 | 32 | 980 | 13241 | 13.5x |

![Benchmark](docs/benchmark.png)

- The bigger the map, the more the GPU helps. On small maps, starting the GPU
  and copying the data takes a large part of the time.
- The CPU side has only 2 cores. A server CPU would be much closer to the GPU.

## Finding a slow CPU run

In the first test the GPU looked 52 times faster than C. That was not fair: the
C version took 1.61 s for 2,000 years on the 512 x 512 map, much slower than
short runs suggested. The reason was denormal numbers. Far away from the people
the population is not exactly zero but smaller than 1e-38, and the CPU handles
such numbers very slowly. Treating them as zero brought the C version down to
0.31 s, with the same result (largest difference 3e-30). The GPU needs 0.031 s
for the same run, so the fair number is about 10 times faster.

## Tests

23 tests check that nobody ends up in the sea, that the population stays
between 0 and 1, that C and CUDA agree with NumPy to within 1e-6, and that the
front moves at the speed the theory predicts (within 5%).

## Run it

Needs gcc and Python, and nvcc with an NVIDIA GPU for the CUDA version.

    pip install -r requirements.txt
    bash build.sh
    python -m pytest -q
    python benchmark.py
    python arrival.py

The build is set for the Tesla T4 (`sm_75`). Change `-arch` in `build.sh` for
other GPUs. Without a GPU, everything runs with the C version.

## Limits

This is a computing project, not a result about history.

- The spread rate matches early farmers in Europe, but the map starts in East
  Africa. The arrival times are not real dates.
- The coastline is today's. In the ice age the sea was lower, and some places
  that are islands now could be reached on foot.
- There are no deserts, mountains, rivers or climate, and nobody can cross water.
- The map projection keeps areas correct but not distances, so the front speed
  is less accurate far away from the centre of the map.

## Sources

1. Ackland et al. (2007), Cultural hitchhiking on the wave of advance of
   beneficial technologies, PNAS. https://pmc.ncbi.nlm.nih.gov/articles/PMC1885568
2. Davison et al., Environmental effects on the spread of the Neolithic.
   https://arxiv.org/abs/q-bio/0505013
3. The same equation used for people leaving Africa: A stable finite-difference
   scheme for growth and diffusion on a map. https://arxiv.org/abs/1502.04483
4. Coastline: Natural Earth, 1:50m land (public domain).

Built with AI coding support.
