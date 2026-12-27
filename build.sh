#!/bin/bash
set -e
gcc -O3 -march=native -fopenmp -Wall -shared -fPIC sim_c.c -o libsim_c.so
if command -v nvcc > /dev/null; then
    nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC sim_cuda.cu -o libsim_cuda.so
else
    echo "nvcc not found: only the C version was built"
fi
