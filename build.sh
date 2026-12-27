#!/bin/bash
# GPU type: Tesla T4 = sm_75, L40S = sm_89, H100 = sm_90
set -e
ARCH=${ARCH:-sm_75}
for name in sim spread; do
    gcc -O3 -march=native -fopenmp -Wall -shared -fPIC ${name}_c.c -o lib${name}_c.so
    if command -v nvcc > /dev/null; then
        nvcc -O3 -arch=$ARCH -shared -Xcompiler -fPIC ${name}_cuda.cu -o lib${name}_cuda.so
    else
        echo "nvcc not found: only the C version of $name was built"
    fi
done
