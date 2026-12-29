# IsingSimulation
2D Ising model simulation 

## Python simulation

### Serial version

### Numba

## C++ simulation

In order to use 'perf' we have to disable a kernel security parameter with the following command:

```bash
sudo sysctl -w kernel.perf_event_paranoid=1
```

Record the CPU performances during the simulation execution. This instruction generate a .data file where the results are stored.

```bash
perf record -g -o data/perf_naive.data ./build/ising2d_naive 2.269 512 1000
```

With this command we can easily save a detailed report in a .txt file:

```bash
perf report -i data/perf_naive.data --stdio > data/report_naive.txt
```

### Single thread version


### Parallellized version: OpenMP


## CUDA

### "Chessboard" trick

### "Split lattice" trick