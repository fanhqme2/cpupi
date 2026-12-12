# CpuPi

CpuPi computes decimal digits of π using only the CPU. All arithmetic and decimal formatting take place in RAM.

## Performance

Measured on an AMD Ryzen 9 9950X3D with 16 cores, 32 threads and 124 GiB of RAM under Linux on WSL2. Digit counts exclude the leading `3.`.

| Fractional digits | CpuPi (s) | y-cruncher (s) | CpuPi peak RAM (GiB) |
|---:|---:|---:|---:|
| 1 billion | 14.11 | 15.76 | 7.90 |
| 2 billion | 30.75 | 33.85 | 14.92 |
| 3 billion | 48.90 | 53.95 | 22.72 |
| 4 billion | 67.43 | 74.61 | 29.34 |
| 5 billion | 88.32 | 96.76 | 36.85 |

CpuPi used 32 workers and a native, profile-guided GCC 11.4 build. Times include worker startup, arithmetic and decimal formatting. Hashing and file output are excluded. The table reports median compute time and maximum resident memory across nine runs at 1 billion digits, one run each at 2–4 billion and two runs at 5 billion.

The y-cruncher times are medians of three runs on the same machine using Komari 0.8.7.9547. Every CpuPi run matched the SHA-256 digest of the full y-cruncher decimal output.

[Individual CpuPi measurements and SHA-256 digests](benchmarks/ryzen9950x3d.csv)

## Method

1. **Sum the Chudnovsky series.** CpuPi divides the series into blocks of 4,096 terms and combines them in a parallel binary tree. A prime sieve lets it cancel common factors before multiplying large integers.
2. **Multiply at the appropriate precision.** Small products use schoolbook or Karatsuba multiplication. Medium products use a floating-point FFT with bounded rounding error. Large products use exact number-theoretic transforms over several primes and Chinese remainder reconstruction. Compatible products share a forward transform.
3. **Compute and format π.** Newton iteration computes the reciprocal and inverse square root. CpuPi checks guard digits near the requested cutoff and repeats at higher precision if necessary. Each base-10⁸ limb supplies eight decimal digits directly.

### Reproduce the benchmark

Build on Linux x86-64 with AVX-512 IFMA, F, DQ, BW and VL. The benchmark requires a C++20 compiler, GNU Make, OpenSSL development headers, Python 3 and GNU time.

```sh
make -j2
python3 benchmarks/verify.py --threads 32 --repeats 1
```

This runs one verified calculation at each size from 1 billion through 5 billion digits.
