"""Compare structure/RGB bottleneck and v6 best/last after the epoch-3 gate."""

import sys

from compare_cgan_v4_v5 import main

if __name__ == "__main__":
    main(["--comparison", "structure-rgb", *sys.argv[1:]])
