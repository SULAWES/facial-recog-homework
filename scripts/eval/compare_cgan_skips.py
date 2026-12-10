"""Compare gated and ungated full RGB models with shared inputs and proxies."""

import sys

from compare_cgan_v4_v5 import main

if __name__ == "__main__":
    main(["--comparison", "gated-skips", *sys.argv[1:]])
