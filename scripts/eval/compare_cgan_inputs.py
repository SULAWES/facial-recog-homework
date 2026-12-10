"""Compare full RGB input against the frozen masked RGB baseline, with shared proxies."""

import sys

from compare_cgan_v4_v5 import main

if __name__ == "__main__":
    main(["--comparison", "full-rgb-input", *sys.argv[1:]])
