"""One line per scorecard entry (section 225 output files).  python -m scripts.s225_brief output/file.txt ..."""
import re
import sys

for f in sys.argv[1:]:
    X = open(f, encoding="utf-8").read().split("\n")
    for i, x in enumerate(X):
        if re.match(r".*\(\d+ maps\)", x):
            g = lambda r, s: re.search(r, s).group(1)
            bad = [k for k, v in re.findall(r"'([^']+)': (True|False)", x) if v == "False"]
            print(x.split("  {")[0][:74].ljust(74), "Brier", g(r"change (\S+)", X[i + 1]), "| added", g(r"cells (.*)", X[i + 1]), "| PP", g(r"SLGT\+ (.*?), MRGL", X[i + 2]), "| warn", g(r"warnings SLGT\+ (.*)", X[i + 2]), "|", X[i + 3].split("better/worse: ")[1], "|", bad)
        elif x.startswith(("===", "---")):
            print(x[:160])
