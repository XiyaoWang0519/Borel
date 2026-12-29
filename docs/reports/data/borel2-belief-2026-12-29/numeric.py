"""Check constrained probabilities and their normalizers without inspecting results."""

from pathlib import Path
from check_belief import load, verify, N, NAMES, SCALES
from probability import adjust, softmax, joint
import sys

for i in range(int(sys.argv[1])):
    data, info = load(Path("belief"), i)
    logits = verify(data, info, i, N)
    unseen, sizes, truth = data["unseen"], data["sizes"], data["labels"]
    delta = 0.0
    for name in NAMES:
        for scale in SCALES if name == "u16824" else (1.0,):
            x = scale * logits[name]
            p = adjust(x, unseen, sizes)
            error = abs(joint(p, unseen, sizes, truth) - joint(softmax(x), unseen, sizes, truth))
            delta = max(delta, float(error.max()))
            assert delta < 1e-9, delta
    print(i, len(sizes), delta, flush=True)
