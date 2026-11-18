"""Stage 2 receive curriculum gate: decide 2a -> 2b -> 2c from acceptance reports (TODO Stage 2 Step 2).

Reads the three evaluator JSON reports for one checkpoint and prints/saves the decision.  Training
uses the decided level with ``env.receive.level=<level>`` on ``T1-Skill-Mixed-v0`` (resume with
``--init_checkpoint``).  Pure python; no simulator.

    python scripts/skill/gate_receive.py --level 2a \\
        --s1b <run>/s1b_model_N.json --serve <run>/serve_p2_model_N.json \\
        --receive <run>/receive_2a_model_N.json [--serve-baseline logs/frozen/M_serve_pass.eval.json]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))

from badmintonlab_game.skill import receive_gate  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--level", choices=receive_gate.LEVELS, required=True)
parser.add_argument("--s1b", required=True, help="eval_s1b.py report")
parser.add_argument("--serve", required=True, help="eval_serve.py --phase 2 report")
parser.add_argument("--receive", required=True, help="eval_receive.py --level <level> report")
parser.add_argument("--serve-baseline", default="logs/frozen/M_serve_pass.eval.json")
parser.add_argument("--min-return-rate", type=float, default=receive_gate.DEFAULT_MIN_RETURN_RATE)
parser.add_argument("--output", default=None, help="Default: next to the receive report")
args = parser.parse_args()


def load(path):
    with open(path) as f:
        return json.load(f)


decision = receive_gate.promotion_decision(
    args.level,
    load(args.s1b),
    load(args.serve),
    float(load(args.serve_baseline)["legal_contact_rate"]),
    load(args.receive),
    args.min_return_rate,
)
decision["reports"] = {
    "s1b": os.path.abspath(args.s1b),
    "serve": os.path.abspath(args.serve),
    "serve_baseline": os.path.abspath(args.serve_baseline),
    "receive": os.path.abspath(args.receive),
}
out = args.output or os.path.join(os.path.dirname(os.path.abspath(args.receive)), f"gate_receive_{args.level}.json")
with open(out, "w") as f:
    json.dump(decision, f, indent=2)
print(json.dumps(decision, indent=2))
print(
    f"[gate_receive] {'PROMOTE -> ' + str(decision['next_level']) if decision['promote'] else 'STAY at ' + args.level}"
)
sys.exit(0 if decision["promote"] else 1)
