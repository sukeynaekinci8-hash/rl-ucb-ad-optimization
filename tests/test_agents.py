import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import UCB1

def test_ucb_tries_all_arms_first():
    a = UCB1(3); seen = []
    for _ in range(3):
        arm = a.select(); seen.append(arm); a.update(arm, 0)
    assert sorted(seen) == [0, 1, 2]
