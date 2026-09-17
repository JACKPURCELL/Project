"""Round-robin fusion of intent rankings."""
from __future__ import annotations


def round_robin(rankings: list[list[str]], limit: int = 100) -> list[str]:
    if limit <= 0:
        return []
    positions = [0] * len(rankings)
    seen = set()
    output = []
    while len(output) < limit:
        advanced = False
        for lane, ranking in enumerate(rankings):
            while positions[lane] < len(ranking) and ranking[positions[lane]] in seen:
                positions[lane] += 1
            if positions[lane] < len(ranking):
                item = ranking[positions[lane]]
                positions[lane] += 1
                seen.add(item)
                output.append(item)
                advanced = True
                if len(output) == limit:
                    return output
        if not advanced:
            break
    return output
