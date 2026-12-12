"""Shortest Path Blitz: fastest solver.

Reads one case from the input directory (MAKEFUN_INPUT_DIR, default
/input) and writes the answers to the output directory
(MAKEFUN_OUTPUT_DIR, default /output). Input: N M Q, then M lines
u v w for a directed edge u -> v of weight w, then Q lines s t.
For each query, the least total weight of a directed path from s
to t, or -1 when t is unreachable. Exact integers only: weights
reach 10^12 and path totals pass 2^53, so no floats anywhere.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def read_case():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    names = sorted(os.listdir(in_dir))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as handle:
        data = handle.read()
    nums = list(map(int, data.split()))
    case_id = os.path.splitext(name)[0]
    return nums, case_id


def dijkstra(adj, n, s, targets):
    """Distances from s, stopping once every target of s is settled.

    Classic Dijkstra over a binary heap with exact integers. A node is
    settled the moment it is popped carrying its recorded distance, so
    the first time a target is popped its distance is final. Zero-weight
    edges and cycles are fine: only non-negative weights occur.
    """
    dist = [INF] * n
    dist[s] = 0
    heap = [(0, s)]
    remaining = set(targets)
    remaining.discard(s)
    while heap and remaining:
        d, u = heappop(heap)
        if d != dist[u]:
            continue
        if u in remaining:
            remaining.discard(u)
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, (nd, v))
    return dist


def solve(nums):
    n, m, q = nums[0], nums[1], nums[2]
    adj = [[] for _ in range(n)]
    i = 3
    for _ in range(m):
        u, v, w = nums[i], nums[i + 1], nums[i + 2]
        i += 3
        adj[u].append((v, w))
    by_source = {}
    for qi in range(q):
        s, t = nums[i], nums[i + 1]
        i += 2
        by_source.setdefault(s, {}).setdefault(t, []).append(qi)
    answers = [0] * q
    for s, targets in by_source.items():
        dist = dijkstra(adj, n, s, targets)
        for t, idxs in targets.items():
            ans = dist[t] if dist[t] != INF else -1
            for qi in idxs:
                answers[qi] = ans
    return answers


def main():
    nums, case_id = read_case()
    answers = solve(nums)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, case_id + ".out")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(str(a) for a in answers))
        handle.write("\n")


if __name__ == "__main__":
    main()
