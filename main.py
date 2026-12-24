import os
import sys
sys.setrecursionlimit(10000)


def solve_one(U, masks):
    if U == 0:
        return 0
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop duplicates and dominated sets (subset of another set).
    masks = list(set(masks))
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept
    maxsize = masks[0].bit_count()
    if maxsize == U:
        return 1
    # conflict[e]: elements sharing some set with e (for packing bound).
    conflict = [0] * U
    covering = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            conflict[e] |= m
            covering[e].append(i)
            mm ^= b
    # Dual-feasible weights (fractional packing) for a strong lower bound:
    # raise w_e until some covering set is tight; sum(w) bounds any cover,
    # and sum of w over still-uncovered elements bounds the rest of a cover.
    def dual_weights(order):
        load = [0.0] * len(masks)
        w = [0.0] * U
        for e in order:
            slack = 1.0
            for i in covering[e]:
                s = 1.0 - load[i]
                if s < slack:
                    slack = s
            if slack > 0.0:
                w[e] = slack
                for i in covering[e]:
                    load[i] += slack
        return w

    by_deg = sorted(range(U), key=lambda e: len(covering[e]))
    weights = dual_weights(by_deg)
    wsum = sum(weights)
    # More dual orders (deterministic shuffles) often raise the bound.
    seed = 1234567 + U * 131 + len(masks)
    for trial in range(15):
        order = by_deg[::-1] if trial == 0 else list(range(U))
        if trial > 0:
            for i in range(U - 1, 0, -1):
                seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                j = seed % (i + 1)
                order[i], order[j] = order[j], order[i]
        w2 = dual_weights(order)
        s2 = sum(w2)
        if s2 > wsum:
            weights, wsum = w2, s2
    # Greedy upper bounds: plain max-gain and max-weight-gain.
    ub = U + 1
    for weighted in (False, True):
        uncovered = full
        cnt = 0
        while uncovered:
            best_gain = -1.0
            best_m = 0
            for m in masks:
                g = m & uncovered
                if weighted:
                    gain = g.bit_count() * 1e-6
                    while g:
                        b = g & -g
                        gain += weights[b.bit_length() - 1]
                        g ^= b
                else:
                    gain = g.bit_count()
                if gain > best_gain:
                    best_gain = gain
                    best_m = m
            uncovered &= ~best_m
            cnt += 1
        if cnt < ub:
            ub = cnt
    # Randomized greedy restarts (deterministic LCG) to tighten ub.
    lb0 = int(wsum + 0.999999)
    trial = 0
    while ub > lb0 and trial < 24:
        trial += 1
        uncovered = full
        cnt = 0
        while uncovered:
            best_score = -1.0
            best_m = 0
            for m in masks:
                g = (m & uncovered).bit_count()
                if g:
                    seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                    score = g * (0.65 + 0.7 * (seed >> 8) / 8388608.0)
                    if score > best_score:
                        best_score = score
                        best_m = m
            uncovered &= ~best_m
            cnt += 1
            if cnt >= ub:
                break
        if cnt < ub:
            ub = cnt

    def packing_lb(uncovered, limit=99):
        # Greedy maximal packing in degree order: chosen elements pairwise
        # need distinct sets. Early-exits once past `limit`.
        cnt = 0
        rest = uncovered
        for e in by_deg:
            if rest >> e & 1:
                cnt += 1
                if cnt > limit:
                    return cnt
                rest &= ~conflict[e]
                if not rest:
                    break
        return cnt

    lb = packing_lb(full)
    ceil_lb = -(-U // maxsize)
    if ceil_lb > lb:
        lb = ceil_lb
    dual_lb = int(wsum + 0.999999)
    if dual_lb > lb:
        lb = dual_lb
    if lb >= ub:
        return ub

    # Decision DFS: can `uncovered` be covered with `left` more sets?
    # `wleft` is the dual weight still uncovered; ceil(wleft) bounds sets left.
    def dfs(uncovered, left, wleft, fail):
        if not uncovered:
            return True
        if left == 0 or wleft > left + 1e-9:
            return False
        if left == 1:
            for m in masks:
                if m & uncovered == uncovered:
                    return True
            return False
        bits = uncovered.bit_count()
        if bits > left * maxsize:
            return False
        if packing_lb(uncovered, left) > left:
            return False
        seen = fail.get(uncovered)
        if seen is not None and seen >= left:
            return False
        # Branch on the uncovered element with fewest covering sets:
        # by_deg is degree-sorted, so the first uncovered one is the minimum.
        best_e = -1
        for e in by_deg:
            if uncovered >> e & 1:
                best_e = e
                break
        cand = []
        for i in covering[best_e]:
            gm = masks[i] & uncovered
            gw = 0.0
            g = gm
            while g:
                b = g & -g
                gw += weights[b.bit_length() - 1]
                g ^= b
            cand.append((-gm.bit_count(), gm, i, gw))
        cand.sort()
        for _, gain_mask, i, gw in cand:
            if dfs(uncovered & ~masks[i], left - 1, wleft - gw, fail):
                return True
        if seen is None or left > seen:
            fail[uncovered] = left
        return False

    fail = {}
    for k in range(lb, ub):
        if dfs(full, k, wsum, fail):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for e in nums[pos:pos + k]:
                m |= 1 << e
            pos += k
            if m:
                masks.append(m)
        out.append(str(solve_one(U, masks)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
