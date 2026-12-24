import os
import sys

BITS = tuple(1 << i for i in range(64))
W_DUAL = 100_000_000_000_000


def reduce_instance(
    rem: int, subs: list[int], max_u: int = 40, pre_masked: bool = False
) -> tuple[int, int, list[int], list[int]]:
    """Exact fixed-point kernelization: forced subsets, column & row dominance.

    Uses single-pass inc-intersection column dominance and returns inc array to avoid rebuilds.
    Returns (forced_count, rem, subs, inc), or (-1, 0, [], []) if impossible.
    """
    forced = 0
    bits = BITS
    bc = int.bit_count
    inc: list[int] = []
    first = pre_masked
    while rem:
        # 1. Intersect with rem and deduplicate (C-speed set() on pre-masked first pass)
        if first:
            first = False
            if not subs:
                return -1, 0, [], []
            uniq = sorted(set(subs), key=bc, reverse=True)
        else:
            seen = set()
            uniq = []
            for s in subs:
                m = s & rem
                if m and m not in seen:
                    seen.add(m)
                    uniq.append(m)
            if not uniq:
                return -1, 0, [], []
            uniq.sort(key=bc, reverse=True)

        # 2. Single-pass column dominance + inc array construction
        kept: list[int] = []
        inc = [0] * max_u
        for m in uniq:
            b1 = m & -m
            cm = inc[b1.bit_length() - 1]
            if cm:
                y = m ^ b1
                while y and cm:
                    b = y & -y
                    cm &= inc[b.bit_length() - 1]
                    y ^= b
                if cm:
                    continue
            bit_idx = bits[len(kept)]
            kept.append(m)
            y = m
            while y:
                b = y & -y
                inc[b.bit_length() - 1] |= bit_idx
                y ^= b
        subs = kept

        # 3. Uncovered check + forced subsets (element covered by exactly 1 subset)
        forced_mask = 0
        x = rem
        while x:
            b = x & -x
            cov_m = inc[b.bit_length() - 1]
            if not cov_m:
                return -1, 0, [], []
            if cov_m & (cov_m - 1) == 0:
                forced_mask |= cov_m
            x ^= b
        if forced_mask:
            while forced_mask:
                fb = forced_mask & -forced_mask
                forced_mask ^= fb
                rem &= ~subs[fb.bit_length() - 1]
                forced += 1
            if not rem:
                return forced, 0, [], []
            continue

        # 4. Row dominance: deduplicate identical incidences, then drop strict supersets
        seen_inc = set()
        drop_mask = 0
        uniq_elems = []
        x = rem
        while x:
            b = x & -x
            cov_m = inc[b.bit_length() - 1]
            if cov_m in seen_inc:
                drop_mask |= b
            else:
                seen_inc.add(cov_m)
                uniq_elems.append((bc(cov_m), cov_m, b))
            x ^= b

        uniq_elems.sort()
        kept_inc: list[int] = []
        prev_c = -1
        chk_end = 0
        for cnt, cov_m, eb in uniq_elems:
            if cnt != prev_c:
                chk_end = len(kept_inc)
                prev_c = cnt
            redundant = False
            for j in range(chk_end):
                km = kept_inc[j]
                if (km & cov_m) == km:
                    redundant = True
                    break
            if redundant:
                drop_mask |= eb
            else:
                kept_inc.append(cov_m)

        if drop_mask:
            rem &= ~drop_mask
            continue

        break

    return forced, rem, subs, inc


def max_matching_blossom(n: int, edges: list[tuple[int, int]]) -> int:
    """Exact Edmonds blossom maximum matching for general graphs (n <= 40)."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    match = [-1] * n
    p = [-1] * n
    base = list(range(n))

    def lca(a: int, b: int) -> int:
        used = [False] * n
        while True:
            a = base[a]
            used[a] = True
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if used[b]:
                return b
            b = p[match[b]]

    def mark_path(v: int, b: int, children: int, blossom: list[bool]) -> None:
        while base[v] != b:
            blossom[base[v]] = blossom[base[match[v]]] = True
            p[v] = children
            children = match[v]
            v = p[match[v]]

    def find_path(root: int) -> int:
        used = [False] * n
        for i in range(n):
            p[i] = -1
            base[i] = i
        used[root] = True
        q = [root]
        head = 0
        while head < len(q):
            v = q[head]
            head += 1
            for to in adj[v]:
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to)
                    blossom = [False] * n
                    mark_path(v, curbase, to, blossom)
                    mark_path(to, curbase, v, blossom)
                    for i in range(n):
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = True
                                q.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        return to
                    to_m = match[to]
                    used[to_m] = True
                    q.append(to_m)
        return -1

    for u, v in edges:
        if match[u] == -1 and match[v] == -1:
            match[u] = v
            match[v] = u

    for i in range(n):
        if match[i] == -1:
            v = find_path(i)
            while v != -1:
                pv = p[v]
                ppv = match[pv]
                match[v] = pv
                match[pv] = v
                v = ppv

    return sum(1 for x in match if x != -1) // 2


def solve_dual_lp(
    elem_bits: list[int], subs: list[int], ub: int
) -> tuple[dict[int, int], int, int, list[float]]:
    """Sparse-cleaned Compact Phase-II Simplex on Dual LP: max sum y_u s.t. A^T y <= 1, y >= 0."""
    n = len(elem_bits)
    m = len(subs)
    b2i = {b: i for i, b in enumerate(elem_bits)}
    A = [[0.0] * n for _ in range(m)]
    for i, s in enumerate(subs):
        row = A[i]
        x = s
        while x:
            b = x & -x
            row[b2i[b]] = 1.0
            x ^= b

    rhs = [1.0] * m
    obj = [1.0] * n
    B = list(range(n, n + m))
    N = list(range(n))
    z0 = 0.0

    eps = 1e-9
    zero_tol = 1e-12
    stall = 0
    max_pivots = 180

    for _ in range(max_pivots):
        if stall >= 10:
            c = -1
            best_id = 10**9
            for j in range(n):
                if obj[j] > eps and N[j] < best_id:
                    best_id = N[j]
                    c = j
        else:
            c = -1
            best_v = eps
            for j in range(n):
                v = obj[j]
                if v > best_v:
                    best_v = v
                    c = j
        if c == -1:
            break

        r = -1
        best_ratio = 1e100
        best_bid = 10**9
        for i in range(m):
            aic = A[i][c]
            if aic > eps:
                ratio = rhs[i] / aic
                if ratio < best_ratio - 1e-11:
                    best_ratio = ratio
                    r = i
                    best_bid = B[i]
                elif ratio <= best_ratio + 1e-11 and B[i] < best_bid:
                    best_ratio = ratio
                    r = i
                    best_bid = B[i]
        if r == -1:
            break

        prow = A[r]
        inv_p = 1.0 / prow[c]
        rhs_r = rhs[r] * inv_p
        rhs[r] = rhs_r

        nz = []
        for j in range(n):
            if j != c:
                v = prow[j]
                if v > zero_tol or v < -zero_tol:
                    nv = v * inv_p
                    prow[j] = nv
                    nz.append((j, nv))
                elif v != 0.0:
                    prow[j] = 0.0
        prow[c] = inv_p

        for i in range(m):
            if i == r:
                continue
            row = A[i]
            fac = row[c]
            if fac > zero_tol or fac < -zero_tol:
                nr = rhs[i] - fac * rhs_r
                rhs[i] = 0.0 if -zero_tol < nr < zero_tol else nr
                for j, nv in nz:
                    val = row[j] - fac * nv
                    row[j] = 0.0 if -zero_tol < val < zero_tol else val
                row[c] = -fac * inv_p
            elif fac != 0.0:
                row[c] = 0.0

        oc = obj[c]
        prev_z = z0
        z0 += oc * rhs_r
        for j, nv in nz:
            val = obj[j] - oc * nv
            obj[j] = 0.0 if -zero_tol < val < zero_tol else val
        obj[c] = -oc * inv_p

        B[r], N[c] = N[c], B[r]

        if z0 - prev_z <= 1e-10:
            stall += 1
        else:
            stall = 0
            if z0 > ub - 1 + 1e-5:
                break

    SCALE = 1_000_000_000
    Y_b: dict[int, int] = {b: 0 for b in elem_bits}
    for i in range(m):
        bid = B[i]
        if bid < n and rhs[i] > 0.0:
            Y_b[elem_bits[bid]] = int(rhs[i] * SCALE)

    D = 0
    for s in subs:
        col_sum = 0
        x = s
        while x:
            b = x & -x
            col_sum += Y_b[b]
            x ^= b
        if col_sum > D:
            D = col_sum

    Z = sum(Y_b.values())

    primal_x = [0.0] * m
    for j in range(n):
        nid = N[j]
        if nid >= n and obj[j] < 0.0:
            primal_x[nid - n] = -obj[j]

    return Y_b, D, Z, primal_x


def prune_1_for_0(full: int, chosen: list[int]) -> list[int]:
    """Fast O(k) redundancy pruning."""
    keep = list(chosen)
    while len(keep) > 2:
        k = len(keep)
        suff = [0] * (k + 1)
        for i in range(k - 1, -1, -1):
            suff[i] = suff[i + 1] | keep[i]
        pref = 0
        removed = False
        for i in range(k):
            if (pref | suff[i + 1]) == full:
                keep.pop(i)
                removed = True
                break
            pref |= keep[i]
        if not removed:
            break
    return keep


def improve_2_for_1(
    full: int,
    chosen: list[int],
    inc_b: dict[int, int],
    sub_b: dict[int, int],
    max1: int,
) -> list[int]:
    """Prune redundant subsets (1-for-0) and apply fast O(k^2) 2-for-1 replacements."""
    bc = int.bit_count
    keep = prune_1_for_0(full, chosen)

    changed = True
    while changed and len(keep) >= 2:
        changed = False
        k = len(keep)
        pref = [0] * (k + 1)
        for idx in range(k):
            pref[idx + 1] = pref[idx] | keep[idx]
        suff = [0] * (k + 1)
        for idx in range(k - 1, -1, -1):
            suff[idx] = suff[idx + 1] | keep[idx]

        for a in range(k):
            pa = pref[a]
            mid = 0
            for b in range(a + 1, k):
                unc = full & ~(pa | mid | suff[b + 1])
                if not unc:
                    keep.pop(b)
                    keep.pop(a)
                    changed = True
                    break
                if bc(unc) <= max1:
                    eb = unc & -unc
                    cm = inc_b[eb]
                    x = unc ^ eb
                    while x and cm:
                        if cm & (cm - 1) == 0:
                            s1 = sub_b[cm]
                            if (unc & s1) != unc:
                                cm = 0
                            break
                        bb = x & -x
                        cm &= inc_b[bb]
                        x ^= bb
                    if cm:
                        keep[a] = sub_b[cm & -cm]
                        keep.pop(b)
                        changed = True
                        break
                mid |= keep[b]
            if changed:
                break
    return keep


def improve_3_for_2(
    full: int,
    chosen: list[int],
    inc_b: dict[int, int],
    sub_b: dict[int, int],
    max1: int,
    max2: int,
    lb: int,
) -> list[int]:
    """Fast prefix/suffix 3-for-2 local search."""
    bc = int.bit_count
    keep = chosen
    while len(keep) > lb and len(keep) >= 3:
        k = len(keep)
        pref = [0] * (k + 1)
        for idx in range(k):
            pref[idx + 1] = pref[idx] | keep[idx]
        suff = [0] * (k + 1)
        for idx in range(k - 1, -1, -1):
            suff[idx] = suff[idx + 1] | keep[idx]

        improved = False
        for a in range(k - 2):
            pa = pref[a]
            mid_ab = 0
            for b in range(a + 1, k - 1):
                base_ab = pa | mid_ab
                mid_bc = 0
                for c in range(b + 1, k):
                    unc = full & ~(base_ab | mid_bc | suff[c + 1])
                    if not unc:
                        keep.pop(c)
                        keep.pop(b)
                        keep.pop(a)
                        improved = True
                        break
                    if bc(unc) <= max2:
                        eb = unc & -unc
                        cm = inc_b[eb]
                        while cm:
                            sb = cm & -cm
                            cm ^= sb
                            s1 = sub_b[sb]
                            r2 = unc & ~s1
                            if not r2:
                                keep[a] = s1
                                keep.pop(c)
                                keep.pop(b)
                                improved = True
                                break
                            if bc(r2) <= max1:
                                b1 = r2 & -r2
                                m1 = inc_b[b1]
                                xx = r2 ^ b1
                                while xx and m1:
                                    if m1 & (m1 - 1) == 0:
                                        if (r2 & sub_b[m1]) == r2:
                                            keep[a] = s1
                                            keep[b] = sub_b[m1]
                                            keep.pop(c)
                                            improved = True
                                        m1 = 0
                                        break
                                    bb = xx & -xx
                                    m1 &= inc_b[bb]
                                    xx ^= bb
                                if improved:
                                    break
                                if m1:
                                    keep[a] = s1
                                    keep[b] = sub_b[m1 & -m1]
                                    keep.pop(c)
                                    improved = True
                                    break
                        if improved:
                            break
                    mid_bc |= keep[c]
                if improved:
                    break
                mid_ab |= keep[b]
            if improved:
                break
        if improved:
            keep = improve_2_for_1(full, keep, inc_b, sub_b, max1)
        else:
            break
    return keep


def greedy_max_cov(
    full: int, subs: list[int], inc_b: dict[int, int], sub_b: dict[int, int], max1: int
) -> tuple[int, list[int]]:
    bc = int.bit_count
    rem = full
    ch = []
    while rem:
        best_s = 0
        best_c = -1
        for s in subs:
            c = bc(s & rem)
            if c > best_c:
                best_c = c
                best_s = s
        ch.append(best_s)
        rem &= ~best_s
    kept = improve_2_for_1(full, ch, inc_b, sub_b, max1)
    return len(kept), kept


def greedy_mrv_cover(
    full: int,
    elem_bits: list[int],
    inc_b: dict[int, int],
    sub_b: dict[int, int],
    max1: int,
    cur_ub: int,
    best_cover: list[int],
) -> tuple[int, list[int]]:
    bc = int.bit_count
    rem = full
    ch = []
    idx = 0
    ne = len(elem_bits)
    while rem:
        while idx < ne and not (rem & elem_bits[idx]):
            idx += 1
        cm = inc_b[elem_bits[idx]]
        best_s = 0
        best_c = -1
        while cm:
            sb = cm & -cm
            cm ^= sb
            s = sub_b[sb]
            c = bc(s & rem)
            if c > best_c:
                best_c = c
                best_s = s
        ch.append(best_s)
        rem &= ~best_s
        if len(ch) >= cur_ub + 2:
            return cur_ub, best_cover
    ch = prune_1_for_0(full, ch)
    if len(ch) <= cur_ub + 1:
        ch = improve_2_for_1(full, ch, inc_b, sub_b, max1)
    if len(ch) < cur_ub:
        return len(ch), ch
    return cur_ub, best_cover


def irg_local_ub(
    full: int,
    elem_bits: list[int],
    inc_b: dict[int, int],
    sub_b: dict[int, int],
    max1: int,
    max2: int,
    lb: int,
    ub: int,
    best_cover: list[int],
    rounds: int = 14,
) -> tuple[int, list[int]]:
    """Lazy probe-triggered Iterative Reweighted MRV-Greedy + 2-for-1 + 3-for-2."""
    bc = int.bit_count
    if ub >= 4 and ub > lb:
        best_cover = improve_3_for_2(full, best_cover, inc_b, sub_b, max1, max2, lb)
        ub = len(best_cover)
        if ub <= lb:
            return ub, best_cover

    prio = {b: 100 - bc(inc_b[b]) for b in elem_bits}
    order = list(elem_bits)
    improved = False
    for rnd in range(rounds):
        if ub <= lb:
            break
        order.sort(key=prio.__getitem__, reverse=True)
        rem = full
        ch = []
        last_cov = []
        idx = 0
        ne = len(order)
        mult = (rnd + 1) * 2654435761
        while rem:
            while idx < ne and not (rem & order[idx]):
                idx += 1
            cm = inc_b[order[idx]]
            best_s = 0
            best_sc = -1
            while cm:
                sb = cm & -cm
                cm ^= sb
                s = sub_b[sb]
                c = bc(s & rem)
                sc = (c << 10) + ((s * mult) & 1023)
                if sc > best_sc:
                    best_sc = sc
                    best_s = s
            ch.append(best_s)
            last_cov.append(best_s & rem)
            rem &= ~best_s
            if len(ch) >= ub + 1:
                break
        if not rem:
            ch = prune_1_for_0(full, ch)
            if len(ch) <= ub:
                ch = improve_2_for_1(full, ch, inc_b, sub_b, max1)
                if len(ch) < ub:
                    ub = len(ch)
                    best_cover = ch
                    improved = True
                    if ub <= lb:
                        break
            tail = 0
            for mc in last_cov[-3:]:
                tail |= mc
            x = tail
            while x:
                b = x & -x
                x ^= b
                prio[b] += 25
        else:
            x = rem
            while x:
                b = x & -x
                x ^= b
                prio[b] += 40

    if improved and ub >= 4 and ub > lb:
        best_cover = improve_3_for_2(full, best_cover, inc_b, sub_b, max1, max2, lb)
        ub = len(best_cover)
    return ub, best_cover


def lp_guided_ub(
    full: int,
    subs: list[int],
    primal_x: list[float],
    cur_ub: int,
    inc_b: dict[int, int],
    sub_b: dict[int, int],
    max1: int,
) -> int:
    bc = int.bit_count
    rem = full
    chosen = []
    while rem:
        best_s = 0
        best_sc = -1.0
        for s, xv in zip(subs, primal_x):
            c = bc(s & rem)
            if c:
                sc = (xv + 0.05) * c
                if sc > best_sc:
                    best_sc = sc
                    best_s = s
        chosen.append(best_s)
        rem &= ~best_s
        if len(chosen) >= cur_ub + 1:
            break
    if not rem:
        c1 = len(improve_2_for_1(full, chosen, inc_b, sub_b, max1))
        if c1 < cur_ub:
            cur_ub = c1

    order = sorted(range(len(subs)), key=lambda j: primal_x[j], reverse=True)
    rem = full
    chosen2 = []
    for j in order:
        s = subs[j]
        if s & rem:
            chosen2.append(s)
            rem &= ~s
            if not rem:
                break
            if len(chosen2) >= cur_ub + 1:
                return cur_ub
    if not rem:
        c2 = len(improve_2_for_1(full, chosen2, inc_b, sub_b, max1))
        if c2 < cur_ub:
            cur_ub = c2
    return cur_ub


def fast_inc_waterfill(
    elem_bits: list[int],
    full: int,
    subs: list[int],
    cov_idx_b: dict[int, list[int]],
    w_b: dict[int, int],
) -> tuple[int, int, list[int]]:
    """Exact integer weighted water-filling dual ascent with shrinking active-subset list."""
    W = W_DUAL
    m = len(subs)
    slacks = [W] * m
    sws = [0] * m
    aw = 0
    for b in elem_bits:
        we = w_b[b]
        aw += we
        for j in cov_idx_b[b]:
            sws[j] += we
    active_subs = list(range(m))
    active = full
    total_y = 0
    while active and active_subs:
        min_d = W + 1
        for i in active_subs:
            d = slacks[i] // sws[i]
            if d < min_d:
                min_d = d
                if d == 0:
                    break
        freeze = 0
        if min_d > 0:
            total_y += aw * min_d
            for i in active_subs:
                sw = sws[i]
                sl = slacks[i] - sw * min_d
                slacks[i] = sl
                if sl < sw:
                    freeze |= subs[i]
        else:
            for i in active_subs:
                if slacks[i] < sws[i]:
                    freeze |= subs[i]
        newly = active & freeze
        if not newly:
            break
        active ^= newly
        x = newly
        while x:
            b = x & -x
            x ^= b
            we = w_b[b]
            aw -= we
            for j in cov_idx_b[b]:
                sws[j] -= we
        active_subs = [i for i in active_subs if sws[i] > 0]
    return (total_y + W - 1) // W, total_y, slacks


def make_power_weights(vals_b: dict[int, int], power: int) -> dict[int, int]:
    """Scale (max_v / v)^power into exact positive ints <= 10^8 for high-precision waterfill."""
    mx = max(vals_b.values())
    raw = {b: (mx / v) ** power for b, v in vals_b.items()}
    rmx = max(raw.values())
    scale = 100_000_000.0 / rmx
    return {b: max(1, int(val * scale)) for b, val in raw.items()}


def run_bitpar_dpll(
    n: int,
    full: int,
    subs: list[int],
    limit: int,
    inc_b: dict[int, int],
    not_adj_b: dict[int, int],
    sub_b: dict[int, int],
    bm_init: list[int],
    avail_init: int,
    budget: int = 0,
    probe_at: int = 0,
    probe_cb=None,
    Y_b: dict[int, int] | None = None,
    D: int = 0,
) -> int:
    """Bit-parallel floor_c-clipped bmask DPLL solver with 0/1/2-slack & degree-2 fast paths.

    Returns 1 (SAT), 0 (UNSAT), or -1 (node budget exceeded).
    """
    if full == 0:
        return 1
    if limit <= 0 or avail_init == 0:
        return 0

    bc = int.bit_count
    max1 = len(bm_init) - 1
    bm_copy = [bm_init[c] & avail_init for c in range(max1 + 1)]
    hi0 = max1
    while hi0 > 0 and not bm_copy[hi0]:
        hi0 -= 1
    if hi0 == 0:
        return 0
    lo0 = 1
    while lo0 <= hi0 and not bm_copy[lo0]:
        lo0 += 1

    use_dual = Y_b is not None and D > 0
    if use_dual:
        max_bit = full.bit_length()
        W0 = [0] * (1 << min(10, max_bit))
        for i in range(min(10, max_bit)):
            yi = Y_b.get(1 << i, 0)
            if yi:
                step = 1 << i
                for k in range(step):
                    W0[k | step] = W0[k] + yi
        W1 = W2 = W3 = None
        if max_bit > 10:
            sz1 = min(10, max_bit - 10)
            W1 = [0] * (1 << sz1)
            for i in range(sz1):
                yi = Y_b.get(1 << (10 + i), 0)
                if yi:
                    step = 1 << i
                    for k in range(step):
                        W1[k | step] = W1[k] + yi
        if max_bit > 20:
            sz2 = min(10, max_bit - 20)
            W2 = [0] * (1 << sz2)
            for i in range(sz2):
                yi = Y_b.get(1 << (20 + i), 0)
                if yi:
                    step = 1 << i
                    for k in range(step):
                        W2[k | step] = W2[k] + yi
        if max_bit > 30:
            sz3 = max_bit - 30
            W3 = [0] * (1 << sz3)
            for i in range(sz3):
                yi = Y_b.get(1 << (30 + i), 0)
                if yi:
                    step = 1 << i
                    for k in range(step):
                        W3[k | step] = W3[k] + yi
    else:
        W0 = W1 = W2 = W3 = None

    nodes_left = [budget] if budget > 0 else None
    probe_thresh = budget - probe_at if (budget > 0 and probe_at > 0 and probe_cb is not None) else -1
    probed = [False]

    def can_one(rm: int, avail: int) -> int:
        b = rm & -rm
        cm = inc_b[b] & avail
        x = rm ^ b
        while x and cm:
            if cm & (cm - 1) == 0:
                return 1 if (rm & sub_b[cm]) == rm else 0
            b = x & -x
            cm &= inc_b[b]
            x ^= b
        return 1 if cm else 0

    def can_two(rm: int, rc: int, avail: int, hi: int) -> int:
        if rc > 2 * hi:
            return 0
        best_cm = 0
        best_len = 100
        x = rm
        while x:
            b = x & -x
            cm = inc_b[b] & avail
            if not cm:
                return 0
            if cm & (cm - 1) == 0:
                r2 = rm & ~sub_b[cm]
                return 1 if not r2 else (0 if bc(r2) > hi else can_one(r2, avail & ~cm))
            lc = bc(cm)
            if lc < best_len:
                best_len = lc
                best_cm = cm
                if lc == 2:
                    break
            x ^= b
        cm = best_cm
        cur_av = avail
        while cm:
            sb = cm & -cm
            cm ^= sb
            cur_av &= ~sb
            r2 = rm & ~sub_b[sb]
            if not r2:
                return 1
            if bc(r2) <= hi:
                b1 = r2 & -r2
                m1 = inc_b[b1] & cur_av
                xx = r2 ^ b1
                while xx and m1:
                    if m1 & (m1 - 1) == 0:
                        if (r2 & sub_b[m1]) == r2:
                            return 1
                        m1 = 0
                        break
                    bb = xx & -xx
                    m1 &= inc_b[bb]
                    xx ^= bb
                if m1:
                    return 1
        return 0

    def update_bmask_for_child(
        bm: list[int],
        lo: int,
        hi: int,
        child_av: int,
        rm_removed: int,
        child_rc: int,
        nd: int,
    ):
        floor_c = child_rc - (nd - 1) * hi
        if floor_c > hi:
            return None, 0, 0, 0
        if floor_c < 1:
            floor_c = 1

        chi = hi
        while chi >= lo and not (bm[chi] & child_av):
            chi -= 1
        if chi < floor_c or child_rc > nd * chi:
            return None, 0, 0, 0
        if chi < hi:
            floor_c = child_rc - (nd - 1) * chi
            if floor_c < 1:
                floor_c = 1

        span = chi - floor_c
        if span == 0:
            bhi = bm[chi] & child_av
            x = rm_removed
            while x and bhi:
                b = x & -x
                x ^= b
                bhi &= ~inc_b[b]
            if not bhi or bc(bhi) * chi < child_rc:
                return None, 0, 0, 0
            cbm = [0] * (chi + 1)
            cbm[chi] = bhi
            return cbm, chi, chi, bhi

        if span == 1:
            b0 = (bm[floor_c] & child_av) if lo <= floor_c else 0
            b1 = bm[chi] & child_av
            min_b1 = child_rc - nd * floor_c
            x = rm_removed
            while x:
                b = x & -x
                x ^= b
                t = inc_b[b]
                mv = b1 & t
                b0 = (b0 & ~t) | mv
                b1 ^= mv
                if not b1:
                    if min_b1 > 0 or not b0:
                        return None, 0, 0, 0
                    while x and b0:
                        b = x & -x
                        x ^= b
                        b0 &= ~inc_b[b]
                    if not b0 or bc(b0) * floor_c < child_rc:
                        return None, 0, 0, 0
                    cbm = [0] * (floor_c + 1)
                    cbm[floor_c] = b0
                    return cbm, floor_c, floor_c, b0
            if min_b1 > 0 and bc(b1) < min_b1:
                return None, 0, 0, 0
            cbm = [0] * (chi + 1)
            cbm[floor_c] = b0
            cbm[chi] = b1
            return cbm, (floor_c if b0 else chi), chi, b0 | b1

        if span == 2:
            b0 = (bm[floor_c] & child_av) if lo <= floor_c else 0
            b1 = (bm[floor_c + 1] & child_av) if lo <= floor_c + 1 else 0
            b2 = bm[chi] & child_av
            min_b2 = child_rc - nd * (chi - 1)
            x = rm_removed
            while x:
                b = x & -x
                x ^= b
                t = inc_b[b]
                nt = ~t
                m1 = b1 & t
                b0 = (b0 & nt) | m1
                m2 = b2 & t
                b1 = (b1 & nt) | m2
                b2 ^= m2
                if not b2 and min_b2 > 0:
                    return None, 0, 0, 0
            if min_b2 > 0 and bc(b2) < min_b2:
                return None, 0, 0, 0
            av = b0 | b1 | b2
            if not av:
                return None, 0, 0, 0
            nhi = chi if b2 else (floor_c + 1 if b1 else floor_c)
            if child_rc > nd * nhi:
                return None, 0, 0, 0
            nlo = floor_c if b0 else (floor_c + 1 if b1 else chi)
            cbm = [0] * (nhi + 1)
            if b0:
                cbm[floor_c] = b0
            if b1:
                cbm[floor_c + 1] = b1
            if b2:
                cbm[chi] = b2
            return cbm, nlo, nhi, av

        clo = lo if lo >= floor_c else floor_c
        cbm = [0] * (chi + 1)
        for k in range(clo, chi + 1):
            cbm[k] = bm[k] & child_av
        x = rm_removed
        while x:
            b = x & -x
            x ^= b
            t = inc_b[b]
            if clo == floor_c:
                cbm[floor_c] &= ~t
                start = floor_c + 1
            else:
                mv = cbm[clo] & t
                start = clo + 1
                if mv:
                    cbm[clo] ^= mv
                    clo -= 1
                    cbm[clo] = mv
            for c in range(start, chi + 1):
                mv = cbm[c] & t
                if mv:
                    cbm[c] ^= mv
                    cbm[c - 1] |= mv
            while chi >= clo and not cbm[chi]:
                chi -= 1
            if chi < floor_c or child_rc > nd * chi:
                return None, 0, 0, 0
        av = 0
        for c in range(clo, chi + 1):
            av |= cbm[c]
        if not av:
            return None, 0, 0, 0
        return cbm, clo, chi, av

    def dfs(rm: int, rc: int, d: int, bm: list[int], lo: int, hi: int, avail: int) -> int:
        if nodes_left is not None:
            nl = nodes_left[0] - 1
            nodes_left[0] = nl
            if nl < 0:
                return -1
            if nl == probe_thresh and not probed[0]:
                probed[0] = True
                if probe_cb():
                    return 1

        while True:
            if not rm:
                return 1
            if d == 1:
                return 0 if rc > hi else can_one(rm, avail)
            if d == 2:
                return can_two(rm, rc, avail, hi)
            if rc > d * hi:
                return 0

            if use_dual:
                ry = W0[rm & 1023]
                if W1 is not None:
                    ry += W1[(rm >> 10) & 1023]
                    if W2 is not None:
                        ry += W2[(rm >> 20) & 1023]
                        if W3 is not None:
                            ry += W3[rm >> 30]
                if ry > d * D:
                    return 0

            # 1. Top-(d-1) sum and d-th largest directly from bm[lo..hi] (fast path when bc(bm[hi]) >= d)
            khi = bc(bm[hi])
            if khi >= d:
                top_dm1 = (d - 1) * hi
                c_dth = hi
            else:
                need = d - 1
                top_dm1 = 0
                c = hi
                c_dth = 0
                while c >= lo and need > 0:
                    bmc = bm[c]
                    if bmc:
                        k = khi if c == hi else bc(bmc)
                        if k >= need:
                            top_dm1 += need * c
                            if k > need:
                                c_dth = c
                            else:
                                c2 = c - 1
                                while c2 >= lo and not bm[c2]:
                                    c2 -= 1
                                c_dth = c2
                            need = 0
                            break
                        top_dm1 += k * c
                        need -= k
                    c -= 1

                if need > 0:
                    u_m = 0
                    av_m = avail
                    while av_m:
                        sb = av_m & -av_m
                        av_m ^= sb
                        u_m |= sub_b[sb]
                    return 1 if (u_m & rm) == rm else 0

                if top_dm1 + c_dth < rc:
                    return 0

            min_req = rc - top_dm1
            if min_req > lo:
                for k in range(lo, min_req):
                    bm[k] = 0
                lo = min_req
                avail = 0
                for k in range(lo, hi + 1):
                    avail |= bm[k]

            # 2. Batch unit propagation + MRV
            forced_m = 0
            best_cm = 0
            best_len = 100
            need_best = True
            x = rm
            while x:
                b = x & -x
                x ^= b
                cm = inc_b[b] & avail
                if not cm:
                    return 0
                if cm & (cm - 1) == 0:
                    forced_m |= cm
                    need_best = False
                elif need_best:
                    lc = bc(cm)
                    if lc < best_len:
                        best_len = lc
                        best_cm = cm
                        if lc == 2:
                            need_best = False

            if forced_m:
                fk = bc(forced_m)
                if fk > d:
                    return 0
                avail &= ~forced_m
                d -= fk
                cov_m = 0
                while forced_m:
                    fb = forced_m & -forced_m
                    forced_m ^= fb
                    cov_m |= sub_b[fb]
                removed = rm & cov_m
                rm &= ~removed
                if not rm:
                    return 1
                if d == 0:
                    return 0
                rc = bc(rm)
                if d == 1:
                    return 0 if rc > hi else can_one(rm, avail)
                if d == 2:
                    return can_two(rm, rc, avail, hi)
                nbm, lo, hi, avail = update_bmask_for_child(bm, lo, hi, avail, removed, rc, d)
                if nbm is None:
                    return 0
                bm = nbm
                continue

            # 3. Static packing bound + exact p == d restriction (sweet spot at d >= 4)
            if d >= 4:
                p = 0
                av = rm
                p_inc = 0
                while av:
                    b = av & -av
                    p += 1
                    if p > d:
                        return 0
                    p_inc |= inc_b[b]
                    av &= not_adj_b[b]
                if p == d and (avail & ~p_inc):
                    avail &= p_inc
                    for c in range(lo, hi + 1):
                        bm[c] &= avail
                    while hi >= lo and not bm[hi]:
                        hi -= 1
                    if hi < lo or rc > d * hi:
                        return 0
                    continue

            break

        nd = d - 1
        # Fast specialized zero-allocation path when best_len == 2
        if best_len == 2:
            sb1 = best_cm & -best_cm
            sb2 = best_cm ^ sb1
            sr1 = sub_b[sb1] & rm
            sr2 = sub_b[sb2] & rm
            sz1 = bc(sr1)
            sz2 = bc(sr2)
            if sz1 < sz2:
                sb1, sb2, sr1, sr2, sz1, sz2 = sb2, sb1, sr2, sr1, sz2, sz1
            if (sr2 & sr1) == sr2:
                child_rm = rm & ~sr1
                if not child_rm:
                    return 1
                child_rc = rc - sz1
                child_av = avail & ~(sb1 | sb2)
                if nd == 1:
                    return 1 if (child_rc <= hi and can_one(child_rm, child_av)) else 0
                if nd == 2:
                    return can_two(child_rm, child_rc, child_av, hi) if child_rc <= 2 * hi else 0
                cbm, clo, chi, cav = update_bmask_for_child(
                    bm, lo, hi, child_av, sr1, child_rc, nd
                )
                return dfs(child_rm, child_rc, nd, cbm, clo, chi, cav) if cbm is not None else 0

            child_rm = rm & ~sr1
            if not child_rm:
                return 1
            child_rc = rc - sz1
            child_av = avail & ~sb1
            if nd == 1:
                if child_rc <= hi and can_one(child_rm, child_av):
                    return 1
            elif nd == 2:
                if child_rc <= 2 * hi and can_two(child_rm, child_rc, child_av, hi):
                    return 1
            else:
                cbm, clo, chi, cav = update_bmask_for_child(
                    bm, lo, hi, child_av, sr1, child_rc, nd
                )
                if cbm is not None:
                    res = dfs(child_rm, child_rc, nd, cbm, clo, chi, cav)
                    if res != 0:
                        return res

            chk = sr1
            while chk:
                b = chk & -chk
                if not (inc_b[b] & child_av):
                    return 0
                chk ^= b

            child_rm2 = rm & ~sr2
            if not child_rm2:
                return 1
            child_rc2 = rc - sz2
            child_av2 = child_av & ~sb2
            if nd == 1:
                return 1 if (child_rc2 <= hi and can_one(child_rm2, child_av2)) else 0
            if nd == 2:
                return can_two(child_rm2, child_rc2, child_av2, hi) if child_rc2 <= 2 * hi else 0
            cbm2, clo2, chi2, cav2 = update_bmask_for_child(
                bm, lo, hi, child_av2, sr2, child_rc2, nd
            )
            return dfs(child_rm2, child_rc2, nd, cbm2, clo2, chi2, cav2) if cbm2 is not None else 0

        # General branching (best_len >= 3)
        cands = []
        cm = best_cm
        while cm:
            sb = cm & -cm
            cm ^= sb
            sr = sub_b[sb] & rm
            cands.append((bc(sr), sr, sb))
        cands.sort(reverse=True)

        pruned = []
        for sz, sr, sb in cands:
            dom = False
            for item in pruned:
                if (sr & item[1]) == sr:
                    item[2] |= sb
                    dom = True
                    break
            if not dom:
                pruned.append([sz, sr, sb])

        cur_avail = avail
        last_idx = len(pruned) - 1
        for idx, (sz, sr, km) in enumerate(pruned):
            child_rm = rm & ~sr
            child_rc = rc - sz
            child_av = cur_avail & ~km
            if not child_rm:
                return 1
            if nd == 1:
                if child_rc <= hi and can_one(child_rm, child_av):
                    return 1
            elif nd == 2:
                if child_rc <= 2 * hi and can_two(child_rm, child_rc, child_av, hi):
                    return 1
            else:
                cbm, clo, chi, cav = update_bmask_for_child(
                    bm, lo, hi, child_av, sr, child_rc, nd
                )
                if cbm is not None:
                    res = dfs(child_rm, child_rc, nd, cbm, clo, chi, cav)
                    if res != 0:
                        return res
            if idx < last_idx:
                cur_avail = child_av
                chk = sr
                while chk:
                    b = chk & -chk
                    if not (inc_b[b] & cur_avail):
                        return 0
                    chk ^= b
                for c in range(lo, hi + 1):
                    bm[c] &= cur_avail
                while hi >= lo and not bm[hi]:
                    hi -= 1
                if hi < lo or rc > d * hi:
                    return 0
        return 0

    return dfs(full, n, limit, bm_copy, lo0, hi0, avail_init)


def solve_component(
    rem_in: int, subs_in: list[int], max_u: int = 40, pre_masked: bool = False
) -> int:
    """Solve a single reduced connected component exactly."""
    bc = int.bit_count
    bits = BITS
    forced, rem, subs, inc = reduce_instance(rem_in, subs_in, max_u, pre_masked)
    if forced == -1:
        return -1
    if rem == 0:
        return forced

    # Connected components check with early exit as soon as whole universe is reached
    comp = rem & -rem
    while True:
        nxt = comp
        for s in subs:
            if s & comp:
                nxt |= s
                if nxt == rem:
                    comp = rem
                    break
        if nxt == comp:
            break
        comp = nxt

    if comp != rem:
        total = forced
        rest = rem
        while rest:
            c = rest & -rest
            while True:
                nxt = c
                for s in subs:
                    if s & c:
                        nxt |= s
                if nxt == c:
                    break
                c = nxt
            c_subs = [s for s in subs if s & c]
            ans = solve_component(c, c_subs, max_u, True)
            if ans == -1:
                return -1
            total += ans
            rest &= ~c
        return total

    n = bc(rem)
    m = len(subs)
    max1 = bc(subs[0])

    if max1 == 1:
        return forced + n
    if max1 == 2:
        elem_bits = []
        x = rem
        while x:
            b = x & -x
            elem_bits.append(b)
            x ^= b
        b2i = {b: i for i, b in enumerate(elem_bits)}
        edges = []
        for s in subs:
            if bc(s) == 2:
                b1 = s & -s
                b2 = s ^ b1
                edges.append((b2i[b1], b2i[b2]))
        return forced + n - max_matching_blossom(n, edges)

    # Lightweight O(n + m) dicts reusing inc directly from reduce_instance
    sub_b = {bits[j]: s for j, s in enumerate(subs)}
    inc_b: dict[int, int] = {}
    elem_bits = []
    x = rem
    while x:
        b = x & -x
        elem_bits.append(b)
        inc_b[b] = inc[b.bit_length() - 1]
        x ^= b

    # Fast Lower Bound 1: Top-k subset size sum
    acc = 0
    lb = 0
    for s in subs:
        acc += bc(s)
        lb += 1
        if acc >= n:
            break

    # Fast Primal UB Pass 1: Max-cov greedy + 2-for-1
    ub, best_cover = greedy_max_cov(rem, subs, inc_b, sub_b, max1)
    if lb >= ub:
        return forced + ub

    # Build adj_b, cov_idx_b, and deg_sum ds_b in ONE single pass over subs bits
    adj_b: dict[int, int] = {b: 0 for b in elem_bits}
    cov_idx_b: dict[int, list[int]] = {b: [] for b in elem_bits}
    ds_b: dict[int, int] = {b: 0 for b in elem_bits}
    for j, s in enumerate(subs):
        sz = bc(s)
        y = s
        while y:
            b = y & -y
            adj_b[b] |= s
            cov_idx_b[b].append(j)
            ds_b[b] += sz
            y ^= b
    not_adj_b = {b: rem & ~a for b, a in adj_b.items()}
    adj_sz_b = {b: bc(a) for b, a in adj_b.items()}
    elem_bits.sort(key=lambda b: (len(cov_idx_b[b]), adj_sz_b[b]))

    # Fast Lower Bound 2: Static greedy packing in (freq, adj_size) order
    p1 = 0
    av = rem
    for b in elem_bits:
        if av & b:
            p1 += 1
            av &= not_adj_b[b]
            if not av:
                break
    if p1 > lb:
        lb = p1
    if lb >= ub:
        return forced + ub

    # Fast Primal UB Pass 2: MRV greedy + 2-for-1
    ub, best_cover = greedy_mrv_cover(rem, elem_bits, inc_b, sub_b, max1, ub, best_cover)
    if lb >= ub:
        return forced + ub

    # Fast Lower Bound 3: Steep-Power Weighted Water-Filling Dual Ascent (ds^3 + adj^4 + free RCVE)
    duals: list[tuple[int, list[int]]] = []
    same_sz = max1 == bc(subs[-1])
    ds_vals = ds_b.values()
    ds_const = min(ds_vals) == max(ds_vals)

    if not (same_sz and ds_const):
        w_ds3 = {b: 1 for b in elem_bits} if ds_const else make_power_weights(ds_b, 3)
        lb_d, ty_d, sl_d = fast_inc_waterfill(elem_bits, rem, subs, cov_idx_b, w_ds3)
        duals.append((ty_d, sl_d))
        if lb_d > lb:
            lb = lb_d
        if lb >= ub:
            return forced + ub

    adj_vals = adj_sz_b.values()
    adj_const = min(adj_vals) == max(adj_vals)
    if not adj_const:
        w_a4 = make_power_weights(adj_sz_b, 4)
        lb_a, ty_a, sl_a = fast_inc_waterfill(elem_bits, rem, subs, cov_idx_b, w_a4)
        duals.append((ty_a, sl_a))
        if lb_a > lb:
            lb = lb_a
        if lb >= ub:
            return forced + ub

    max2 = max1 + (bc(subs[1]) if m > 1 else 0)

    # Build bm0 ONCE (zero rebuild across limits or RCVE)
    bm0 = [0] * (max1 + 1)
    for j, s in enumerate(subs):
        bm0[bc(s)] |= bits[j]
    all_avail = (1 << m) - 1

    # Phase 1: Zero-restart probe-triggered Bit-Parallel DPLL with FREE waterfill RCVE
    hit_budget = False
    irg_done = False
    cur_limit = lb
    while cur_limit < ub:
        w_lim = W_DUAL * cur_limit
        avail_lim = all_avail
        for ty, sl in duals:
            max_sl = w_lim - ty
            if max_sl < W_DUAL:
                for j in range(m):
                    if sl[j] > max_sl:
                        avail_lim &= ~bits[j]

        if avail_lim != all_avail:
            dead = False
            for b in elem_bits:
                if not (inc_b[b] & avail_lim):
                    dead = True
                    break
            if dead:
                cur_limit += 1
                continue

        if cur_limit <= 3:
            res = run_bitpar_dpll(
                n, rem, subs, cur_limit, inc_b, not_adj_b, sub_b, bm0, avail_lim, budget=0
            )
        else:
            def _probe():
                nonlocal irg_done, ub, best_cover
                irg_done = True
                ub, best_cover = irg_local_ub(
                    rem, elem_bits, inc_b, sub_b, max1, max2, cur_limit, ub, best_cover, rounds=14
                )
                return ub <= cur_limit

            use_probe = not irg_done and cur_limit >= 5
            res = run_bitpar_dpll(
                n,
                rem,
                subs,
                cur_limit,
                inc_b,
                not_adj_b,
                sub_b,
                bm0,
                avail_lim,
                budget=2500,
                probe_at=300 if use_probe else 0,
                probe_cb=_probe if use_probe else None,
            )

        if res == 1:
            return forced + (ub if ub < cur_limit else cur_limit)
        if res == -1:
            hit_budget = True
            break
        cur_limit += 1

    if not hit_budget:
        return forced + ub

    # Phase 2: Safety-net Compact Dual Simplex LP + RCVE + dual-table pruning for extreme instances
    Y_b, D, Z, primal_x = solve_dual_lp(elem_bits, subs, ub)
    if D > 0:
        lp_lb = (Z + D - 1) // D
        if lp_lb > cur_limit:
            cur_limit = lp_lb
        if cur_limit >= ub:
            return forced + ub
        ub = lp_guided_ub(rem, subs, primal_x, ub, inc_b, sub_b, max1)
        if cur_limit >= ub:
            return forced + ub

    col_y = []
    if D > 0:
        for s in subs:
            cy = 0
            y = s
            while y:
                b = y & -y
                cy += Y_b[b]
                y ^= b
            col_y.append(cy)

    for limit in range(cur_limit, ub):
        avail_lim = all_avail
        if D > 0:
            min_col_y = Z + D - D * limit
            if min_col_y > 0:
                for j, cy in enumerate(col_y):
                    if cy < min_col_y:
                        avail_lim &= ~bits[j]
        if avail_lim != all_avail:
            dead = False
            for b in elem_bits:
                if not (inc_b[b] & avail_lim):
                    dead = True
                    break
            if dead:
                continue

        if (
            run_bitpar_dpll(
                n,
                rem,
                subs,
                limit,
                inc_b,
                not_adj_b,
                sub_b,
                bm0,
                avail_lim,
                budget=0,
                Y_b=Y_b if D > 0 else None,
                D=D,
            )
            == 1
        ):
            return forced + limit

    return forced + ub


def solve_instance(u: int, subs: list[int]) -> int:
    return solve_component((1 << u) - 1, subs, u, True)


def solve_text(data: str) -> str:
    it = map(int, data.split())
    nxt = it.__next__
    try:
        t = nxt()
    except StopIteration:
        return ""
    out = []
    bits = BITS
    for _ in range(t):
        u = nxt()
        m = nxt()
        subs = []
        for _ in range(m):
            k = nxt()
            mask = 0
            for _ in range(k):
                mask |= bits[nxt()]
            if mask:
                subs.append(mask)
        out.append(str(solve_instance(u, subs)))
    return "\n".join(out) + "\n"


def main() -> None:
    if len(sys.argv) == 3:
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    else:
        in_dir, out_dir = "/input", "/output"

    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in os.listdir(in_dir):
            if name.endswith(".in"):
                in_path = os.path.join(in_dir, name)
                out_path = os.path.join(out_dir, name[:-3] + ".out")
                with open(in_path, "r") as f:
                    res = solve_text(f.read())
                with open(out_path, "w") as f:
                    f.write(res)
    else:
        data = sys.stdin.read()
        if data:
            sys.stdout.write(solve_text(data))


if __name__ == "__main__":
    main()
