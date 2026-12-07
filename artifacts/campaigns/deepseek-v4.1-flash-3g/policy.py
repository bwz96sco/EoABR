import numpy as np


def score(state, ctx):
    def _f(d, key, default):
        try:
            v = float(d.get(key, default))
        except Exception:
            return float(default)
        if not np.isfinite(v):
            return float(default)
        return v

    def _i(d, key, default):
        try:
            return int(d.get(key, default))
        except Exception:
            return int(default)

    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    K = int(bitrates.size)
    if K == 0:
        return np.array([], dtype=float)

    finite_br = np.isfinite(bitrates)
    positive = finite_br & (bitrates > 0.0)

    if np.any(positive):
        fill_br = float(np.min(bitrates[positive]))
    else:
        fill_br = 1.0
    if not np.isfinite(fill_br) or fill_br <= 0.0:
        fill_br = 1.0

    br = np.where(positive, bitrates, fill_br).astype(float, copy=True)

    chunk_len = _f(ctx, "chunk_len_s", 4.0)
    if chunk_len <= 0.0:
        chunk_len = 4.0

    smooth = _f(ctx, "smooth_penalty", 1.0)
    if smooth < 0.0:
        smooth = 0.0

    rebuf_p = _f(ctx, "rebuf_penalty", 4.3)
    if rebuf_p < 0.0:
        rebuf_p = 0.0

    buffer_max = _f(ctx, "buffer_max_s", 30.0)
    if buffer_max <= 0.0:
        buffer_max = 30.0

    rtt = _f(ctx, "link_rtt_s", 0.0)
    if rtt < 0.0:
        rtt = 0.0

    buffer_s = _f(state, "buffer_s", 0.0)
    buffer_s = min(buffer_max, max(0.0, buffer_s))
    buffer_ratio = buffer_s / buffer_max

    try:
        last_v = int(state.get("last_bitrate_idx", 0))
    except Exception:
        last_v = 0
    last_idx = max(0, min(K - 1, last_v))
    last_br = float(br[last_idx])

    last_reb = _f(state, "rebuffer_sec", 0.0)
    if last_reb < 0.0:
        last_reb = 0.0

    try:
        rem_raw = int(state.get("chunk_remain", 10**9))
    except Exception:
        rem_raw = 10**9
    if rem_raw < 0:
        rem_raw = 0
    finite_rem = rem_raw < 10**8
    rem = rem_raw

    try:
        hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float).reshape(-1)
    except Exception:
        hist = np.array([], dtype=float)
    hist = hist[np.isfinite(hist) & (hist > 1e-6)]

    if hist.size == 0:
        base = max(0.08, 0.72 * max(last_br / 1000.0, fill_br / 1000.0))
        bws = base * np.array([0.55, 0.75, 0.95, 1.20, 1.55], dtype=float)
        wts = np.array([0.75, 1.10, 1.00, 0.55, 0.25], dtype=float)
    else:
        recent = hist[-min(10, hist.size):].astype(float, copy=True)
        n = int(recent.size)
        weights = np.linspace(0.70, 1.55, n, dtype=float)

        q10, q50, q90 = np.percentile(recent, [10.0, 50.0, 90.0])
        extra = np.array(
            [
                max(1e-6, q10 * 0.75),
                max(1e-6, q50),
                max(1e-6, q90 * 1.08),
            ],
            dtype=float,
        )
        extra_w = np.array([0.75, 0.65, 0.30], dtype=float)

        bws = np.concatenate([recent, extra])
        wts = np.concatenate([weights, extra_w])

    good_bw = np.isfinite(bws) & (bws > 1e-6)
    bws = bws[good_bw].astype(float, copy=False)
    wts = wts[good_bw].astype(float, copy=False)

    if bws.size == 0:
        bws = np.array([0.10], dtype=float)
        wts = np.array([1.0], dtype=float)

    wts = np.where(np.isfinite(wts) & (wts > 0.0), wts, 1.0)
    wsum = float(np.sum(wts))
    if wsum <= 0.0:
        wts = np.ones(bws.size, dtype=float)
        wsum = float(bws.size)
    w_norm = wts / wsum

    try:
        future = np.asarray(
            state.get("future_chunk_sizes_bytes", np.empty((0, K), dtype=float)),
            dtype=float,
        )
    except Exception:
        future = np.empty((0, K), dtype=float)

    if future.ndim == 1:
        if future.size == K:
            future = future.reshape(1, K)
        else:
            future = np.empty((0, K), dtype=float)

    if future.ndim != 2 or future.shape[1] != K:
        future = np.empty((0, K), dtype=float)

    try:
        next_sizes = np.asarray(
            state.get("next_chunk_sizes_bytes", []), dtype=float
        ).reshape(-1)
    except Exception:
        next_sizes = np.array([], dtype=float)

    if next_sizes.size != K:
        next_sizes = np.array([], dtype=float)

    rows = int(future.shape[0]) if future.ndim == 2 else 0

    if finite_rem:
        rem_h = max(1, min(3, rem if rem > 0 else 1))
    else:
        rem_h = 3

    if rows > 0:
        H = min(3, rows, rem_h)
    else:
        H = 1
    H = max(1, int(H))

    if finite_rem and rem <= 1:
        H = 1

    S = np.empty((H, K), dtype=float)
    for h in range(H):
        for i in range(K):
            nominal = max(1.0, float(br[i]) * 125.0 * chunk_len)
            size = nominal

            if h == 0:
                if next_sizes.size == K and np.isfinite(next_sizes[i]) and next_sizes[i] > 0.0:
                    size = float(next_sizes[i])
                elif rows > 0 and np.isfinite(future[0, i]) and future[0, i] > 0.0:
                    size = float(future[0, i])
            else:
                if rows > h and np.isfinite(future[h, i]) and future[h, i] > 0.0:
                    size = float(future[h, i])

            if not np.isfinite(size) or size <= 0.0:
                size = nominal
            S[h, i] = size

    target = min(buffer_max, max(1.8 * chunk_len, 0.18 * buffer_max))
    if last_reb > 0.0:
        target = min(buffer_max, target + min(2.5, 0.55 * last_reb))
    if finite_rem and rem <= 1:
        target = 0.0

    risk_av = 0.25 + 0.60 * (1.0 - buffer_ratio) ** 1.5
    future_weight = 0.10 + 0.20 * risk_av
    tail_weight = 0.06 + 0.16 * risk_av
    short_coeff = rebuf_p * (0.010 + 0.030 * risk_av)
    tau = max(1.0, 0.5 * chunk_len)

    scores = np.empty(K, dtype=float)

    for i in range(K):
        bi = float(br[i])
        quality = bi / 1000.0
        switch_pen = smooth * abs(bi - last_br) / 1000.0

        sizes_i = S[:, i]

        imms = np.empty(bws.size, dtype=float)
        futs = np.empty(bws.size, dtype=float)
        finals = np.empty(bws.size, dtype=float)

        for sidx, bw_value in enumerate(bws):
            bw = max(float(bw_value), 1e-6)

            cum = 0.0
            max_def_all = 0.0
            d0 = 0.0

            for h in range(H):
                download = float(sizes_i[h]) * 8.0 / (bw * 1.0e6) + rtt
                if h == 0:
                    d0 = download

                cum += download
                allowed = buffer_s + h * chunk_len
                deficit = cum - allowed
                if deficit > max_def_all:
                    max_def_all = deficit

            imm = max(0.0, d0 - buffer_s)
            fut = max(0.0, max_def_all - imm)
            final_no_rebuffer = buffer_s + H * chunk_len - cum

            imms[sidx] = imm
            futs[sidx] = fut
            finals[sidx] = final_no_rebuffer

        E_im = float(np.sum(w_norm * imms))
        E_fut = float(np.sum(w_norm * futs))

        order = np.argsort(futs)
        cw = np.cumsum(w_norm[order])
        mask = cw >= 0.70

        if np.any(mask):
            tail_fut = float(
                np.sum(futs[order][mask] * w_norm[order][mask])
                / max(float(np.sum(w_norm[order][mask])), 1e-12)
            )
        else:
            tail_fut = float(np.max(futs)) if futs.size > 0 else 0.0

        short = np.maximum(0.0, target - np.maximum(0.0, finals))
        soft_short = (short * short) / (short + tau)
        E_short = float(np.sum(w_norm * soft_short))
        mean_final = float(np.sum(w_norm * np.maximum(0.0, finals)))

        sc = quality - switch_pen - rebuf_p * E_im
        sc -= rebuf_p * (future_weight * E_fut + tail_weight * tail_fut)
        sc -= short_coeff * E_short
        sc += 0.002 * min(mean_final, target) / max(chunk_len, 1.0)
        sc += 1e-12 * (i + 1)

        scores[i] = sc

    scores = np.nan_to_num(scores, nan=-1e300, posinf=1e300, neginf=-1e300)
    scores[~positive] = -1e300
    return scores
