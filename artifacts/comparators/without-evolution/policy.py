import numpy as np

def score(state, ctx):
    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    K = int(bitrates.size)
    if K == 0:
        return np.array([], dtype=float)

    bitrates = np.asarray(bitrates, dtype=float).copy()
    bitrates[~np.isfinite(bitrates)] = 1.0
    bitrates[bitrates <= 0] = 1.0

    chunk_len_s = float(ctx.get("chunk_len_s", 4.0))
    if not np.isfinite(chunk_len_s) or chunk_len_s <= 0:
        chunk_len_s = 4.0

    smooth_penalty = float(ctx.get("smooth_penalty", 1.0))
    if not np.isfinite(smooth_penalty):
        smooth_penalty = 1.0

    rebuf_penalty = float(ctx.get("rebuf_penalty", 4.3))
    if not np.isfinite(rebuf_penalty) or rebuf_penalty < 0:
        rebuf_penalty = 4.3

    buffer_max_s = float(ctx.get("buffer_max_s", 30.0))
    if not np.isfinite(buffer_max_s) or buffer_max_s <= 0:
        buffer_max_s = 30.0

    link_rtt_s = float(ctx.get("link_rtt_s", 0.08))
    if not np.isfinite(link_rtt_s) or link_rtt_s < 0:
        link_rtt_s = 0.08

    buffer_s = float(state.get("buffer_s", 0.0))
    if not np.isfinite(buffer_s) or buffer_s < 0:
        buffer_s = 0.0

    last_idx = int(state.get("last_bitrate_idx", 0))
    if last_idx < 0 or last_idx >= K:
        last_idx = 0

    next_sizes = np.asarray(state.get("next_chunk_sizes_bytes", []), dtype=float).reshape(-1)
    future = np.asarray(state.get("future_chunk_sizes_bytes", []), dtype=float)

    if future.size == 0:
        future = np.empty((0, K), dtype=float)
    elif future.ndim == 1:
        if future.size == K:
            future = future.reshape(1, K)
        else:
            future = np.empty((0, K), dtype=float)
    elif future.ndim != 2 or future.shape[1] != K:
        future = np.empty((0, K), dtype=float)

    if next_sizes.size != K:
        if future.shape[0] > 0:
            next_sizes = np.asarray(future[0], dtype=float).copy()
        else:
            next_sizes = np.full(K, np.nan, dtype=float)
    else:
        next_sizes = next_sizes.copy()

    chunk_remain = int(state.get("chunk_remain", 1))
    if chunk_remain <= 0:
        chunk_remain = 1

    if future.shape[0] > 0:
        H = min(5, int(future.shape[0]), chunk_remain)
    else:
        H = min(1, chunk_remain)
    H = max(1, H)

    hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float).reshape(-1)
    if hist.size > 0:
        hist = hist[np.isfinite(hist)]
        hist = hist[hist > 1e-6]

    if hist.size > 0:
        recent = hist[-8:]
        med = float(np.median(recent))
        mad = float(np.median(np.abs(recent - med)))
        lower = max(1e-6, med - 0.8 * mad)
        low = max(1e-6, float(np.min(recent)) * 0.85)
        scenarios = np.concatenate([recent, np.array([lower, low], dtype=float)])
    else:
        base = max(0.05, float(bitrates[0]) / 1000.0 * 1.5)
        if buffer_s > 8.0:
            base = max(base, float(bitrates[-1]) / 1000.0 * 0.6)
        scenarios = np.array([base * 0.75, base], dtype=float)

    scenarios = np.asarray(scenarios, dtype=float).reshape(-1)
    scenarios = scenarios[np.isfinite(scenarios) & (scenarios > 1e-6)]
    if scenarios.size == 0:
        scenarios = np.array([max(0.05, float(bitrates[0]) / 1000.0 * 1.5)], dtype=float)

    scores = np.empty(K, dtype=float)

    for j in range(K):
        vals = []

        for tput in scenarios:
            buffer_sim = buffer_s
            total = 0.0

            for pos in range(H):
                if pos == 0:
                    size = float(next_sizes[j]) if j < next_sizes.size else np.nan
                    if (not np.isfinite(size) or size <= 0) and future.shape[0] > 0:
                        size = float(future[0, j])
                else:
                    if pos < future.shape[0]:
                        size = float(future[pos, j])
                    else:
                        size = float(next_sizes[j]) if j < next_sizes.size else np.nan

                if not np.isfinite(size) or size <= 0:
                    size = float(bitrates[j]) * 125.0 * chunk_len_s

                download_time = (size * 8.0) / (tput * 1e6) + link_rtt_s
                if not np.isfinite(download_time) or download_time < 0:
                    download_time = 0.0

                if buffer_sim < download_time:
                    rebuf = download_time - buffer_sim
                    buffer_sim = 0.0
                else:
                    rebuf = 0.0
                    buffer_sim -= download_time

                buffer_sim += chunk_len_s
                if buffer_sim > buffer_max_s:
                    buffer_sim = buffer_max_s

                switch_pen = 0.0
                if pos == 0:
                    prev_kbps = float(bitrates[last_idx])
                    switch_pen = smooth_penalty * abs(float(bitrates[j]) - prev_kbps) / 1000.0

                total += float(bitrates[j]) / 1000.0 - switch_pen - rebuf_penalty * rebuf

            total += 0.02 * min(buffer_sim, buffer_max_s)
            vals.append(total)

        vals = np.asarray(vals, dtype=float)
        vals = np.nan_to_num(vals, nan=-1e9, posinf=1e9, neginf=-1e9)

        mean_v = float(np.mean(vals))
        worst_v = float(np.min(vals))
        if vals.size >= 4:
            q25 = float(np.percentile(vals, 25))
        else:
            q25 = worst_v

        scores[j] = 0.55 * mean_v + 0.30 * q25 + 0.15 * worst_v

    scores = np.nan_to_num(scores, nan=0.0, posinf=1e12, neginf=-1e12)
    return scores
