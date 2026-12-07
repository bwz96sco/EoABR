import numpy as np

def score(state, ctx):
    H_MAX = 5
    SAFETY = 0.85
    LOW_BUFFER_S = 4.0
    TERMINAL_RISK_WEIGHT = 0.5
    RISK_WEIGHT = 0.25
    DEFAULT_CHUNK_LEN = 4.0
    DEFAULT_SMOOTH = 1.0
    DEFAULT_REBUF = 4.0
    DEFAULT_BUFFER_MAX = 30.0

    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    K = bitrates.size
    if K == 0:
        return np.array([], dtype=float)

    safe_bitrates = np.where(np.isfinite(bitrates) & (bitrates > 0.0), bitrates, 1.0)

    chunk_len = float(ctx.get("chunk_len_s", DEFAULT_CHUNK_LEN))
    if not np.isfinite(chunk_len) or chunk_len <= 0:
        chunk_len = DEFAULT_CHUNK_LEN

    smooth = float(ctx.get("smooth_penalty", DEFAULT_SMOOTH))
    if not np.isfinite(smooth) or smooth < 0:
        smooth = DEFAULT_SMOOTH

    rebuf_pen = float(ctx.get("rebuf_penalty", DEFAULT_REBUF))
    if not np.isfinite(rebuf_pen) or rebuf_pen < 0:
        rebuf_pen = DEFAULT_REBUF

    buffer_max = float(ctx.get("buffer_max_s", DEFAULT_BUFFER_MAX))
    if not np.isfinite(buffer_max) or buffer_max <= 0:
        buffer_max = DEFAULT_BUFFER_MAX

    rtt = float(ctx.get("link_rtt_s", 0.0))
    if not np.isfinite(rtt) or rtt < 0:
        rtt = 0.0

    buffer_s = float(state.get("buffer_s", 0.0))
    if not np.isfinite(buffer_s) or buffer_s < 0:
        buffer_s = 0.0
    buffer_s = min(buffer_s, buffer_max)

    last_idx = int(state.get("last_bitrate_idx", 0))
    if last_idx < 0 or last_idx >= K:
        last_idx = 0

    thr_hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float).reshape(-1)
    thr_valid = thr_hist[np.isfinite(thr_hist) & (thr_hist > 1e-6)]

    if thr_valid.size == 0:
        thr_mbps = max(0.5, safe_bitrates[0] / 1000.0)
    else:
        q = np.quantile(thr_valid, 0.2)
        thr_mbps = max(0.05, SAFETY * float(q))

    recent_rebuf = float(state.get("rebuffer_sec", 0.0))
    if np.isfinite(recent_rebuf) and recent_rebuf > 0:
        thr_mbps *= max(0.7, 1.0 - 0.1 * min(recent_rebuf, 3.0))
    thr_mbps = max(thr_mbps, 1e-3)

    chunk_remain = int(state.get("chunk_remain", H_MAX))
    if chunk_remain < 1:
        chunk_remain = 1

    future = state.get("future_chunk_sizes_bytes", np.array([]))
    if isinstance(future, np.ndarray):
        future_arr = future
    else:
        try:
            future_arr = np.asarray(future, dtype=float)
        except Exception:
            future_arr = np.array([])

    next_sizes = np.asarray(state.get("next_chunk_sizes_bytes", np.array([])), dtype=float).reshape(-1)

    if future_arr is not None and future_arr.ndim == 2 and future_arr.size > 0:
        H = min(H_MAX, future_arr.shape[0], chunk_remain)
    else:
        H = min(H_MAX, chunk_remain)
    H = max(1, H)

    sizes = np.empty((H, K), dtype=float)

    for row in range(H):
        for idx in range(K):
            size_val = np.nan

            if future_arr is not None and future_arr.ndim == 2 and row < future_arr.shape[0] and idx < future_arr.shape[1]:
                size_val = future_arr[row, idx]

            if (not np.isfinite(size_val)) or size_val <= 0:
                if row == 0 and next_sizes.size == K:
                    size_val = next_sizes[idx]

            if (not np.isfinite(size_val)) or size_val <= 0:
                if next_sizes.size == K:
                    size_val = next_sizes[idx]

            if (not np.isfinite(size_val)) or size_val <= 0:
                size_val = safe_bitrates[idx] * 1000.0 / 8.0 * chunk_len

            sizes[row, idx] = float(size_val)

    def step(buffer, last, idx, size_bytes):
        if size_bytes <= 0 or not np.isfinite(size_bytes):
            size_bytes = safe_bitrates[idx] * 1000.0 / 8.0 * chunk_len

        download_s = size_bytes * 8.0 / (thr_mbps * 1e6) + rtt
        if not np.isfinite(download_s) or download_s < 0:
            download_s = chunk_len

        rebuffer = max(0.0, download_s - buffer)
        remaining = max(0.0, buffer - download_s)
        new_buffer = remaining + chunk_len
        if new_buffer > buffer_max:
            new_buffer = buffer_max

        switch = abs(safe_bitrates[idx] - safe_bitrates[last]) / 1000.0
        q = safe_bitrates[idx] / 1000.0 - smooth * switch - rebuf_pen * rebuffer
        return q, new_buffer, rebuffer

    def base_choice(buffer, last, row):
        best_idx = 0
        best_val = -np.inf

        for idx in range(K):
            q, new_buf, _ = step(buffer, last, idx, sizes[row, idx])

            risk = 0.0
            if new_buf < LOW_BUFFER_S:
                risk = RISK_WEIGHT * (LOW_BUFFER_S - new_buf) * rebuf_pen

            bitrate_mbps = safe_bitrates[idx] / 1000.0
            if bitrate_mbps > thr_mbps and new_buf < buffer_max * 0.5:
                risk += (
                    0.2
                    * rebuf_pen
                    * (bitrate_mbps - thr_mbps)
                    / max(thr_mbps, 1e-6)
                    * (buffer_max * 0.5 - new_buf)
                )

            val = q - risk
            if val > best_val:
                best_val = val
                best_idx = idx

        return best_idx

    def rollout(first_idx):
        buf = buffer_s
        last = last_idx
        total = 0.0

        q, buf, _ = step(buf, last, first_idx, sizes[0, first_idx])
        total += q
        last = first_idx

        for row in range(1, H):
            idx = base_choice(buf, last, row)
            q, buf, _ = step(buf, last, idx, sizes[row, idx])
            total += q
            last = idx

        if buf < LOW_BUFFER_S:
            total -= TERMINAL_RISK_WEIGHT * (LOW_BUFFER_S - buf) * rebuf_pen

        return total

    scores = np.empty(K, dtype=float)
    for i in range(K):
        scores[i] = rollout(i)

    return scores
