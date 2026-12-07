import numpy as np

def score(state, ctx):
    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    K = bitrates.size
    if K == 0:
        return np.array([], dtype=float)
    buffer_s = float(state.get("buffer_s", 0.0))
    last_idx = int(np.clip(state.get("last_bitrate_idx", 0), 0, K-1))
    next_sizes = np.asarray(state.get("next_chunk_sizes_bytes", []), dtype=float).reshape(-1)
    future_sizes = np.asarray(state.get("future_chunk_sizes_bytes", []), dtype=float)
    chunk_len = float(ctx.get("chunk_len_s", 4.0))
    smooth_p = float(ctx.get("smooth_penalty", 1.0))
    rebuf_p = float(ctx.get("rebuf_penalty", 4.3))
    rtt = float(ctx.get("link_rtt_s", 0.05))
    hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float).reshape(-1)
    if hist.size == 0 or not np.any(np.isfinite(hist)):
        tput = 0.6
    else:
        valid = hist[np.isfinite(hist)][-3:]
        tput = max(np.mean(valid), 0.6)
    tp_bps = tput * 1e6
    H = future_sizes.shape[0] if future_sizes.size else 0
    horizon = min(H, 5)
    base_safety = 2.5
    headroom_scale = 0.85
    var_pen_coef = 0.2
    boost = 1.05
    scores = np.full(K, -1e9, dtype=float)
    for i in range(min(K, next_sizes.size)):
        sizes = future_sizes[:horizon, i] if horizon > 0 else next_sizes[i:i+1]
        if sizes.size == 0:
            sizes = next_sizes[i:i+1]
        buf = buffer_s
        min_buf = buffer_s
        total_rebuf = 0.0
        bufs = []
        for sz in sizes:
            dl = (float(sz) * 8.0) / tp_bps + rtt
            rebuf = max(0.0, dl - buf)
            total_rebuf += rebuf
            buf = max(0.0, buf - dl) + chunk_len
            min_buf = min(min_buf, buf)
            bufs.append(buf)
        bitrate_term = boost * bitrates[i] / 1000.0
        smooth_term = smooth_p * abs(bitrates[i] - bitrates[last_idx]) / 1000.0
        rebuf_term = rebuf_p * total_rebuf
        headroom = max(0.0, min_buf - base_safety) * headroom_scale
        var_pen = var_pen_coef * (np.var(bufs) if len(bufs) > 1 else 0.0)
        urgency = max(0.0, min_buf - 4.0) * 0.1
        scores[i] = bitrate_term - smooth_term - rebuf_term + headroom - var_pen + urgency
    return scores
