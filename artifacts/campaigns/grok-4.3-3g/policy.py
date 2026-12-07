import numpy as np
def score(state, ctx):
    bitrates = np.asarray(ctx.get("bitrates_kbps", []), dtype=float).reshape(-1)
    k = bitrates.size
    if k == 0:
        return np.array([], dtype=float)
    buf = float(state.get("buffer_s", 0.0))
    bmax = float(ctx.get("buffer_max_s", 30.0))
    last_idx = int(max(0, min(state.get("last_bitrate_idx", 0), k-1)))
    next_sizes = np.asarray(state.get("next_chunk_sizes_bytes", np.zeros(k)), dtype=float)
    hist = np.asarray(state.get("throughput_hist_mbps", []), dtype=float)
    chunk_len = float(ctx.get("chunk_len_s", 4.0))
    rpen = float(ctx.get("rebuf_penalty", 4.3))
    spen = float(ctx.get("smooth_penalty", 1.0))
    fut_sizes = np.asarray(state.get("future_chunk_sizes_bytes", np.zeros((0, k))), dtype=float)
    H = min(5, fut_sizes.shape[0])
    rtt = float(ctx.get("link_rtt_s", 0.05))
    valid = hist[np.isfinite(hist)] if hist.size > 0 else np.array([])
    if valid.size == 0:
        pred_mbps = 0.5
    else:
        v = np.maximum(valid, 0.01)
        pred_mbps = float(1.0 / np.mean(1.0 / v))
        pred_mbps = max(0.2, min(pred_mbps, 20.0))
    buf_ratio = np.clip(buf / bmax, 0.0, 1.0)
    safety = 0.8 + 0.3 * buf_ratio
    bps = pred_mbps * 1e6 * safety
    scores = np.empty(k, dtype=float)
    last_b = bitrates[last_idx]
    for i in range(k):
        dl_s = rtt + next_sizes[i] * 8.0 / bps
        rebuf = max(0.0, dl_s - buf)
        fut_risk = 0.0
        cum = buf - dl_s + chunk_len
        decay = 0.4
        for h in range(H):
            cum -= fut_sizes[h, i] * 8.0 / bps
            fut_risk += max(0.0, -cum) * (decay ** (h + 1))
        util = bitrates[i] / 1000.0
        switch_pen = spen * abs(bitrates[i] - last_b) / 1000.0 * (1.0 - 0.5 * buf_ratio)
        scores[i] = util - rpen * (rebuf + fut_risk) - switch_pen
    return scores
