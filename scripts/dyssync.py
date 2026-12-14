"""Regional timing (dyssynchrony) features of the Penrose cycle: per auto beat, from the 6 wedge cavity-area curves (channel 3 of the segment trajectories: area(t)/area(0)-1, A4C layout = walls {0,1,2} and {3,4,5}, slabs base->apex within a wall) and the strain-along-u curves (channel 1).
Features (per beat, then median over beats): t_sd = SD over the 6 wedges of the time of peak shrinkage (fraction of the beat; systole = frames up to the global minimum of the mean curve); t_opp = mean |t_k - t_{k+3}| (opposite walls, same slab: septal-lateral delay without needing the side); t_long = mean over walls of (max - min) over the three slabs (base-apex delay); a_cv = coefficient of variation of the peak shrinkage over wedges; a_opp = mean |A_k - A_{k+3}| / mean A; r_sd = SD over wedges of the time at which the curve returns to 90% of its ED value (diastolic recovery timing); s_sd = SD of the time of peak (most negative) strain along u.
Usage: from scripts.dyssync import beat_feats, video_feats"""
import numpy as np

NAMES = ["t_sd", "t_opp", "t_long", "a_cv", "a_opp", "r_sd", "s_sd"]


def beat_feats(F):
    """F (6, T, 4) float. Returns 7 features or NaNs."""
    a = F[:, :, 3].astype(np.float64); u = F[:, :, 1].astype(np.float64); T = a.shape[1]; g = a.mean(0); ks = max(int(np.argmin(g)), 3); amp = -a[:, :ks + 1].min(1); tp = a[:, :ks + 1].argmin(1) / (T - 1.0)
    if not np.isfinite(a).all() or amp.mean() < 1e-3:
        return [np.nan] * 7
    t_sd = tp.std(); t_opp = np.abs(tp[:3] - tp[3:]).mean(); t_long = np.mean([tp[:3].max() - tp[:3].min(), tp[3:].max() - tp[3:].min()]); a_cv = amp.std() / amp.mean(); a_opp = np.abs(amp[:3] - amp[3:]).mean() / amp.mean()
    rec = []
    for s in range(6):
        post = np.nonzero(a[s, ks:] > -0.1 * amp[s])[0]; rec.append((ks + (post[0] if len(post) else T - 1 - ks)) / (T - 1.0))
    return [t_sd, t_opp, t_long, a_cv, a_opp, float(np.std(rec)), float(u[:, :ks + 1].argmin(1).std() / (T - 1.0))]


def video_feats(Fb):
    if len(Fb) == 0:
        return [np.nan] * 7
    B = np.array([beat_feats(f.astype(np.float32)) for f in Fb]); return list(np.nanmedian(B, 0)) if np.isfinite(B).any() else [np.nan] * 7
