"""Bootstrap paired metric deltas with validation-video clusters."""
import numpy as np


def weighted_metrics(data, weights):
    """Return (draws, metrics) with ties grouped for weighted average precision."""
    labels, ade, fde, score = data
    positives = labels == 1
    predicted = score > .5
    tp = weights @ (positives & predicted)
    fp = weights @ (~positives & predicted)
    fn = weights @ (positives & ~predicted)
    den = (2*tp+fp+fn)
    f1 = np.divide(2*tp, den, out=np.zeros_like(tp,dtype=float),where=den!=0)
    n = weights.sum(axis=1)
    accuracy = weights @ (positives==predicted) / n

    order = np.argsort(-score,kind='stable')
    thresholds = np.r_[np.flatnonzero(np.diff(score[order])!=0),len(score)-1]
    sorted_weights = weights[:,order]
    total = sorted_weights.cumsum(axis=1)[:,thresholds]
    relevant = (sorted_weights * positives[order]).cumsum(axis=1)[:,thresholds]
    precision = np.divide(relevant,total,out=np.zeros_like(relevant,dtype=float),where=total!=0)
    gained_relevant = np.diff(relevant,axis=1,prepend=0)
    relevant_count = relevant[:,-1]
    ap = np.divide((precision*gained_relevant).sum(axis=1),relevant_count,
                   out=np.zeros_like(relevant_count,dtype=float),where=relevant_count!=0)
    return np.column_stack((weights@ade/n,weights@fde/n,f1,accuracy,ap))


def cluster_bootstrap(frames, reference, candidate, draws=10000):
    """Resample video multiplicities once and share them across methods and seed runs."""
    identity=['series_index','video_id','dataset_id','start_frame','label']
    sample = frames[0][identity]
    for frame in frames[1:]:
        assert frame[identity].equals(sample)
    columns = [f'{p}_{m}' for p in (reference,candidate) for m in ('ADE','FDE','score')]
    keep = np.logical_and.reduce([np.isfinite(f[columns]).all(axis=1).to_numpy() for f in frames])
    assert keep.any()
    labels = sample.label.to_numpy()[keep]
    _, idx = np.unique(sample.video_id.to_numpy()[keep],return_inverse=True)
    nv = int(idx.max()+1)
    rng = np.random.default_rng(0)
    multiplicity = rng.multinomial(nv,np.full(nv,1/nv),size=draws)
    pairs = []
    for frame in frames:
        pairs.append(tuple((labels,*(frame.loc[keep,f'{p}_{m}'].to_numpy()
                                      for m in ('ADE','FDE','score'))) for p in (reference,candidate)))

    def compare(weights):
        return np.mean([weighted_metrics(b,weights)-weighted_metrics(a,weights) for a,b in pairs],axis=0)

    single = compare(np.ones((1,len(labels)),dtype=float))[0]
    computed=[]
    for start in range(0,draws,200):
        weights=multiplicity[start:start+200,idx].astype(np.float64)
        computed.append(compare(weights))
    boot=np.concatenate(computed,axis=0)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    return single,lo,hi,int(keep.sum()),nv
