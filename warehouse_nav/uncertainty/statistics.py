"""Observable action disagreement, not a calibrated collision probability."""
import numpy as np

SCORE_VERSION = "first-action-rms-medoid-v1"

def candidate_statistics(candidates):
    """[B,K,2] normalized actions -> sampled medoid and RMS disagreement."""
    a = np.asarray(candidates, dtype=np.float64)
    if a.ndim != 3 or a.shape[1] < 2 or a.shape[2] != 2:
        raise ValueError("Expected [B,K>=2,2]")
    if not np.isfinite(a).all() or (np.abs(a)>1.00001).any():
        raise ValueError("Invalid normalized action candidates")
    delta = a-a.mean(axis=1, keepdims=True)
    d2 = np.sum(delta**2, axis=-1)
    idx = d2.argmin(axis=1)
    return a[np.arange(len(a)), idx].astype(np.float32), np.sqrt(d2.mean(axis=1))

def auroc(scores, labels):
    s=np.asarray(scores); y=np.asarray(labels,dtype=bool)
    pos=y.sum(); neg=len(y)-pos
    if not pos or not neg:return None
    order=np.argsort(s,kind="stable"); ranks=np.empty(len(s),float)
    i=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[order[j]]==s[order[i]]:j+=1
        ranks[order[i:j]]=(i+j+1)/2
        i=j
    return float((ranks[y].sum()-pos*(pos+1)/2)/(pos*neg))

def calibrate(scores, errors, target_coverage=.8, error_threshold=.2):
    s=np.asarray(scores,float); e=np.asarray(errors,float)
    if s.ndim!=1 or s.shape!=e.shape or not len(s) or not np.isfinite(s).all() or not np.isfinite(e).all() or (s<0).any() or (e<0).any():
        raise ValueError("Expected finite nonnegative score and error vectors")
    if not 0<target_coverage<=1 or not error_threshold>0:
        raise ValueError("Invalid coverage/error threshold")
    high=e>error_threshold
    def at(c):
        # Lowest order statistic reaching requested empirical coverage; ties retained.
        threshold=float(np.sort(s)[max(0,int(np.ceil(c*len(s)))-1)])
        keep=s<=threshold
        return dict(target_coverage=c,threshold=threshold,coverage=float(keep.mean()),
                    accepted_mean_error=float(e[keep].mean()),accepted_large_error_rate=float(high[keep].mean()),
                    rejected_large_error_rate=float(high[~keep].mean()) if (~keep).any() else None)
    return dict(n=len(s),error_threshold=error_threshold,mean_error=float(e.mean()),
                large_error_rate=float(high.mean()),auroc_large_error=auroc(s,high),
                selected=at(target_coverage),risk_coverage=[at(c) for c in (.25,.5,.75,.8,.9,1.)])

class Gate:
    """Enter on high disagreement; exit after consecutive low-score steps."""
    def __init__(self,threshold,release_ratio=.8,hold_steps=3):
        if not np.isfinite(threshold) or threshold<0 or not 0<release_ratio<=1 or hold_steps<1:
            raise ValueError("Invalid gate parameters")
        self.threshold=threshold;self.release=threshold*release_ratio;self.hold_steps=hold_steps
        self.active=False;self.low_count=0
    def update(self,score):
        if not np.isfinite(score) or score>self.threshold:
            self.active=True;self.low_count=0
        elif self.active:
            self.low_count=self.low_count+1 if score<=self.release else 0
            if self.low_count>=self.hold_steps:self.active=False;self.low_count=0
        return self.active

def decide(mode,proposal,uncertain,proposal_feasible,fallback,is_feasible):
    """Only selected supervised modes invoke fallback. Invalid outputs stop."""
    if mode not in ("raw","uncertainty","shield","hybrid"):raise ValueError("Invalid mode")
    if proposal is None or not np.isfinite(proposal).all():return np.zeros(2,np.float32),"stop","invalid_prediction"
    u=mode in ("uncertainty","hybrid") and uncertain
    s=mode in ("shield","hybrid") and not proposal_feasible
    if not (u or s):return proposal,"learned","none"
    reason="both" if u and s else "uncertainty" if u else "shield"
    a,blocked=fallback()
    if blocked or not np.isfinite(a).all() or not is_feasible(a):
        return np.zeros(2,np.float32),"stop",reason
    return a,"fallback",reason
