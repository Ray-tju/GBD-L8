"""Encode native radar histories in the forecast cell's local physical coordinates."""
import numpy as np

from evaluate_photo_local_transfer import physical_targets
from photo_displacement_candidates import _fit
from photo_field_transfer import field_context
from train_robust_v2_forecast import train_global_context_point_support


FEATURES = ("cell_d", "cell_v", "cell_c", "field_d", "field_v", "field_c",
            "field_iqr_d", "field_iqr_v", "field_iqr_c",
            "cell_minus_field_d", "cell_minus_field_v", "cell_minus_field_c",
            "cadence_over_12min", "trend_over_scale", "interpolation_gap_over_12min")
STEPS = 16


def make_contexts(data, training):
    """Return site -> [acquisition, median/IQR, D/V/C]."""
    if training:
        supports = train_global_context_point_support(data, data["splits"]["joint_all_sources"]["train"])
    return {case["source_id"]:field_context(case, supports[i] if training else case["field_skeleton_point_ids"])
            for i,case in enumerate(data["cases"])}


def _logit(c):
    c = np.clip(c, 1e-4, 1. - 1e-4)
    return np.log(c) - np.log1p(-c)


def _coord_c(c, origin, scale):
    # 4*(sigmoid(z)-.5) == 2*tanh(z/2).
    return 2. * np.tanh((_logit(c) - origin) / (2. * scale))


def encode_history(t, raw, field):
    """Encode [native time, cell, D/V/C] and synchronous field summaries; no targets."""
    t, raw, field = (np.asarray(v,dtype=np.float64) for v in (t,raw,field))
    if (t.ndim != 1 or not len(t) or t[-1] != 0 or np.any(np.diff(t)<=0)
            or raw.ndim!=3 or raw.shape[0]!=len(t) or raw.shape[2]!=3 or field.shape!=(len(t),2,3)):
        raise ValueError("Invalid native elapsed times, cell histories, or field summaries")
    keep=t>=-360.
    t,raw,field=t[keep],raw[keep],field[keep]
    if len(t)<2 or not np.isfinite(t).all() or not np.isfinite(raw[..., (0, 2)]).all() or not np.isfinite(field).all():
        raise ValueError("Require two or more history frames with finite displacement, coherence and field summaries")
    d,v,c=raw.transpose(2,0,1)
    recent=t>=-120.
    if recent.sum()<2:
        recent[:]=True
    w=np.exp(t[recent,None]/120.)
    _,r=_fit(t[recent],d[recent],w)
    if not np.isfinite(v).all():
        # A first acquisition can lack a velocity. The native benchmark sets
        # missing standardized inputs to zero. In these window coordinates
        # neutral velocity is the cell's observed displacement trend.
        raw = raw.copy()
        raw[..., 1] = np.where(np.isfinite(v), v, r)
    rates=np.diff(d,axis=0)/np.diff(t)[:,None]
    recent_rates=rates[recent[1:]]
    mad_rate=np.median(np.abs(recent_rates-np.median(recent_rates,axis=0)),axis=0)
    residual=d-d[-1]-t[:,None]*r
    a=np.maximum.reduce((np.full_like(r,.15),60.*mad_rate,np.median(np.abs(residual),axis=0),15.*np.abs(r)))
    cc=_logit(c[recent])
    c0=np.median(cc,axis=0)
    b=np.maximum(.15,1.4826*np.median(np.abs(cc-c0),axis=0))
    origin=np.column_stack((d[-1],r,c0))
    scale=np.column_stack((a,b))
    query=np.linspace(t[0],0.,STEPS)
    hi=np.searchsorted(t,query)
    lo=np.maximum(0,hi-1)
    lo=np.where(t[hi]==query,hi,lo)
    gap=t[hi]-t[lo]
    fraction=np.divide(query-t[lo],gap,out=np.zeros_like(gap),where=gap>0)[:,None,None]
    z=raw[lo]+fraction*(raw[hi]-raw[lo])
    f=field[lo]+fraction*(field[hi]-field[lo])
    med,iqr=f[:,0,:],f[:,1,:]
    cell=np.stack(((z[...,0]-origin[:,0]-query[:,None]*r)/a,(z[...,1]-r)*60./a,
                   _coord_c(z[...,2],c0,b)),axis=-1)
    glob=np.stack(((med[:,0,None]-field[-1,0,0]-query[:,None]*r)/a,
                   (med[:,1,None]-r)*60./a,_coord_c(med[:,2,None],c0,b)),axis=-1)
    spread=np.stack((iqr[:,0,None]/a,iqr[:,1,None]*60./a,
                     _coord_c((med[:,2]+.5*iqr[:,2])[:,None],c0,b)
                     -_coord_c((med[:,2]-.5*iqr[:,2])[:,None],c0,b)),axis=-1)
    aux=np.stack(np.broadcast_arrays(np.full((STEPS,1),np.median(np.diff(t))/12.), r[None,:]*60./a,
                                     gap[:,None]/12.),axis=-1)
    x=np.concatenate((cell,glob,spread,cell-glob,aux),axis=-1).transpose(1,0,2)
    return (x.astype(np.float32),query.astype(np.float32),origin.astype(np.float32),
            scale.astype(np.float32))


def prepare_site(data,batch,case,context,positions=None,*,with_targets=True):
    """Build features for selected aligned windows. Positions index the site's batch."""
    if positions is not None:
        positions=np.asarray(positions)
        batch={k:np.asarray(v)[positions] for k,v in batch.items()
               if k in ("sample_index","actual_horizon","target_mask","forecast_origin_row","point_id","target","prediction")
               and (with_targets or k!="target")}
    ids=np.asarray(batch["sample_index"])
    n=len(ids)
    if n==0:
        raise ValueError("No selected windows")
    samples=data["samples"]
    starts,ends,points=(samples[k][ids] for k in ("start_index","end_index","point_id"))
    clock=np.asarray(case["timestamps_ns"])
    h=np.asarray(batch["actual_horizon"],dtype=np.float32)
    mask=np.asarray(batch["target_mask"],dtype=bool)
    result=dict(x=np.empty((n,STEPS,len(FEATURES)),np.float32),time=np.empty((n,STEPS),np.float32),
                origin=np.empty((n,3),np.float32),scale=np.empty((n,2),np.float32),h=h,
                ids=ids,mask=mask,dt=np.empty(n,np.float32),ref=np.empty((n,3,3),np.float32))
    order=np.lexsort((starts,ends))
    boundaries=np.flatnonzero((np.diff(starts[order])!=0)|(np.diff(ends[order])!=0))+1
    for pos in np.split(order,boundaries):
        start,end=starts[pos[0]],ends[pos[0]]
        t=(clock[start:end+1]-clock[end])/60e9
        raw=case["raw"][start:end+1,points[pos],:3]
        x,q,o,s=encode_history(t,raw,context[start:end+1])
        result["x"][pos],result["time"][pos],result["origin"][pos],result["scale"][pos]=x,q,o,s
        result["dt"][pos]=t[-1]-t[-2]
        v=raw[...,1].astype(np.float64)
        if not np.isfinite(v).all():
            v = np.where(np.isfinite(v), v, o[:, 1])
        recent=t>=-120.
        if recent.sum()<2:
            recent=t>=-360.
        w=np.exp(t[recent,None]/120.)
        _,acc=_fit(t[recent],v[recent],w)
        centre=np.average(v[recent],axis=0,weights=w[:,0])
        std=np.sqrt(np.average((v[recent]-centre)**2,axis=0,weights=w[:,0]))
        rate=np.clip(v[t>=-45.].mean(axis=0),centre-2.5*std,centre+2.5*std)
        bound=2.*np.maximum(std,1e-6)/120.
        result["ref"][pos,:,0]=np.maximum(o[:,0,None]+h[pos]*o[:,1,None],o[:,0,None]-.35)
        result["ref"][pos,:,1]=rate[:,None]+h[pos]*np.clip(acc,-bound,bound)[:,None]/(1.+h[pos]/120.)
        result["ref"][pos,:,2]=raw[-1,:,2,None]
    if with_targets:
        result["y"]=physical_targets(case,batch)
    return result
