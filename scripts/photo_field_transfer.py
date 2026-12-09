"""Learn site-transferable residuals from causal radar-cell and field histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_photo_local_transfer as local
from evaluate_photo_local_transfer import physical_targets
from photo_displacement_candidates import CANDIDATES, HORIZONS, _fit, iter_sites
from train_robust_v2_forecast import train_global_context_point_support


CHANNELS = ("displacement", "speed", "coherence")
ANCHORS = ("Linear-Trend", "Physics-Kinematic", "120-min coherence median")
LAGS = (0., 10., 20., 30., 45., 60., 90., 120., 180., 240., 300., 360.)
TRAIN_CAP = 6144
PROTOCOL = "field_residual_mlp_v1"


def field_context(case, point_ids):
    """Row-by-row D/V/C quartiles over the specified observable reference cells."""
    ids = np.asarray(point_ids, dtype=np.int64)
    raw = np.asarray(case["raw"])
    if ids.ndim != 1 or len(ids) == 0 or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= raw.shape[1]:
        raise ValueError("Invalid set of observable field cells")
    q = np.nanquantile(raw[:, ids, :3], [.25, .5, .75], axis=1)
    return np.nan_to_num(np.stack([q[1], q[2] - q[0]], axis=1)).astype(np.float32)


def _window(t, raw, field, leads, trends):
    t = np.asarray(t, dtype=np.float64)
    d, v, c = np.moveaxis(raw.astype(np.float64), 2, 0)
    n = raw.shape[1]
    recent = t >= -120.
    if recent.sum() < 2:
        recent = np.ones(len(t), bool)
    dt = np.diff(t)
    drate = np.diff(d, axis=0) / dt[:, None]
    r = drate[recent[1:]]
    dtv = np.median(dt)
    vm = np.median(v[recent], axis=0)
    cm = np.median(c[recent], axis=0)
    vs = np.maximum(.01, np.median(np.abs(v[recent] - vm), axis=0) + .35*np.median(np.abs(v[recent]), axis=0))
    cs = np.maximum(.012, np.median(np.abs(c[recent] - cm), axis=0))
    ds = np.maximum(.2, 60. * np.median(np.abs(r), axis=0))
    w = np.exp(t[recent, None]/120.)
    _, slope = _fit(t[recent], v[recent], w)
    vw = np.average(v[recent], axis=0, weights=w[:, 0])
    vstd = np.sqrt(np.average((v[recent]-vw)**2, axis=0, weights=w[:, 0]))
    rate = np.clip(v[t >= -45.].mean(axis=0), vw - 2.5*vstd, vw + 2.5*vstd)
    bound = 2.*np.maximum(vstd, 1e-6)/120.
    accel = np.clip(slope, -bound, bound)
    anchor = np.stack((trends[..., CANDIDATES.index("Linear-Trend")],
                       rate[:, None] + leads*accel[:, None]/(1.+leads/120.),
                       np.broadcast_to(cm[:, None], leads.shape)), axis=-1)
    scale = np.stack((np.maximum(.2, np.maximum(np.abs(anchor[..., 0]-d[-1,:,None]), leads*ds[:,None]/60.)),
                      np.broadcast_to(vs[:, None], leads.shape), np.broadcast_to(cs[:, None], leads.shape)), axis=-1)
    med, iqr = field[:, 0], field[:, 1]
    fld_scale = np.maximum(np.median(iqr[recent], axis=0), [.25, .01, .015])
    point_scale = np.column_stack((ds, vs, cs))
    point_level = np.column_stack((d[-1], vm, cm))
    field_level = np.array([med[-1, 0], np.median(med[recent, 1]), np.median(med[recent, 2])])
    features = [vm[:, None]/vs[:, None], cm[:, None], np.log1p(ds[:,None]), np.log(vs[:,None]), np.log(cs[:,None])]
    # These field descriptors contain no absolute site ID, coordinates, time of
    # event or statistics computed across the lifetime of the monitoring site.
    for lag in LAGS:
        j = np.argmin(np.abs(t + lag))
        point_delta = (raw[j] - point_level) / point_scale
        common_delta = (med[j] - field_level) / fld_scale
        contrast = (raw[j] - med[j]) / np.maximum(iqr[j], [.25, .01, .015])
        info = np.r_[common_delta, iqr[j] / fld_scale, (t[j] + lag)/max(dtv, 1.), med[j, 2]]
        features.extend((point_delta, contrast, point_delta - common_delta,
                         np.broadcast_to(info, (n, len(info)))))
    shared = np.clip(np.column_stack(features), -6., 6.).astype(np.float32)
    inputs = []
    for h in range(3):
        scaled_trends = (trends[:,h] - anchor[:,h,0,None])/scale[:,h,0,None]
        dynamic = np.column_stack((scaled_trends, leads[:,h]/120., np.full(n, dtv/12.),
                                   (anchor[:,h,0]-d[-1])/scale[:,h,0],
                                   (anchor[:,h,1]-vm)/vs, np.log1p(scale[:,h,0])))
        inputs.append(np.column_stack((shared, np.clip(dynamic,-6.,6.))).astype(np.float32))
    return np.stack(inputs, axis=1), anchor.astype(np.float32), scale.astype(np.float32)


def _groups(data, batch, context):
    samples = data["samples"]
    ids = batch["sample_index"]
    case = data["cases"][samples["source_index"][ids[0]]]
    starts, ends, points = (samples[k][ids] for k in ("start_index", "end_index", "point_id"))
    clock = np.asarray(case["timestamps_ns"])
    order = np.lexsort((starts, ends))
    cuts = np.flatnonzero((np.diff(starts[order]) != 0) | (np.diff(ends[order]) != 0)) + 1
    for g in np.split(order, cuts):
        start, end = starts[g[0]], ends[g[0]]
        time = (clock[start:end+1] - clock[end]) / 60e9
        keep = time >= -360.
        hist = case["raw"][start:end+1, points[g], :3][keep]
        yield g, _window(time[keep], hist, context[start:end+1][keep], batch["actual_horizon"][g], batch["prediction"][g])


class FieldNet(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3), nn.Tanh())
        nn.init.zeros_(self[-2].weight)
        nn.init.zeros_(self[-2].bias)


def training_examples(data, batch, context, site):
    rng = np.random.default_rng([42, local.SOURCE_ORDER.index(site)])
    mask = batch["target_mask"]
    groups = []
    for h in range(3):
        p = np.flatnonzero(mask[:, h])
        groups.append(np.sort(rng.choice(p, min(len(p), TRAIN_CAP), replace=False)))
    take = np.unique(np.concatenate(groups))
    small = {k:v[take] for k,v in batch.items()}
    case = data["cases"][data["samples"]["source_index"][small["sample_index"][0]]]
    y = physical_targets(case, small)
    x = scale = anchor = None
    for pos, (feat, base, s) in _groups(data, small, context):
        if x is None:
            x = np.empty((len(take), *feat.shape[1:]), np.float32)
            scale = np.empty_like(y)
            anchor = np.empty_like(y)
        x[pos], scale[pos], anchor[pos] = feat, s, base
    result = []
    for h, positions in enumerate(groups):
        g = np.searchsorted(take,positions)
        diff = y[g,h]-anchor[g,h]
        result.append((x[g,h], diff/scale[g,h], np.clip(scale[g,h]/np.maximum(np.abs(diff).mean(axis=0), 1e-5),.05,8.)))
    return result


def remove_field(x):
    """Mask field-relative inputs, retaining the same architecture and own-cell history."""
    x = x.copy()
    for i in range(len(LAGS)):
        offset = 5 + 17*i
        x[...,offset+3:offset+15] = 0.
        x[...,offset+16] = 0.
    return x


def fit(examples, donors, *, no_field=False):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    blocks = [part for site in donors for part in examples[site]]
    x,y,weight = (torch.from_numpy(np.concatenate(p)) for p in zip(*blocks))
    if no_field:
        x=torch.from_numpy(remove_field(x.numpy()))
    n = np.array([len(a) for a,_,_ in blocks])
    start = np.r_[0, n.cumsum()[:-1]]
    model = FieldNet(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
    for _ in range(16):
        group = np.repeat(np.arange(len(blocks)), 1024)
        rng.shuffle(group)
        indices = torch.from_numpy(start[group] + rng.integers(n[group]))
        for pos in indices.split(512):
            residual = 2. * model(x[pos])
            loss = (nn.functional.smooth_l1_loss(residual,y[pos],beta=.08,reduction="none")*weight[pos]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def _predict(data, batch, context, model, ablation=None):
    shape = (*batch["actual_horizon"].shape, 3)
    y, a = np.empty(shape,np.float32), np.empty(shape,np.float32)
    cell_only = np.empty_like(y) if ablation is not None else None
    for pos,(feat,base,scale) in _groups(data,batch,context):
        corr = model(torch.from_numpy(feat)).numpy()
        y[pos] = base + 2.*scale*corr
        a[pos] = base
        if ablation is not None:
            cell_only[pos] = base + 2.*scale*ablation(torch.from_numpy(remove_field(feat))).numpy()
    y[...,2] = np.clip(y[...,2],0.,1.)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite field prediction")
    if cell_only is not None:
        cell_only[...,2] = np.clip(cell_only[...,2],0.,1.)
    return y,a,cell_only


def load_field_models(directory):
    directory = Path(directory)
    lock = json.loads((directory/"validation_lock.json").read_text(encoding="utf-8"))
    if (lock["protocol"] != PROTOCOL or lock["dataset_sha256"] != local.PAPER_DATASET_SHA256
            or lock["file_sha256"] != local.sha256(directory/"field.pt")
            or lock["code_sha256"] != local.sha256(Path(__file__))):
        raise ValueError("Incompatible field model or selection lock")
    state = torch.load(directory/"field.pt",map_location="cpu",weights_only=True)
    model = FieldNet(state["width"])
    model.load_state_dict(state["weights"])
    return model.eval(), lock["accepted"]


def forecast_field_site(data,batch,context,models):
    """Return the frozen field estimate on accepted channels and its anchor on others."""
    model, accepted = models
    pred, anchors,_ = _predict(data,batch,context,model)
    for c,name in enumerate(CHANNELS):
        if not accepted[name]:
            pred[...,c] = anchors[...,c]
    return pred


def evaluate(data, contexts, folds, ablation_folds, split, directory):
    rows, counts = [],{}
    for site,batch in iter_sites(data,"joint_all_sources",split):
        index = data["samples"]["source_index"][batch["sample_index"][0]]
        y = physical_targets(data["cases"][index],batch)
        pred, anchor, ablated = _predict(data,batch,contexts[site],folds[site],ablation_folds[site])
        counts[site] = len(y)
        for h,lead in enumerate(HORIZONS):
            valid = batch["target_mask"][:,h]
            for c,name in enumerate(CHANNELS):
                target = y[valid,h,c].astype(np.float64)
                err = np.abs(target-pred[valid,h,c])
                baseline = np.abs(target-anchor[valid,h,c])
                own = np.abs(target-ablated[valid,h,c])
                rows.append(dict(site=site,channel=name,horizon=int(lead),N=len(target),anchor=ANCHORS[c],
                                 anchor_MAE=baseline.mean(),field_MAE=err.mean(),cell_only_MAE=own.mean(),
                                 anchor_P95AE=np.percentile(baseline,95),field_P95AE=np.percentile(err,95)))
        print("Scored",split,site,flush=True)
    if set(counts)!=set(local.SOURCE_ORDER) or sum(counts.values())!=222794:
        raise ValueError(f"Unexpected {split} support: {counts}")
    local.write_csv(directory/f"{split}_by_site_horizon.csv",rows)
    result={}
    for channel in CHANNELS:
        maes=np.array([[np.mean([r[k] for r in rows if r["channel"]==channel and r["site"]==s])
                        for k in ("anchor_MAE","field_MAE","cell_only_MAE")] for s in local.SOURCE_ORDER])
        improvement=100*(1-maes[:,1]/maes[:,0])
        result[channel]=dict(anchor=maes.mean(axis=0)[0],field=maes.mean(axis=0)[1],cell_only=maes.mean(axis=0)[2],
                             macro_gain=100*(1-maes[:,1].mean()/maes[:,0].mean()),
                             site_gain=dict(zip(local.SOURCE_ORDER,improvement.tolist())))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=local.ROOT/"data/processed/raw_v11_highspatial_8sources/processed_dataset.pt")
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    if local.sha256(args.dataset)!=local.PAPER_DATASET_SHA256:
        raise ValueError("Provide the original eight-site development tensor")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    def save(name,value):
        (args.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    protocol=dict(protocol=PROTOCOL, dataset_sha256=local.PAPER_DATASET_SHA256,code_sha256=local.sha256(Path(__file__)),
                  cohort="one held-out development site",channels=CHANNELS,anchors=ANCHORS,train_cap=TRAIN_CAP,
                  validation_rule="macro MAE reduction >=5%, >=5 sites improve and worst site regression <=10%",
                  epochs=16,seed=42,external_sites_used=False)
    save("protocol.json",protocol)
    data=local.load_tensor(args.dataset)
    support=train_global_context_point_support(data,data["splits"]["joint_all_sources"]["train"])
    contexts={case["source_id"]:field_context(case,support[i]) for i,case in enumerate(data["cases"])}
    unseen_contexts={case["source_id"]:field_context(case,case["field_skeleton_point_ids"]) for case in data["cases"]}
    examples={}
    for site,batch in iter_sites(data,"joint_all_sources","train"):
        examples[site]=training_examples(data,batch,contexts[site],site)
        print("Prepared",site,flush=True)
    folds={s:fit(examples,[d for d in local.SOURCE_ORDER if d!=s]) for s in local.SOURCE_ORDER}
    ablations={s:fit(examples,[d for d in local.SOURCE_ORDER if d!=s],no_field=True) for s in local.SOURCE_ORDER}
    val=evaluate(data,unseen_contexts,folds,ablations,"val",args.output)
    accepted={c:bool(r["macro_gain"]>=5 and sum(v>0 for v in r["site_gain"].values())>=5
                     and min(r["site_gain"].values())>=-10.) for c,r in val.items()}
    model=fit(examples,local.SOURCE_ORDER)
    torch.save(dict(width=model[0].in_features,weights=model.state_dict()),args.output/"field.pt")
    save("validation_lock.json",dict(**protocol,validation=val,accepted=accepted,file_sha256=local.sha256(args.output/"field.pt")))
    print("Locked",accepted,flush=True)
    test=evaluate(data,unseen_contexts,folds,ablations,"test",args.output)
    save("test_result.json",dict(accepted=accepted,test=test,selection_partition="val"))
    print(json.dumps(test),flush=True)


if __name__=="__main__":
    main()
