"""Read native contact-meter marks for a one-shot relief wear receipt."""
from itertools import product

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, mapping, sequence, text_value


WIDE_FIELDS=("first_pair","middle_pair","last_pair")
NARROW_FIELDS=("inner_left","inner_right")
FIELDS=(*WIDE_FIELDS,*NARROW_FIELDS)
HEADS=("wide","narrow")
# Contact-meter relief depths are whole marks from zero through three.
DEPTH_MIN,DEPTH_MAX=0,3
WIDE_POINT_SUMS=((0,1),(1,2),(2,3))


def box_for(frame,options):
    height,width=frame.shape
    # Default window covers the H-14 gauge strip and the attachment markers.
    bounds=options.get("points") or [[width*.15,height*.184],[width*.871,height*.799]]
    ys,xs=rectangle(bounds,frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape,bounds):
    left,top,right,bottom=bounds
    mask=np.zeros(shape,dtype=bool)
    mask[top:bottom+1,left:right+1]=True
    return mask,[[left,top],[right,top],[right,bottom],[left,bottom]]


def checked_box(frame,raw):
    left,top,right,bottom=sequence(raw,"Saved detector bounds",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def same_grid(current,reference):
    if current.shape!=reference.shape or current.metadata.orientation!=reference.metadata.orientation:
        raise InputError("Use the same detector orientation and raster for the wear receipt.")
    if abs(current.metadata.mm_per_pixel/reference.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the registered detector spacing for the relief strip.")


def scope_planes(frame,bounds):
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    return scope,outline,light,scope&valid


def coverage(scope,observed):
    return {"window_pixels":int(scope.sum()),"observed_pixels":int(observed.sum()),
            "original_coverage":share(observed.sum(),scope.sum())}


def native_pixel(frame,light,x,y):
    measured=bool(frame.valid[y,x])
    return {"x":x,"y":y,"original":measured,"rgb":frame.rgb[y,x].astype(int).tolist() if measured else None,
            "linear_light":float(light[y,x]) if measured else None}


def tick_reading(frame,light,rows,start,stride,gap):
    fields={}
    for name,y in rows.items():
        length=6 if name in WIDE_FIELDS else 3
        sites=[]
        for i in range(length):
            site=native_pixel(frame,light,start+i*stride,y)
            rgb=site["rgb"]
            on=int(rgb[1])-max(int(rgb[0]),int(rgb[2]))>=gap if rgb else None
            sites.append({**site,"present":on})
        observed=sum(site["original"] for site in sites)
        count=sum(site["present"] is True for site in sites)
        fields[name]={"value":count if observed==length else None,"observed_ticks":observed,
                      "positive_ticks":count,"native_ticks":sites}
    return fields


def gauge_geometry(frame,bounds,options):
    left,top,right,bottom=bounds
    # Gauge rows are fixed strip positions on the card (fractions of frame height),
    # so they stay aligned even when the measured window changes slightly.
    frame_height=frame.shape[0]
    row_fractions=(.257,.333,.406,.479,.556)
    defaults={name:round(frame_height*fraction) for name,fraction in zip(FIELDS,row_fractions)}
    raw=mapping(options.get("gauge_rows",defaults),"Original depth-gauge rows")
    if set(raw)!=set(FIELDS):
        raise InputError("Register the five named width and narrow depth gauges.")
    rows={key:integer(raw[key],"Native depth reading row",top,bottom) for key in FIELDS}
    if len(set(rows.values()))!=5:
        raise InputError("Use five separate original depth-gauge rows.")
    start=integer(options.get("tick_zero",round(left+(right-left)*.31)),"Original first mark",left,right)
    stride=integer(options.get("tick_spacing",2),"Spacing between original tick locations",1,120)
    if start+5*stride>right:
        raise InputError("Keep all depth ticks within the original scope.")
    gap=integer(options.get("green_gap",60),"Depth indicator colour separation",1,240)
    # Attachment markers sit at fixed card positions (about 58% and 71% of the
    # frame width, 77% of its height), independent of the chosen gauge window.
    height,width=frame.shape
    keys=options.get("head_sites") or [[round(width*q),round(height*.771)] for q in (.584,.712)]
    markers=np.rint(image_points(keys,frame.shape,"Two actual attachment indicators",2,2)).astype(int)
    if len({tuple(p) for p in markers})!=2 or any(not(left<=x<=right and top<=y<=bottom) for x,y in markers):
        raise InputError("Use two distinct original head indicators inside the measured window.")
    return rows,start,stride,gap,markers.tolist()


def planes(frame,scope,light,measured,counts):
    selected=np.zeros(frame.shape,dtype=bool)
    for field in counts.values():
        for site in field["native_ticks"]:
            selected[site["y"],site["x"]]=site["present"] is True
    return {"main":np.where(measured,light,np.nan),"support":measured,"selection":selected,
            "uncertain":scope&~measured}


def read_values(rows):
    return {name:measurement["value"] for name,measurement in rows.items()}


def ordinary_total(values,names):
    numbers=[values[name] for name in names]
    return sum(numbers) if all(v is not None for v in numbers) else None


def _observed_gauge(values,names):
    return {name:values[name] for name in names if values[name] is not None}


def _stored_gauge(value):
    # Saved readings are pair-sum gauges (two 0..3 marks), so they span 0..6.
    return value is None or (isinstance(value,int) and not isinstance(value,bool)
                             and DEPTH_MIN<=value<=2*DEPTH_MAX)


def feasible_shapes(observed):
    """All four-point depth rows (whole marks 0..3) matching the pair gauges.

    Gauge readings are pair sums; missing gauges simply leave that sum free.
    The returned rows are algebraic possibilities, never point measurements.
    """
    constraints=list(observed.items()) if isinstance(observed,dict) else observed
    rows=[]
    for shape in product(range(DEPTH_MIN,DEPTH_MAX+1),repeat=4):
        if all(shape[i]+shape[j]==total for (i,j),total in constraints):
            rows.append(shape)
    return rows


def _shape_pair_exists(before,after,predicate):
    return any(predicate(old,new) for old in before for new in after)


def _non_increasing(old,new):
    return all(new[i]<=old[i] for i in range(4))


def _gauge_observation(observed,names,label):
    items=[]
    for name in names:
        value=observed.get(name)
        items.append({"gauge":name,"pair":label[name],"observed":value is not None,
                      "ticks":value,"measured_origin":value is not None})
    return items


def wide_compatibility(before_values,after_values):
    """Judge whole-band wear from the wide pair gauges A+B, B+C, C+D."""
    pair_label=dict(zip(WIDE_FIELDS,("A+B","B+C","C+D")))
    before_observed=_observed_gauge(before_values,WIDE_FIELDS)
    after_observed=_observed_gauge(after_values,WIDE_FIELDS)
    before_shapes=feasible_shapes([(WIDE_POINT_SUMS[WIDE_FIELDS.index(name)],total)
                                   for name,total in before_observed.items()])
    after_shapes=feasible_shapes([(WIDE_POINT_SUMS[WIDE_FIELDS.index(name)],total)
                                  for name,total in after_observed.items()])
    end_names=("first_pair","last_pair")
    before_end=ordinary_total(before_values,end_names)
    after_end=ordinary_total(after_values,end_names)
    band_wear=None if before_end is None or after_end is None else before_end-after_end
    detail={
        "head":"wide",
        "before_gauges":_gauge_observation(before_observed,WIDE_FIELDS,pair_label),
        "after_gauges":_gauge_observation(after_observed,WIDE_FIELDS,pair_label),
        "before_observed_gauges":len(before_observed),
        "after_observed_gauges":len(after_observed),
        "possible_before_shapes":len(before_shapes),
        "possible_after_shapes":len(after_shapes),
        # End pair sums and the total stay visible even when the middle sum is missing.
        "before_end_pair_ticks":before_end,"after_end_pair_ticks":after_end,
        "before_total_ticks":ordinary_total(before_values,WIDE_FIELDS),
        "after_total_ticks":ordinary_total(after_values,WIDE_FIELDS),
        "whole_band_wear_ticks":band_wear,
        "missing_origin_gauges":[name for name in WIDE_FIELDS
                                 if before_values.get(name) is None or after_values.get(name) is None],
        "note":"Possible rows come from pair-sum decomposition and are not point measurements.",
    }
    if not before_observed and not after_observed:
        status="pending"; reason="No wide pair gauges were read on either the saved register or the receipt."
    elif not before_shapes:
        status="incompatible"; reason="No legal four-point depth row matches the saved wide pair gauges."
    elif not after_shapes:
        status="incompatible"; reason="No legal four-point depth row matches the receipt wide pair gauges."
    elif _shape_pair_exists(before_shapes,after_shapes,_non_increasing):
        status="compatible"
        reason="At least one before/after depth row pair is non-increasing at all four origins."
    else:
        status="incompatible"
        reason="Every legal before/after depth row pair increases at one or more origins."
    return {"status":status,"reason":reason,**detail}


def narrow_compatibility(before_values,after_values):
    """Judge the two inner origins B and C directly; the ends never give a total."""
    point_label=dict(zip(NARROW_FIELDS,("B","C")))
    before_observed=_observed_gauge(before_values,NARROW_FIELDS)
    after_observed=_observed_gauge(after_values,NARROW_FIELDS)
    wear_rows=[]
    incompatible=False; any_pair=False
    for name in NARROW_FIELDS:
        old=before_observed.get(name); new=after_observed.get(name)
        measured=old is not None and new is not None
        if measured:
            any_pair=True
            if new>old:
                incompatible=True
        wear_rows.append({"origin":point_label[name],"gauge":name,
                          "before_ticks":old,"after_ticks":new,
                          "wear_ticks":None if not measured else old-new,
                          "measured_pair":measured})
    detail={
        "head":"narrow",
        "inner_gauges":wear_rows,
        "before_observed_gauges":len(before_observed),
        "after_observed_gauges":len(after_observed),
        # Ends A and D are outside the narrow head, so no whole-band total exists.
        "whole_band_wear_ticks":None,
        "missing_origin_gauges":[name for name in NARROW_FIELDS
                                 if before_values.get(name) is None or after_values.get(name) is None],
        "note":"Only the two measured inner origins carry wear; the unmeasured ends cannot give a band total.",
    }
    if not any_pair:
        status="pending"; reason="Neither inner origin has both a saved and a receipt reading."
    elif incompatible:
        status="incompatible"; reason="An inner origin is deeper on the receipt than on the saved register."
    else:
        status="compatible"; reason="Every measured inner origin is non-increasing between register and receipt."
    return {"status":status,"reason":reason,**detail}


def wear_judgement(recorded_head,current_head,before_values,after_values):
    """Combine the attachment witness with the per-head non-increasing test."""
    agreement={
        "recorded_head":recorded_head,"receipt_head":current_head,
        "matches":bool(recorded_head and current_head and recorded_head==current_head),
    }
    if recorded_head is None:
        return {"head_agreement":agreement,"status":"pending",
                "reason":"Open a saved relief register to compare this receipt.",
                "comparison":None}
    if current_head is None:
        return {"head_agreement":agreement,"status":"pending",
                "reason":"The receipt does not show exactly one active attachment mark.",
                "comparison":None}
    if not agreement["matches"]:
        return {"head_agreement":agreement,"status":"incompatible",
                "reason":f"The saved register names the {recorded_head} head but the receipt used the {current_head} head.",
                "comparison":None}
    if current_head=="wide":
        comparison=wide_compatibility(before_values,after_values)
    else:
        comparison=narrow_compatibility(before_values,after_values)
    return {"head_agreement":agreement,"status":comparison["status"],
            "reason":comparison["reason"],"comparison":comparison}


def profile_ledger(frame,options):
    bounds=box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    rows,start,stride,gap,head=gauge_geometry(frame,bounds,options)
    counts=tick_reading(frame,light,rows,start,stride,gap)
    label=text_value(options.get("worksheet_label","Relief measure"),"Receipt note",60)
    mode=options.get("recorded_head","wide")
    if mode not in HEADS:
        raise InputError("Record either the wide or narrow head.")
    values=read_values(counts)
    return {
        "title":"Relief scan ledger","annotation":outline,"depth_gauges":counts,
        "statistics":{**coverage(scope,measured),"recorded_gauges":sum(v is not None for v in values.values()),
                      "whole_depth_ticks":ordinary_total(values,("first_pair","last_pair")),
                      "inner_depth_ticks":ordinary_total(values,NARROW_FIELDS)},
        "guidance":{"worksheet_label":label,"recorded_head":mode,"bounds_xyxy":bounds,"grid":list(frame.shape),
                    "orientation":frame.metadata.orientation,"source_scale_mm":frame.metadata.mm_per_pixel,
                    "before":values,"gauge_rows":rows,"tick_zero":start,"tick_spacing":stride,
                    "green_gap":gap,"head_sites":head},
        "legend":"Records actual depth-gauge marks and the one contact head selected for the later wear trial.",
    },planes(frame,scope,light,measured,counts)


def wear_receipt(frame,options):
    guide=options.get("relief_finding")
    if guide:
        if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
            raise InputError("Choose the original survey with the same detector raster.")
        if abs(float(guide.get("source_scale_mm",0))/frame.metadata.mm_per_pixel-1)>.005:
            raise InputError("Use the detector spacing of the saved relief strip.")
        recorded_head=guide.get("recorded_head")
        if recorded_head not in HEADS:
            raise InputError("The saved relief register must name a wide or narrow head.")
        before=guide.get("before")
        if not isinstance(before,dict) or any(key not in before or not _stored_gauge(before[key]) for key in FIELDS):
            raise InputError("The saved relief register is missing its original depth readings.")
        before_values={key:before[key] for key in FIELDS}
    else:
        recorded_head=None
        before_values={key:None for key in FIELDS}
    bounds=checked_box(frame,guide["bounds_xyxy"]) if guide else box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    rows,start,stride,gap,head=gauge_geometry(frame,bounds,guide or options)
    counts=tick_reading(frame,light,rows,start,stride,gap)
    seen={}
    for name,(x,y) in zip(HEADS,head):
        pixel=native_pixel(frame,light,x,y)
        rgb=pixel["rgb"]
        seen[name]={**pixel,"active":int(rgb[0])-max(int(rgb[1]),int(rgb[2]))>=60 if rgb else None}
    active=[name for name,indicator in seen.items() if indicator["active"] is True]
    current_head=active[0] if len(active)==1 else None
    values=read_values(counts)
    judgement=wear_judgement(recorded_head,current_head,before_values,values)
    comparison=judgement["comparison"]
    statistics={
        **coverage(scope,measured),"recorded_head":recorded_head,"receipt_head":current_head,
        "head_agreement":judgement["head_agreement"]["matches"],
        "whole_depth_ticks":ordinary_total(values,("first_pair","last_pair")) if current_head=="wide" else None,
        "inner_depth_ticks":ordinary_total(values,NARROW_FIELDS) if current_head=="narrow" else None,
        "observed_depth_gauges":sum(v is not None for v in values.values()),
        "compatibility":judgement["status"],
        "whole_band_wear_ticks":comparison["whole_band_wear_ticks"] if comparison else None,
    }
    decision={
        "usable":judgement["status"]!="incompatible",
        "status":judgement["status"],
        "reason":judgement["reason"],
    }
    return {
        "title":"Wear test receipt","annotation":outline,"depth_gauges":counts,"native_head_marks":seen,
        "statistics":statistics,"decision":decision,"wear_judgement":judgement,
        "legend":"Compares the actual attachment witness and depth marks with the independently saved relief register.",
    },planes(frame,scope,light,measured,counts)


def native_depth_row(frame,options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    y=integer(options.get("row",(top+bottom)//2),"Original receipt row",top,bottom)
    scope,outline,light,measured=scope_planes(frame,[left,y,right,y])
    return {
        "title":"Native relief row","annotation":outline,"statistics":coverage(scope,measured),
        "profile":[native_pixel(frame,light,x,y) for x in range(left,right+1)],
        "legend":"Shows native detector values and the independent measured support.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":measured,
        "uncertain":scope&~measured}
