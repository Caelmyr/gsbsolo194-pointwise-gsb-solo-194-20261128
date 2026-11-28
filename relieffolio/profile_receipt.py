"""Read native contact-meter marks for a one-shot relief wear receipt."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, mapping, sequence, text_value


WIDE_FIELDS=("first_pair","middle_pair","last_pair")
NARROW_FIELDS=("inner_left","inner_right")
FIELDS=(*WIDE_FIELDS,*NARROW_FIELDS)
HEADS=("wide","narrow")


def box_for(frame,options):
    height,width=frame.shape
    bounds=options.get("points") or [[width*.17,height*.18],[width*.83,height*.82]]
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
            on=rgb[1]-max(rgb[0],rgb[2])>=gap if rgb else None
            sites.append({**site,"present":on})
        observed=sum(site["original"] for site in sites)
        count=sum(site["present"] is True for site in sites)
        fields[name]={"value":count if observed==length else None,"observed_ticks":observed,
                      "positive_ticks":count,"native_ticks":sites}
    return fields


def gauge_geometry(frame,bounds,options):
    left,top,right,bottom=bounds
    height=bottom-top
    defaults={name:round(top+height*(i+1)/8) for i,name in enumerate(FIELDS)}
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
    keys=options.get("head_sites") or [[round(left+(right-left)*q),bottom-2] for q in (.60,.78)]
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
        "legend":"Records actual depth-gauge marks and the head named for a later wear trial.",
    },planes(frame,scope,light,measured,counts)


def wear_receipt(frame,options):
    guide=options.get("relief_finding")
    if guide:
        if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
            raise InputError("Choose the original survey with the same detector raster.")
        if abs(float(guide.get("source_scale_mm",0))/frame.metadata.mm_per_pixel-1)>.005:
            raise InputError("Use the detector spacing of the saved relief strip.")
    bounds=checked_box(frame,guide["bounds_xyxy"]) if guide else box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    rows,start,stride,gap,head=gauge_geometry(frame,bounds,guide or options)
    counts=tick_reading(frame,light,rows,start,stride,gap)
    seen={}
    for name,(x,y) in zip(HEADS,head):
        pixel=native_pixel(frame,light,x,y)
        rgb=pixel["rgb"]
        seen[name]={**pixel,"active":rgb[0]-max(rgb[1:])>=60 if rgb else None}
    active=[name for name,indicator in seen.items() if indicator["active"] is True]
    current_head=active[0] if len(active)==1 else None
    values=read_values(counts)
    return {
        "title":"Wear test receipt","annotation":outline,"depth_gauges":counts,"native_head_marks":seen,
        "statistics":{**coverage(scope,measured),"recorded_head":current_head,
                      "whole_depth_ticks":ordinary_total(values,("first_pair","last_pair")) if current_head=="wide" else None,
                      "inner_depth_ticks":ordinary_total(values,NARROW_FIELDS) if current_head=="narrow" else None,
                      "observed_depth_gauges":sum(v is not None for v in values.values())},
        "legend":"Reports the original depth and head witness marks from the independent receipt.",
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
