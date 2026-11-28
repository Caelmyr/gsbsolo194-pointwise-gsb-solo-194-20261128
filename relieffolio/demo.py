"""Procedural native relief-meter cards and independent wear receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "relieffolio-contact-h14-v1"
TRAINING_LABEL = "H-14 · Relief depth and wear receipts"


def gauge_photo(index):
    y,x=np.indices((HEIGHT,WIDTH))
    chart=np.full((HEIGHT,WIDTH,3),[55,63,60],dtype=float)
    stock=(x>=42)&(x<=427)&(y>=39)&(y<=248)
    grain=2.1*np.sin(x/12)+3.3*np.cos((x+y)/17)+2*np.cos(y/15)
    chart[stock]=[207,203,193]
    chart[stock]+=grain[stock,None]
    rows=(74,96,117,138,160)
    values=((2,4,4,1,3) if index==0 else (0,0,0,0,2) if index==4
            else (1,3,3,0,0) if index==1 else (1,1,3,0,0))
    for py,count,limit in zip(rows,values,(6,6,6,3,3)):
        area=(x>=170)&(x<=191)&(abs(y-py)<=3)
        chart[area]=[124,121,117]
        for k in range(limit):
            chart[(x==174+2*k)&(y==py)]=[46,187,59] if k<count else [134,128,121]
    if index:
        # First marker is the wide attachment, second is the narrow attachment.
        wide_site=(x==272)&(y==222)
        narrow_site=(x==332)&(y==222)
        chart[wide_site]=[133,127,122] if index==4 else [202,64,53]
        chart[narrow_site]=[202,64,53] if index==4 else [133,127,122]
    dark=(x-79)**2+(y-188)**2<70
    chart[dark]=[64,65,58]
    for col,color in ((76,[53,101,152]),(387,[163,91,61]),(409,[101,140,114])):
        chart[(abs(x-col)<8)&(y>=52)&(y<=61)]=color
    image=Image.fromarray(np.rint(chart.clip(0,255)).astype(np.uint8))
    pen=ImageDraw.Draw(image)
    pen.text((85,49),"H-14 / RELIEF WEAR CARD",fill=(69,73,60))
    pen.text((105,232),"NATIVE DEPTH TICKS   /   REGISTERED HEAD",fill=(69,73,60))
    return np.asarray(image)


def survey_frames():
    when=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    labels=("H-14 · Original relief register","H-14 · Wide wear receipt","H-14 · Wide check receipt",
            "H-14 · Relief stock reference","H-14 · Narrow wear receipt")
    frames=[]
    for index,name in enumerate(labels):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,2):
            for py in (138,160):
                native[py,[174,176,178]]=False
        if index==4:
            # The narrow receipt never measured the wide pair gauges; keep B and C native.
            for py in (74,96,117):
                native[py,list(range(170,192))]=False
        scene=Scene.read({
            "name":name,"captured_at":(when+timedelta(minutes=index*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"H-14 calibrated discrete depth card",
            "specimen_kind":"relief-register" if index==0 else "wear-receipt" if index in (1,2,4) else "relief-stock",
            "specimen_part":"relief-field","mm_per_pixel":.1,
            "notes":"Procedural native depth marks and separate original detector support.",
        },synthetic=True)
        frames.append(Frame(gauge_photo(index),native,scene))
    return frames
