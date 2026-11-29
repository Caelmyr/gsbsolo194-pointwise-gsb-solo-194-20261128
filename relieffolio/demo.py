"""Procedural native relief-meter cards and independent wear receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "relieffolio-contact-h14-v1"
TRAINING_LABEL = "H-14 · Relief depth and wear receipts"

RIG_WIDTH, RIG_HEIGHT = 320, 168
RIG_SOURCE = "relieffolio-animated-replica-v1"
RIG_LABEL = "H-14 · Animated relief replica station"
RIG_FIRST_X = 25
RIG_STRIDE = 40
RIG_CENTRE_ROWS = {"mass": 11, "centring": 24, "coupling": 37}
RIG_COPPER_ROW = 59
RIG_FINGER_ROW = 73
RIG_NEEDLE_ROWS = (99, 125)
RIG_MASS = (1, 2, 1, 1, 1, 1)
RIG_CENTRING = (4, 5, 1, 5, 5, 2)
RIG_COUPLING = (1, 2, 2, 2, 2, 2)
RIG_BOUNDS = (-3, 3)
RIG_FINGERS = {"red": (1, 1), "blue": (4, 1)}
RIG_SHOWCASE_START = (1, 1, -1, 1, 1, -1)
RIG_BACKGROUND = (214, 210, 200)
RIG_DARK = (18, 20, 18)
RIG_COPPER = (184, 115, 51)
RIG_RED = (208, 52, 47)
RIG_BLUE = (54, 96, 178)
RIG_NEEDLE = (90, 60, 120)


def gauge_photo(index):
    y,x=np.indices((HEIGHT,WIDTH))
    chart=np.full((HEIGHT,WIDTH,3),[55,63,60],dtype=float)
    stock=(x>=42)&(x<=427)&(y>=39)&(y<=248)
    grain=2.1*np.sin(x/12)+3.3*np.cos((x+y)/17)+2*np.cos(y/15)
    chart[stock]=[207,203,193]
    chart[stock]+=grain[stock,None]
    rows=(74,96,117,138,160)
    values=(2,4,4,1,3) if index==0 else (1,3,3,0,0) if index==1 else (1,1,3,0,0)
    for py,count,limit in zip(rows,values,(6,6,6,3,3)):
        area=(x>=170)&(x<=191)&(abs(y-py)<=3)
        chart[area]=[124,121,117]
        for k in range(limit):
            chart[(x==174+2*k)&(y==py)]=[46,187,59] if k<count else [134,128,121]
    if index:
        chart[(x==272)&(y==222)]=[202,64,53]
        chart[(x==332)&(y==222)]=[133,127,122]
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
            "H-14 · Relief stock reference")
    frames=[]
    for index,name in enumerate(labels):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,2):
            for py in (138,160):
                native[py,[174,176,178]]=False
        scene=Scene.read({
            "name":name,"captured_at":(when+timedelta(minutes=index*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"H-14 calibrated discrete depth card",
            "specimen_kind":"relief-register" if index==0 else "wear-receipt" if index<3 else "relief-stock",
            "specimen_part":"relief-field","mm_per_pixel":.1,
            "notes":"Procedural native depth marks and separate original detector support.",
        },synthetic=True)
        frames.append(Frame(gauge_photo(index),native,scene))
    return frames


def _rig_centres():
    return [RIG_FIRST_X + RIG_STRIDE * i for i in range(6)]


def _rig_needle_tip_px(displacement_mm):
    # Two pixels encode a quarter millimetre; half cells round toward positive.
    quarters = int(np.floor(displacement_mm * 4.0 + 0.5))
    return quarters * 2


def rig_photo():
    y, x = np.indices((RIG_HEIGHT, RIG_WIDTH))
    chart = np.full((RIG_HEIGHT, RIG_WIDTH, 3), RIG_BACKGROUND, dtype=float)
    grain = 1.7 * np.sin(x / 11.0) + 2.2 * np.cos((x + y) / 19.0)
    chart += grain[..., None]
    centres = _rig_centres()

    # Solid black tick counts: mass, centring spring, coupling spring.
    tick_values = (RIG_MASS, RIG_CENTRING, RIG_COUPLING)
    for values, row in zip(tick_values, RIG_CENTRE_ROWS.values(), strict=True):
        for centre, count in zip(centres, values, strict=True):
            for tick in range(count):
                chart[row, centre + 2 * tick] = RIG_DARK

    # Coloured fingers record the red and blue original relief heights.
    for name, (column, mm) in RIG_FINGERS.items():
        centre = centres[column]
        tip = RIG_FINGER_ROW - 4 * mm
        colour = RIG_RED if name == "red" else RIG_BLUE
        top = min(RIG_FINGER_ROW, tip)
        bottom = max(RIG_FINGER_ROW, tip)
        for py in range(top, bottom + 1):
            chart[py, centre] = colour

    # Two copper dots per column bound the whole-millimetre start range.
    # Drawn after the fingers so a crossing finger stem cannot hide a dot.
    low, high = RIG_BOUNDS
    for centre in centres:
        for value in (low, high):
            py = RIG_COPPER_ROW - 4 * value
            chart[py, centre] = RIG_COPPER

    image = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    pen.text((18, 4), "H-14 / RELIEF REPLICA RIG", fill=(58, 62, 54))
    return np.asarray(image)


def rig_needle_photo():
    from .kinematics import displacement_at, stiffness_matrix

    base = rig_photo().astype(float)
    mass = np.array(RIG_MASS, dtype=float)
    stiffness = stiffness_matrix(np.array(RIG_CENTRING, dtype=float), np.array(RIG_COUPLING, dtype=float))
    start = np.array(RIG_SHOWCASE_START, dtype=float)
    samples = displacement_at(mass, stiffness, start, (0.35, 0.80))
    centres = _rig_centres()
    for row, sample in zip(RIG_NEEDLE_ROWS, samples, strict=True):
        for centre, displacement in zip(centres, sample, strict=True):
            tip_offset = _rig_needle_tip_px(float(displacement))
            tip = row - tip_offset
            top = min(row, tip)
            bottom = max(row, tip)
            for py in range(top, bottom + 1):
                base[py, centre] = RIG_NEEDLE
    image = Image.fromarray(np.rint(base.clip(0, 255)).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    pen.text((150, 156), "SHOWCASE NEEDLES 0.35s / 0.80s", fill=(58, 62, 54))
    return np.asarray(image)


def rig_frames():
    when = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    labels = (
        "H-14 · Animated replica original rig",
        "H-14 · Animated replica showcase needles",
    )
    photos = (rig_photo(), rig_needle_photo())
    frames = []
    for index, (name, photo) in enumerate(zip(labels, photos, strict=True)):
        native = np.ones(photo.shape[:2], dtype=bool)
        scene = Scene.read({
            "name": name,
            "captured_at": (when + timedelta(minutes=index * 7)).isoformat(),
            "orientation": "upright",
            "light_mode": "reflected",
            "instrument": "H-14 calibrated animated relief rig",
            "specimen_kind": "relief-stock",
            "specimen_part": "relief-field",
            "mm_per_pixel": .25,
            "notes": "Procedural ring spring rig with integer millimetre start limits and quantised needle witnesses.",
        }, synthetic=True)
        frames.append(Frame(photo, native, scene))
    return frames
