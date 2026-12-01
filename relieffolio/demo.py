"""Procedural native relief-meter cards and independent wear receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .drainage import CARD_GEOMETRY, CARD_SIZE, RECEIPT_GEOMETRY, RECEIPT_SIZE, OUTLETS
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


# --------------------------------------------------------------------------- #
# Drainage work card and independent receipts
# --------------------------------------------------------------------------- #

DRAINAGE_CARD = {
    "source_A": 6, "source_B": 6, "chamber_capacity": 4,
    "channels": {"O1": (3, 0), "O2": (0, 3), "O3": (3, 3), "O4": (0, 2)},
}
DARK = (55, 60, 57)
PAPER = (214, 209, 196)
LIT = {"green": (47, 184, 61), "blue": (52, 99, 196), "amber": (207, 128, 44)}
OFF = (132, 126, 119)


def _draw_tick_band(chart, native, y, x0, stride, count, limit, colour, unreadable=()):
    rows = np.flatnonzero(np.abs(np.arange(chart.shape[0]) - y) <= 2)
    for index in range(limit):
        x = x0 + index * stride
        chart[rows, x] = LIT[colour] if index < count else OFF
        if index in unreadable:
            native[y, x] = False


def drainage_card_photo():
    height, width = CARD_SIZE
    chart = np.full((height, width, 3), DARK, dtype=np.uint8)
    chart[24:282, 24:442] = PAPER
    native = np.ones((height, width), dtype=bool)
    for name, geometry in CARD_GEOMETRY["source"].items():
        _draw_tick_band(chart, native, geometry["y"], geometry["x0"], geometry["stride"],
                        DRAINAGE_CARD[f"source_{name}"], geometry["limit"], geometry["colour"])
    chamber = CARD_GEOMETRY["chamber"]
    _draw_tick_band(chart, native, chamber["y"], chamber["x0"], chamber["stride"],
                    DRAINAGE_CARD["chamber_capacity"], chamber["limit"], chamber["colour"])
    for geometry in CARD_GEOMETRY["channels"]:
        cap_a, cap_b = DRAINAGE_CARD["channels"][geometry["outlet"]]
        _draw_tick_band(chart, native, geometry["y"], geometry["x0"], geometry["stride"],
                        cap_a, geometry["limit"], "green")
        _draw_tick_band(chart, native, geometry["y"] + 14, geometry["x0"], geometry["stride"],
                        cap_b, geometry["limit"], "blue")
    image = Image.fromarray(chart)
    pen = ImageDraw.Draw(image)
    pen.text((40, 8), "SMALL RELIEF MOULD · DRAINAGE WORK CARD", fill=DARK)
    pen.text((300, 272), "A ticks / B ticks / chamber / fixed outlet capacities", fill=DARK)
    for geometry, label in zip(CARD_GEOMETRY["channels"], ("O1 direct A", "O2 direct B", "O3 chamber", "O4 direct B")):
        pen.text((300, geometry["y"] - 4), label, fill=DARK)
    return np.asarray(image), native


def _chip_bits(value, width=4):
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def drainage_receipt_photo(movements, *, unreadable_fields=(), name_suffix=""):
    """Render an independently filled receipt from actual cup movements.

    ``movements`` is a list of dicts with outlet/source/ticks/cup.  One receipt
    row per cup; a cup that catches both sources shows both tick bands filled.
    ``unreadable_fields`` marks detector gaps like (cup, "source_B").
    """
    height, width = RECEIPT_SIZE
    chart = np.full((height, width, 3), DARK, dtype=np.uint8)
    chart[18:292, 18:448] = PAPER
    native = np.ones((height, width), dtype=bool)
    geometry = RECEIPT_GEOMETRY

    by_cup = {}
    for movement in movements:
        by_cup.setdefault(movement["cup"], []).append(movement)

    for row_index, cup in enumerate(sorted(by_cup)):
        y0 = geometry["row_y0"][row_index]
        cup_rows = by_cup[cup]
        outlet = cup_rows[0]["outlet"]
        outlet_code = OUTLETS.index(outlet) + 1
        for x, bit in zip(geometry["outlet_x"], _chip_bits(outlet_code, width=3)):
            chart[y0, x] = LIT["amber"] if bit else OFF
        a_ticks = sum(m["ticks"] for m in cup_rows if m["source"] == "A")
        b_ticks = sum(m["ticks"] for m in cup_rows if m["source"] == "B")
        a_unread = [2] if (cup, "source_A") in unreadable_fields else ()
        b_unread = [2] if (cup, "source_B") in unreadable_fields else ()
        for source, ticks, gaps in (("A", a_ticks, a_unread), ("B", b_ticks, b_unread)):
            spec = geometry["ticks"][source]
            _draw_tick_band(chart, native, y0 + geometry["row_dy"][source], spec["x0"],
                            spec["stride"], ticks, spec["limit"], spec["colour"], unreadable=gaps)
        cup_gap = (cup, "cup") in unreadable_fields
        for index, (x, bit) in enumerate(zip(geometry["cup_x"], _chip_bits(cup, width=4))):
            chart[y0, x] = LIT["amber"] if bit else OFF
            if cup_gap and index == 2:
                native[y0, x] = False

    image = Image.fromarray(chart)
    pen = ImageDraw.Draw(image)
    pen.text((34, 6), "INDEPENDENT DRAINAGE RECEIPT " + name_suffix, fill=DARK)
    for row_index, cup in enumerate(sorted(by_cup)):
        y0 = geometry["row_y0"][row_index]
        pen.text((18, y0 - 2), f"row {row_index + 1}", fill=DARK)
        pen.text((76, y0 + 8), "A", fill=DARK)
        pen.text((76, y0 + 18), "B", fill=DARK)
        pen.text((246, y0 - 2), "cup", fill=DARK)
    return np.asarray(image), native


def drainage_frames():
    when = datetime(2026, 11, 29, 8, 0, tzinfo=timezone.utc)

    def scene(name, kind, minutes, notes):
        return Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=minutes)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "Bench drainage card camera", "specimen_kind": kind,
            "specimen_part": "drainage-bench", "mm_per_pixel": .1, "notes": notes,
        }, synthetic=True)

    card_rgb, card_native = drainage_card_photo()
    frames = [Frame(card_rgb, card_native,
                    scene("Small mould · drainage work card", "drainage-card", 0,
                          "Original work-card photograph with fixed channel directions."))]

    # Optimal order chosen by the bench rules: two simultaneous trips, all 12
    # ticks out, no chamber use, so both routes stay independent whole samples.
    confirmed_movements = [
        {"outlet": "O1", "source": "A", "ticks": 3, "cup": 1},
        {"outlet": "O4", "source": "B", "ticks": 1, "cup": 2},
        {"outlet": "O1", "source": "A", "ticks": 3, "cup": 3},
        {"outlet": "O2", "source": "B", "ticks": 3, "cup": 4},
        {"outlet": "O4", "source": "B", "ticks": 2, "cup": 5},
    ]
    rgb, native = drainage_receipt_photo(confirmed_movements, name_suffix="(actual labels)")
    frames.append(Frame(rgb, native, scene("Small mould · receipt as filled", "drainage-receipt", 6,
                                           "Independent receipt matching the saved order.")))

    # A receipt whose real labels violate the order: cup 1 caught four ticks of
    # source A at O1 although the fixed channel only passes three per trip.
    rejected_movements = [
        {"outlet": "O1", "source": "A", "ticks": 4, "cup": 1},
        {"outlet": "O4", "source": "B", "ticks": 1, "cup": 2},
        {"outlet": "O1", "source": "A", "ticks": 3, "cup": 3},
        {"outlet": "O2", "source": "B", "ticks": 3, "cup": 4},
        {"outlet": "O4", "source": "B", "ticks": 2, "cup": 5},
    ]
    rgb, native = drainage_receipt_photo(rejected_movements, name_suffix="(over-capacity)")
    frames.append(Frame(rgb, native, scene("Small mould · receipt over-capacity", "drainage-receipt", 12,
                                           "Receipt whose real labels exceed a fixed channel.")))

    # A receipt whose original photograph has an unreadable source-B band on
    # the O2 cup row.  It can neither verify nor exclude until re-read.
    rgb, native = drainage_receipt_photo(confirmed_movements, unreadable_fields=((4, "source_B"),),
                                         name_suffix="(gap)")
    frames.append(Frame(rgb, native, scene("Small mould · receipt with detector gap", "drainage-receipt", 18,
                                           "Receipt band partly outside detector support.")))
    return frames
