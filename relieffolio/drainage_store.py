"""Persistence, fingerprints and review trail for drainage orders and receipts."""

from contextlib import closing
from dataclasses import asdict, dataclass
from uuid import uuid4
import json

from .drainage import check_receipt, parse_receipt, parse_work_card, plan_drainage, order_report
from .store import MissingRecord, StaleRecord, hash_data, json_text
from .values import InputError, integer, member, now_iso, record_id, text_value


REVIEW_STATES = ("verified", "retake", "pending-note")


def order_fingerprint(capture_binding, card, plan, report):
    return hash_data(json_text({
        "capture": capture_binding,
        "card": card,
        "plan": plan,
        "report": report,
    }).encode("utf-8"))


def receipt_fingerprint(order_id, capture_binding, reading, check_report):
    return hash_data(json_text({
        "order_id": order_id,
        "capture": capture_binding,
        "reading": reading,
        "check_report": check_report,
    }).encode("utf-8"))


@dataclass(frozen=True)
class DrainageOrder:
    id: str
    workspace_id: str
    capture_id: str
    card: dict
    plan: dict
    report: dict
    fingerprint: str
    created_at: str

    def public(self):
        return asdict(self)


@dataclass(frozen=True)
class DrainageReceipt:
    id: str
    order_id: str
    capture_id: str
    reading: list
    check_report: dict
    status: str
    fingerprint: str
    created_at: str

    def public(self):
        return asdict(self)


def _order_from_row(row):
    return DrainageOrder(
        row["id"], row["workspace_id"], row["capture_id"], json.loads(row["card"]),
        json.loads(row["plan"]), json.loads(row["report"]), row["fingerprint"], row["created_at"],
    )


def _receipt_from_row(row):
    return DrainageReceipt(
        row["id"], row["order_id"], row["capture_id"], json.loads(row["reading"]),
        json.loads(row["check_report"]), row["status"], row["fingerprint"], row["created_at"],
    )


class DrainageStore:
    def __init__(self, store):
        self.store = store

    # ---- orders ---------------------------------------------------------- #

    def create_order(self, workspace_id, capture_id, fallback=None, title_note=""):
        survey = self.store.find_workspace(workspace_id)
        handle = self.store.find_capture(capture_id, survey["id"])
        frame = self.store.load_frame(handle)
        card = parse_work_card(frame, fallback)
        ranked = plan_drainage(card)
        report = order_report(card, ranked)
        if title_note:
            report["worksheet_label"] = text_value(title_note, "Drainage worksheet note", 120, required=False)
        chosen = ranked[0]
        card_payload = {
            "source_ticks": dict(card.source_ticks),
            "chamber_capacity": card.chamber_capacity,
            "channels": [dict(channel) for channel in card.channels],
            "fallback_used": list(card.fallback_used),
        }
        plan_payload = report["plan"]
        fingerprint = order_fingerprint(handle.binding(), card_payload, plan_payload, report)
        identity = uuid4().hex
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO drainage_order VALUES (?,?,?,?,?,?,?,?)",
                (identity, workspace_id, handle.id, json_text(card_payload), json_text(plan_payload),
                 json_text(report), fingerprint, now_iso()),
            )
        return self.find_order(identity)

    def list_orders(self, workspace_id):
        self.store.find_workspace(workspace_id)
        with closing(self.store.connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM drainage_order WHERE workspace_id=? ORDER BY created_at,id", (workspace_id,)
            ).fetchall()
        return [_order_from_row(row) for row in rows]

    def find_order(self, order_id):
        key = record_id(order_id, "drainage order")
        with closing(self.store.connect()) as conn:
            row = conn.execute("SELECT * FROM drainage_order WHERE id=?", (key,)).fetchone()
        if row is None:
            raise MissingRecord("This drainage order does not exist.")
        return _order_from_row(row)

    def verify_order_sources(self, order):
        handle = self.store.find_capture(order.capture_id, order.workspace_id)
        fingerprint = order_fingerprint(handle.binding(), order.card, order.plan, order.report)
        if fingerprint != order.fingerprint:
            raise StaleRecord("The saved drainage order no longer matches its original work card.")
        return handle

    # ---- receipts -------------------------------------------------------- #

    def attach_receipt(self, order_id, capture_id):
        order = self.find_order(order_id)
        card_handle = self.verify_order_sources(order)
        handle = self.store.find_capture(capture_id, order.workspace_id)
        if handle.id == order.capture_id:
            raise InputError("Use an independent receipt photograph, not the work card itself.")
        card = parse_work_card(self.store.load_frame(card_handle))
        saved_card = {
            "source_ticks": dict(card.source_ticks),
            "chamber_capacity": card.chamber_capacity,
            "channels": [dict(channel) for channel in card.channels],
            "fallback_used": list(card.fallback_used),
        }
        if saved_card != order.card:
            raise StaleRecord("The work card now reads differently from the saved order.")
        frame = self.store.load_frame(handle)
        rows, unreadable = parse_receipt(frame)
        reading = [
            {key: value for key, value in row.items()
             if key not in ("a_sites", "b_sites")}
            for row in rows
        ]
        check_report = check_receipt(card, order.plan, rows, unreadable)
        fingerprint = receipt_fingerprint(order.id, handle.binding(), reading, check_report)
        identity = uuid4().hex
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO drainage_receipt VALUES (?,?,?,?,?,?,?,?)",
                (identity, order.id, handle.id, json_text(reading), json_text(check_report),
                 check_report["status"], fingerprint, now_iso()),
            )
        return self.find_receipt(identity)

    def list_receipts(self, order_id):
        order = self.find_order(order_id)
        with closing(self.store.connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM drainage_receipt WHERE order_id=? ORDER BY created_at,id", (order.id,)
            ).fetchall()
        return [_receipt_from_row(row) for row in rows]

    def find_receipt(self, receipt_id):
        key = record_id(receipt_id, "receipt")
        with closing(self.store.connect()) as conn:
            row = conn.execute("SELECT * FROM drainage_receipt WHERE id=?", (key,)).fetchone()
        if row is None:
            raise MissingRecord("This drainage receipt does not exist.")
        return _receipt_from_row(row)

    def verify_receipt_sources(self, receipt):
        order = self.find_order(receipt.order_id)
        handle = self.store.find_capture(receipt.capture_id, order.workspace_id)
        fingerprint = receipt_fingerprint(order.id, handle.binding(), receipt.reading, receipt.check_report)
        if fingerprint != receipt.fingerprint:
            raise StaleRecord("The saved receipt no longer matches its original photograph.")
        return order, handle

    def review_history(self, receipt_id):
        receipt = self.find_receipt(receipt_id)
        with closing(self.store.connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM drainage_review WHERE receipt_id=? ORDER BY revision", (receipt.id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def review(self, receipt_id, payload):
        receipt = self.find_receipt(receipt_id)
        self.verify_receipt_sources(receipt)
        state = member(payload.get("status"), REVIEW_STATES, "Drainage review decision")
        if state == "verified" and receipt.check_report["status"] != "confirmed":
            reason = {
                "rejected": "the actual receipt labels exclude the order",
                "pending": "the original receipt still has unreadable fields; re-read before verifying",
            }.get(receipt.check_report["status"], "the receipt does not confirm the order")
            raise InputError("Only a receipt whose actual labels confirm the order can be verified; " + reason + ".")
        if state == "retake" and receipt.check_report["status"] == "confirmed":
            raise InputError("A confirmed receipt cannot be sent for retake.")
        expected = integer(payload.get("revision", 0), "Previous review revision", 0, 100000)
        observer = text_value(payload.get("reviewer", ""), "Inspector initials", 50)
        note = text_value(payload.get("note", ""), "Review note", 700, required=state != "verified")
        identity = uuid4().hex
        with self.store.transaction() as conn:
            previous = conn.execute(
                "SELECT id,revision,status FROM drainage_review WHERE receipt_id=? ORDER BY revision DESC LIMIT 1",
                (receipt.id,),
            ).fetchone()
            revision = previous["revision"] if previous is not None else 0
            if revision != expected:
                raise StaleRecord("The review changed after this page opened. Reload before recording it.")
            latest = previous["id"] if previous is not None else None
            if state == "pending-note" and previous is not None:
                state = previous["status"]
            conn.execute(
                "INSERT INTO drainage_review VALUES (?,?,?,?,?,?,?,?)",
                (identity, receipt.id, latest, state, observer, note, now_iso(), revision + 1),
            )
        return {"record": next(item for item in self.review_history(receipt.id) if item["id"] == identity),
                "reading_status": receipt.check_report["status"]}
