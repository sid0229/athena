"""Batch 6: append-only, hash-chained audit log."""

import sqlite3

import pytest

from athena.review.audit import AuditLog


@pytest.fixture
def log(tmp_path):
    return AuditLog(tmp_path / "audit.db")


def rec(log, **kw):
    base = dict(reviewer="Dr Rao", case_id="case-1", report_hash="h" * 64, finding_id="INT:a|b",
                finding_type="INTERACTION", tier="critical", title="Major interaction: a + b",
                action="confirm")
    return log.record(**(base | kw))


def test_chain_links_and_verifies(log):
    e1 = rec(log)
    e2 = rec(log, action="override", reason_code="already_managed")
    assert e1.prev_hash == "0" * 64 and e2.prev_hash == e1.row_hash
    assert log.verify() == (True, None)


def test_update_and_delete_are_rejected(log):
    rec(log)
    with sqlite3.connect(log.path) as con:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("UPDATE audit SET action='override'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute("DELETE FROM audit")


def test_tampering_is_detected(log):
    rec(log)
    rec(log)
    with sqlite3.connect(log.path) as con:
        con.execute("DROP TRIGGER audit_no_update")
        con.execute("UPDATE audit SET reviewer='someone else' WHERE id=1")
    assert log.verify() == (False, 1)


def test_override_requires_reason(log):
    with pytest.raises(ValueError, match="reason"):
        rec(log, action="override")
    with pytest.raises(ValueError, match="comment"):
        rec(log, action="override", reason_code="other")
    with pytest.raises(ValueError, match="reviewer"):
        rec(log, reviewer=" ")


def test_latest_decision_per_finding_and_report(log):
    rec(log)
    rec(log, action="override", reason_code="extraction_error")
    rec(log, report_hash="x" * 64)
    latest = log.latest_decisions("case-1", "h" * 64)
    assert latest["INT:a|b"].action == "override"


def test_truncation_from_the_end_is_detected(tmp_path):
    import sqlite3
    log = AuditLog(tmp_path / "a.db")
    for i in range(3):
        log.record(reviewer="r", case_id="c", report_hash="h", finding_id=f"f{i}", finding_type="INTERACTION",
                   tier="critical", title="t", action="confirm")
    assert log.verify() == (True, None)
    con = sqlite3.connect(tmp_path / "a.db")
    con.execute("DROP TRIGGER audit_no_delete")
    con.execute("DELETE FROM audit WHERE id = 3")  # tamper: remove the newest row
    con.commit(); con.close()
    ok, bad = log.verify()
    assert not ok and bad == 3
    import pytest
    with pytest.raises(ValueError, match="verification"):
        log.record(reviewer="r", case_id="c", report_hash="h", finding_id="f9", finding_type="INTERACTION",
                   tier="critical", title="t", action="confirm")


def test_corrupt_or_missing_anchor_and_concurrent_writes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    log = AuditLog(tmp_path / "c.db")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda i: log.record(reviewer=f"r{i}", case_id="c", report_hash="h",
                                         finding_id=f"f{i}", finding_type="INTERACTION",
                                         tier="critical", title="t", action="confirm"), range(12)))
    assert len(log.entries()) == 12 and log.verify() == (True, None)

    log.anchor.write_text("{corrupt json")
    ok, _ = log.verify()
    assert not ok

    log.anchor.unlink()
    ok, _ = log.verify()
    assert not ok
