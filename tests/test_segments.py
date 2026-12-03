"""Segmented calibration certificates: endpoint tie-break, crossing envelopes,
chain range review, and atomic intake."""

import json
import sqlite3
import tempfile
import threading
import unittest
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from measureaccord.api import Server
from measureaccord import metrology

EXAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "segments.json").read_text(encoding="utf-8")
)


class SegmentChainScenario(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "catalog.sqlite"
        self.start()
        for entry in EXAMPLE["records"]:
            status, body = self.call(entry["resource"], entry["body"])
            self.assertEqual(status, 201, body)

    def start(self):
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.stop, self.server, self.thread)

    @staticmethod
    def stop(server, thread):
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()

    def call(self, route, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(f"http://127.0.0.1:{self.server.server_port}/{route}", data, headers)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def preview(self, query):
        status, result = self.call("assessments/preview", query)
        self.assertEqual(status, 200, result)
        return result

    def test_endpoint_without_error_uses_later_segment(self):
        result = self.preview(EXAMPLE["endpoint_query"])
        self.assertEqual(result["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in result["paths"]], [["C-SEG"]])
        output = result["paths"][0]["steps"][0]["output"]
        # Junction 300 K: earlier law gives 300; the later (negative-slope) law
        # y = 605 - x gives 305, and the zero-uncertainty point must take it.
        self.assertEqual(output, {
            "value": "305", "standard_uncertainty": "0", "min": "305", "max": "305",
        })

    def test_crossing_envelope_covers_both_segments_including_negative_slope(self):
        result = self.preview(EXAMPLE["wide_query"])
        self.assertEqual(result["status"], "UNIQUE_PATH")
        self.assertEqual([p["certificates"] for p in result["paths"]],
                         [["C-SEG", "C-NEXT-WIDE"]])
        seg_output = result["paths"][0]["steps"][0]["output"]
        # Reading 302 +/- 3 spans the 300 junction:
        #  earlier segment (slope +1): envelope [299, 305]
        #  later segment (slope -1, offset 605): mapped centre 303, envelope [300, 306]
        # hull [299, 306] is carried as a symmetric Signal(302.5, 3.5).
        self.assertEqual(seg_output["min"], "299.0")
        self.assertEqual(seg_output["max"], "306.0")
        self.assertEqual(Decimal(seg_output["min"]), Decimal("299"))
        self.assertEqual(Decimal(seg_output["max"]), Decimal("306"))
        self.assertEqual(seg_output["value"], "302.5")
        self.assertEqual(seg_output["standard_uncertainty"], "3.5")
        # The wide next certificate passes the merged envelope unchanged.
        final = result["paths"][0]["result"]
        self.assertEqual(final, seg_output)

    def test_center_passes_but_envelope_exceeds_next_certificate(self):
        result = self.preview(EXAMPLE["query"])
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["reason"], "no_admissible_path")
        # Centre 302.5 lies inside C-NEXT-NARROW [300, 304], but the merged
        # envelope [299, 306] does not fit; that chain must be rejected.
        self.assertIn(
            {"prefix": ["C-SEG"], "certificate": "C-NEXT-NARROW",
             "reason": "certificate_range_exceeded"},
            result["rejections"],
        )
        self.assertEqual(result["paths"], [])

    def test_segment_span_gate_rejects_envelope_outside_tiling(self):
        result = self.preview(EXAMPLE["far_query"])
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertIn(
            {"prefix": [], "certificate": "C-SEG",
             "reason": "certificate_range_exceeded"},
            result["rejections"],
        )

    def test_segmented_chain_issues_replayable_proof(self):
        query = EXAMPLE["endpoint_query"]
        preview = self.preview(query)
        status, proof = self.call("proofs", query)
        self.assertEqual(status, 201)
        self.assertEqual(proof["assessment"], preview)
        self.assertEqual(self.call("proofs", query), (201, proof))

        status, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["digest_matches"], verified)
        self.assertTrue(verified["replay_matches"], verified)
        self.assertTrue(verified["valid"], verified)

        # Reopen the database from a fresh server; the segmented record and the
        # proof must survive and still replay at the recorded cutoff.
        self.stop(self.server, self.thread)
        self.start()
        self.assertEqual(self.call(f"proofs/{proof['id']}"), (200, proof))
        status, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["valid"], verified)


class SegmentIntakeAtomicity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "catalog.sqlite"
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(lambda: self.thread.is_alive() and (
            self.server.shutdown(), self.thread.join(timeout=3), self.server.server_close()))
        for resource, body in [
            ("labs", {"id": "lab", "name": "Lab"}),
            ("instruments", {"id": "src", "lab": "lab", "unit": "K",
                             "min": "0", "max": "500"}),
            ("instruments", {"id": "dst", "lab": "lab", "unit": "K",
                             "min": "0", "max": "500"}),
        ]:
            self.assertEqual(self.call(resource, body)[0], 201)

    def call(self, route, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(f"http://127.0.0.1:{self.server.server_port}/{route}", data, headers)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def certificate(self, cert_id, segments, **overrides):
        body = {
            "id": cert_id, "source": "src", "target": "dst", "issuer": "lab",
            "input_unit": "K", "output_unit": "K", "segments": segments,
            "from": "2026-01-01T00:00:00Z", "until": "2027-01-01T00:00:00Z",
        }
        body.update(overrides)
        return body

    @staticmethod
    def segment(low, high, scale="1", offset="0", uncertainty="0"):
        return {"min": low, "max": high, "scale": scale, "offset": offset,
                "standard_uncertainty": uncertainty}

    def catalog_rows(self, cert_id):
        with sqlite3.connect(self.database) as db:
            return db.execute("SELECT kind, id FROM records WHERE id = ?", (cert_id,)).fetchall()

    def test_overlap_rejected_without_leftover_segments(self):
        body = self.certificate("bad-overlap", [
            self.segment("250", "310"),
            self.segment("300", "370", scale="-1", offset="605"),
        ])
        status, result = self.call("certificates", body)
        self.assertEqual(status, 400)
        self.assertIn("overlap", result["error"])
        self.assertEqual(self.call("certificates/bad-overlap")[0], 404)
        self.assertEqual(self.catalog_rows("bad-overlap"), [])

        # The identifier was never consumed: the corrected whole certificate is
        # accepted in one atomic write.
        good = self.certificate("bad-overlap", [
            self.segment("250", "300"),
            self.segment("300", "370", scale="-1", offset="605"),
        ])
        self.assertEqual(self.call("certificates", good)[0], 201)
        status, stored = self.call("certificates/bad-overlap")
        self.assertEqual(status, 200)
        self.assertEqual(len(stored["segments"]), 2)
        self.assertEqual(self.catalog_rows("bad-overlap"), [("certificates", "bad-overlap")])

    def test_gap_rejected_without_leftover_segments(self):
        body = self.certificate("bad-gap", [
            self.segment("250", "299"),
            self.segment("300", "370", scale="-1", offset="605"),
        ])
        status, result = self.call("certificates", body)
        self.assertEqual(status, 400)
        self.assertIn("gap", result["error"])
        self.assertEqual(self.call("certificates/bad-gap")[0], 404)
        self.assertEqual(self.catalog_rows("bad-gap"), [])

    def test_zero_segment_scale_and_bad_shape_rejected(self):
        body = self.certificate("bad-scale", [self.segment("250", "300", scale="0")])
        self.assertEqual(self.call("certificates", body)[0], 400)
        self.assertEqual(self.catalog_rows("bad-scale"), [])

        body = self.certificate("bad-shape", [{"min": "250", "max": "300"}])
        self.assertEqual(self.call("certificates", body)[0], 400)
        self.assertEqual(self.catalog_rows("bad-shape"), [])

        body = self.certificate("empty", [])
        self.assertEqual(self.call("certificates", body)[0], 400)

    def test_tiling_accepted_regardless_of_payload_order(self):
        body = self.certificate("unsorted", [
            self.segment("300", "370", scale="-1", offset="605"),
            self.segment("250", "300"),
        ])
        status, _ = self.call("certificates", body)
        self.assertEqual(status, 201)
        status, stored = self.call("certificates/unsorted")
        self.assertEqual(status, 200)
        # The stored document keeps the submitted order; evaluation orders it.
        self.assertEqual([s["min"] for s in stored["segments"]], ["300", "250"])


class SegmentMetrologyUnits(unittest.TestCase):
    def cert(self, segments, unit="K"):
        return {"input_unit": unit, "output_unit": unit, "segments": segments}

    def seg(self, low, high, scale="1", offset="0", uncertainty="0"):
        return {"min": low, "max": high, "scale": scale, "offset": offset,
                "standard_uncertainty": uncertainty}

    def test_tiling_validation(self):
        metrology.parse_segments(
            [self.seg("250", "300"), self.seg("300", "370")], "K", "K")
        with self.assertRaisesRegex(ValueError, "overlap"):
            metrology.parse_segments(
                [self.seg("250", "310"), self.seg("300", "370")], "K", "K")
        with self.assertRaisesRegex(ValueError, "gap"):
            metrology.parse_segments(
                [self.seg("250", "299"), self.seg("300", "370")], "K", "K")

    def test_endpoint_tie_break_goes_to_later_segment(self):
        segments = metrology.parse_segments(
            [self.seg("0", "100", scale="1"),
             self.seg("100", "200", scale="2", offset="-90")], "K", "K")
        chosen = metrology.point_segment(segments, Decimal("100"))
        self.assertEqual((chosen.scale, chosen.offset), (Decimal("2"), Decimal("-90")))
        self.assertEqual(metrology.point_segment(segments, Decimal("99")).scale, Decimal("1"))
        self.assertEqual(metrology.point_segment(segments, Decimal("200")).scale, Decimal("2"))

    def test_crossing_hull_with_negative_slope_and_rss(self):
        certificate = self.cert([
            self.seg("250", "300", scale="1", offset="0", uncertainty="4"),
            self.seg("300", "370", scale="-1", offset="605", uncertainty="4"),
        ])
        signal = metrology.Signal(Decimal("302"), Decimal("3"))
        output = metrology.apply_certificate(signal, certificate)
        evidence = output.evidence()
        # Each segment propagates RSS sqrt(3^2 + 4^2) = 5 around its mapped
        # centre: earlier [297, 307], later (negative slope) centre 303 -> [298, 308].
        # Hull [297, 308] -> Signal(302.5, 5.5).
        self.assertEqual(evidence, {
            "value": "302.5",
            "standard_uncertainty": "5.5",
            "min": "297.0",
            "max": "308.0",
        })
        self.assertTrue(output.envelope.low <= Decimal("297"))
        self.assertTrue(output.envelope.high >= Decimal("308"))

    def test_zero_uncertainty_junction_uses_later_law_directly(self):
        certificate = self.cert([
            self.seg("0", "100", scale="1", offset="0"),
            self.seg("100", "200", scale="2", offset="-90"),
        ])
        output = metrology.apply_certificate(
            metrology.Signal(Decimal("100"), Decimal("0")), certificate)
        self.assertEqual(output.evidence(), {
            "value": "110", "standard_uncertainty": "0", "min": "110", "max": "110",
        })

    def test_out_of_range_signal_raises(self):
        certificate = self.cert([self.seg("250", "300"), self.seg("300", "370")])
        with self.assertRaisesRegex(ValueError, "outside the segmented"):
            metrology.apply_certificate(
                metrology.Signal(Decimal("400"), Decimal("1")), certificate)

    def test_single_segment_envelope_preserves_flat_math(self):
        certificate = self.cert([self.seg("0", "200", scale="-1", offset="300",
                                          uncertainty="0.1")])
        output = metrology.apply_certificate(
            metrology.Signal(Decimal("150"), Decimal("2")), certificate)
        # centre 300-150 = 150; standard sqrt(2^2 + 0.1^2)
        self.assertEqual(output.value, Decimal("150"))
        self.assertAlmostEqual(float(output.standard), (4.01) ** 0.5, places=9)


if __name__ == "__main__":
    unittest.main()
