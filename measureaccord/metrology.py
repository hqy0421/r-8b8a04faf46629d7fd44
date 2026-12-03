"""Unit conversion and linear calibration propagation."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext


PRECISION = 60
DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Unit:
    dimension: str
    scale: Decimal
    offset: Decimal = Decimal(0)


UNITS = {
    "K": Unit("temperature", Decimal(1)),
    "degC": Unit("temperature", Decimal(1), Decimal("273.15")),
    "m": Unit("length", Decimal(1)),
    "cm": Unit("length", Decimal("0.01")),
    "mm": Unit("length", Decimal("0.001")),
    "um": Unit("length", Decimal("0.000001")),
    "Pa": Unit("pressure", Decimal(1)),
    "kPa": Unit("pressure", Decimal(1000)),
    "bar": Unit("pressure", Decimal(100000)),
}


def number(value):
    if not isinstance(value, str) or len(value) > 40 or not DECIMAL_TEXT.fullmatch(value):
        raise ValueError("quantities must be decimal strings")
    try:
        n = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal string") from exc
    if not n.is_finite() or len(n.as_tuple().digits) > 24 or abs(n.as_tuple().exponent) > 24:
        raise ValueError("decimal is outside supported precision")
    return n


def unit(code):
    if not isinstance(code, str) or code not in UNITS:
        raise ValueError("unsupported unit")
    return UNITS[code]


def absolute(value, code):
    definition = unit(code)
    with localcontext(prec=PRECISION):
        return number(value) * definition.scale + definition.offset


def uncertainty(value, code):
    n = number(value)
    if n < 0:
        raise ValueError("uncertainty must be nonnegative")
    with localcontext(prec=PRECISION):
        return n * unit(code).scale


def shown(value):
    return format(value, "f")


@dataclass(frozen=True)
class Interval:
    low: Decimal
    high: Decimal

    def covers(self, other):
        return self.low <= other.low and other.high <= self.high

    def intersects(self, other):
        return self.low <= other.high and other.low <= self.high


def bounds(record, code):
    result = Interval(absolute(record["min"], code), absolute(record["max"], code))
    if result.low > result.high:
        raise ValueError("minimum exceeds maximum")
    return result


SEGMENT_FIELDS = ("min", "max", "scale", "offset", "standard_uncertainty")


@dataclass(frozen=True)
class Segment:
    """One contiguous piece of a segmented certificate, in canonical coordinates."""

    low: Decimal          # lower range endpoint in canonical input units
    high: Decimal         # upper range endpoint in canonical input units
    scale: Decimal        # nonzero linear coefficient, canonical input -> canonical output
    offset: Decimal       # additive offset in canonical output units
    standard: Decimal     # segment certificate uncertainty in canonical output units

    @property
    def domain(self):
        return Interval(self.low, self.high)


def parse_segment(raw, input_unit, output_unit):
    if not isinstance(raw, dict) or set(raw) != set(SEGMENT_FIELDS):
        raise ValueError("segment must have fields: " + ", ".join(SEGMENT_FIELDS))
    low = absolute(raw["min"], input_unit)
    high = absolute(raw["max"], input_unit)
    if low > high:
        raise ValueError("segment minimum exceeds maximum")
    scale = number(raw["scale"])
    if scale == 0:
        raise ValueError("scale cannot be zero")
    offset = number(raw["offset"])
    standard = uncertainty(raw["standard_uncertainty"], output_unit)
    return Segment(low, high, scale, offset, standard)


def parse_segments(raw_segments, input_unit, output_unit):
    """Validate the segment tiling and return the segments ordered by range.

    Adjacent segments share their common endpoint. Shared endpoints are the only
    allowed contact: a positive-length overlap and any gap are both rejected.
    """
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("certificate segments must be a non-empty list")
    segments = [parse_segment(item, input_unit, output_unit) for item in raw_segments]
    segments.sort(key=lambda segment: (segment.low, segment.high))
    for earlier, later in zip(segments, segments[1:]):
        if earlier.high > later.low:
            raise ValueError("certificate segments overlap")
        if earlier.high < later.low:
            raise ValueError("certificate segments leave a gap")
    return segments


def certificate_range(certificate):
    """Full input interval a certificate accepts (the segment span when segmented)."""
    if certificate.get("segments"):
        segments = parse_segments(
            certificate["segments"], certificate["input_unit"], certificate["output_unit"]
        )
        return Interval(segments[0].low, segments[-1].high)
    return bounds(certificate, certificate["input_unit"])


def point_segment(segments, value):
    """Segment owning a nominal input point.

    A point exactly on a common endpoint belongs to the later (higher-range)
    segment; the final segment also owns its upper endpoint.
    """
    for index, segment in enumerate(segments):
        if value < segment.low or value > segment.high:
            continue
        if value == segment.high and index < len(segments) - 1:
            continue
        return segment
    raise ValueError("reading lies outside the segmented certificate range")


@dataclass(frozen=True)
class Signal:
    value: Decimal
    standard: Decimal

    @property
    def envelope(self):
        with localcontext(prec=PRECISION):
            return Interval(self.value - self.standard, self.value + self.standard)

    def evidence(self):
        span = self.envelope
        return {
            "value": shown(self.value),
            "standard_uncertainty": shown(self.standard),
            "min": shown(span.low),
            "max": shown(span.high),
        }


def from_reading(record):
    return Signal(
        absolute(record["value"], record["unit"]),
        uncertainty(record["standard_uncertainty"], record["unit"]),
    )


def propagate(signal, scale, offset, extra):
    """Apply one linear calibration; uncertainty is RSS after scaling upstream."""
    with localcontext(prec=PRECISION):
        return Signal(
            signal.value * scale + offset,
            ((signal.standard * scale) ** 2 + extra ** 2).sqrt(),
        )


def apply_certificate(signal, certificate):
    """Coefficients are in canonical dimensions, regardless of submitted range units.

    A flat certificate propagates through its single linear law. A segmented
    certificate resolves the reading against the segment tiling:

    * A zero-error reading sitting exactly on a common endpoint uses the later
      segment (``point_segment`` tie-break).
    * An error-bearing envelope that reaches more than one segment is propagated
      through every segment it touches and the returned Signal's envelope is the
      tight hull covering all of them. Slopes may be negative; per-segment
      envelopes are built around the mapped center, so endpoint reversal is
      accounted for before the hull is taken.
    """
    if not certificate.get("segments"):
        with localcontext(prec=PRECISION):
            return propagate(
                signal,
                number(certificate["scale"]),
                number(certificate["offset"]),
                uncertainty(certificate["standard_uncertainty"], certificate["output_unit"]),
            )

    segments = parse_segments(
        certificate["segments"], certificate["input_unit"], certificate["output_unit"]
    )
    envelope = signal.envelope
    touching = [segment for segment in segments if segment.domain.intersects(envelope)]
    if not touching:
        raise ValueError("reading lies outside the segmented certificate range")

    if len(touching) == 1:
        segment = touching[0]
        return propagate(signal, segment.scale, segment.offset, segment.standard)

    if envelope.low == envelope.high:
        # Singleton (zero uncertainty) at a shared endpoint: the later segment wins.
        segment = point_segment(segments, signal.value)
        return propagate(signal, segment.scale, segment.offset, segment.standard)

    spans = [
        propagate(signal, segment.scale, segment.offset, segment.standard).envelope
        for segment in touching
    ]
    low = min(span.low for span in spans)
    high = max(span.high for span in spans)
    with localcontext(prec=PRECISION):
        center = (low + high) / 2
        standard = (high - low) / 2
    return Signal(center, standard)
