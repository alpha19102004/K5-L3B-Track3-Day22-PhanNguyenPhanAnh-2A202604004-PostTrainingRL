"""S3: verify one JSON object with an unambiguous integer net_quantity."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def verify_json_quantity(text, answer, truncated=False):
    """Accept exactly {"net_quantity": integer}, without duplicate keys or truncation."""
    if (not isinstance(text, str) or type(truncated) is not bool or truncated
            or verify_integer(answer, answer) != 1.0):
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return 0.0
    if (type(value) is not dict or set(value) != {"net_quantity"}
            or type(value["net_quantity"]) is not int):
        return 0.0
    return float(str(value["net_quantity"]) == answer)
