from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any


class InvalidRow(ValueError):
    def __init__(self, field: str, code: str):
        super().__init__(f'{field}: {code}')
        self.field = field
        self.code = code


def number(row: Mapping, key: str, low: float, high: float, field: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InvalidRow(field, 'EXPECTED_NUMBER')
    if not low <= value <= high or not math.isfinite(value):
        raise InvalidRow(field, 'OUT_OF_RANGE')
    return float(value)


def integer(row: Mapping, key: str, low: int, high: int, field: str) -> int:
    value = row.get(key)
    if type(value) is not int:
        raise InvalidRow(field, 'EXPECTED_INTEGER')
    if not low <= value <= high:
        raise InvalidRow(field, 'OUT_OF_RANGE')
    return value


def text(row: Mapping, key: str, field: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidRow(field, 'EXPECTED_NONEMPTY_TEXT')
    if len(value.strip()) > 80:
        raise InvalidRow(field, 'TEXT_TOO_LONG')
    return value.strip()


def flag(row: Mapping, key: str, field: str) -> bool:
    value = row.get(key)
    if type(value) is not bool:
        raise InvalidRow(field, 'EXPECTED_FLAG')
    return value


@dataclass(frozen=True, slots=True)
class SamplingRelease:
    """验包评分给出的放行建议（抽验总体中的一件）。"""
    rma: str
    shop: str
    score: float
    amount: int
    arrival: int


@dataclass(frozen=True, slots=True)
class ClosureRecord:
    """晚到的结案记录：好件或错件。"""
    rma: str
    mismatch: bool
    closed: int


def parse_release(values: Mapping[str, Any]) -> SamplingRelease:
    if not isinstance(values, Mapping):
        raise InvalidRow('audit_sampling', 'EXPECTED_OBJECT')
    rma = text(values, 'rma', 'audit_sampling.rma')
    shop = text(values, 'shop', 'audit_sampling.shop')
    score = number(values, 'score', 0, 1, 'audit_sampling.score')
    amount = integer(values, 'amount', 1, 1000000, 'audit_sampling.amount')
    arrival = integer(values, 'arrival', 0, 10000000, 'audit_sampling.arrival')
    return SamplingRelease(rma=rma, shop=shop, score=score, amount=amount, arrival=arrival)


def parse_closure(values: Mapping[str, Any]) -> ClosureRecord:
    if not isinstance(values, Mapping):
        raise InvalidRow('audit_sampling.closure', 'EXPECTED_OBJECT')
    rma = text(values, 'rma', 'audit_sampling.closure.rma')
    mismatch = flag(values, 'mismatch', 'audit_sampling.closure.mismatch')
    closed = integer(values, 'closed', 0, 10000000, 'audit_sampling.closure.closed')
    return ClosureRecord(rma=rma, mismatch=mismatch, closed=closed)
