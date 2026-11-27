from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .algorithm import dispatch, narrow, shift_bounds
from .contracts import ClosureRecord, InvalidRow, SamplingRelease, parse_closure, parse_release


@dataclass(frozen=True, slots=True)
class SamplingRejection:
    line: int
    field: str
    code: str


def validate_releases(rows: Iterable[Mapping[str, Any]]):
    accepted: list[SamplingRelease] = []
    rejected: list[SamplingRejection] = []
    for line, raw in enumerate(rows, 1):
        try:
            accepted.append(parse_release(raw))
        except InvalidRow as issue:
            rejected.append(SamplingRejection(line, issue.field, issue.code))
    return accepted, rejected


def validate_closures(rows: Iterable[Mapping[str, Any]]):
    accepted: list[ClosureRecord] = []
    rejected: list[SamplingRejection] = []
    for line, raw in enumerate(rows, 1):
        try:
            accepted.append(parse_closure(raw))
        except InvalidRow as issue:
            rejected.append(SamplingRejection(line, issue.field, issue.code))
    return accepted, rejected


def _closure_map(records: Iterable[ClosureRecord]) -> dict[str, bool]:
    outcomes: dict[str, bool] = {}
    for row in records:
        if row.rma in outcomes and outcomes[row.rma] != row.mismatch:
            raise ValueError(f'CLOSURE_DISAGREEMENT:{row.rma}')
        outcomes[row.rma] = row.mismatch
    return outcomes


def dispatch_sampling(rows: Iterable[Mapping[str, Any]], *, sample_size, batch_id, **options) -> dict:
    """派出抽验单，逐行隔离字段错误，保留原因码和行号。

    失败后重试沿用同一 batch_id：永久随机键不变，原名单和抽中机会复现。
    """
    accepted, rejected = validate_releases(rows)
    items = dispatch(accepted, sample_size=sample_size, batch_id=batch_id, **options)
    return {
        'records': [asdict(item) for item in items],
        'accepted_count': len(accepted),
        'rejected_count': len(rejected),
        'errors': [asdict(error) for error in rejected],
        'sample_size': min(sample_size, len(accepted)),
        'batch_id': batch_id,
    }


def settle_shift(rows: Iterable[Mapping[str, Any]], closures: Iterable[Mapping[str, Any]],
                 *, alert_cents, shift_id, sample_size, batch_id, **options) -> dict:
    """交班判断：派单、结案映射与漏判金额上下界一次给出。"""
    accepted, rejected = validate_releases(rows)
    closure_rows, closure_rejections = validate_closures(closures)
    items = dispatch(accepted, sample_size=sample_size, batch_id=batch_id, **options)
    outcomes = _closure_map(closure_rows)
    settlement = shift_bounds(items, outcomes=outcomes,
                              alert_cents=alert_cents, shift_id=shift_id)
    return {
        'settlement': settlement,
        'sampling': [asdict(item) for item in items],
        'accepted_count': len(accepted),
        'rejected_count': len(rejected),
        'errors': [asdict(error) for error in rejected],
        'closure_rejections': [asdict(error) for error in closure_rejections],
    }


def narrow_with_closures(settlement: dict, closures: Iterable[Mapping[str, Any]]) -> dict:
    """晚到结案记录接着缩窄原区间，逐行隔离字段错误。"""
    closure_rows, rejected = validate_closures(closures)
    narrowed = narrow(settlement, _closure_map(closure_rows))
    narrowed['closure_rejections'] = [asdict(error) for error in rejected]
    return narrowed
