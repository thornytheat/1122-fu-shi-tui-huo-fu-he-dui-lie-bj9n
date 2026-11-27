"""抽验派单与交班区间的核心算法。

抽中机会对高额件倾斜但保留低额件机会：采用混合权重
``amount ** amount_power + floor_cents``，floor 保证低额件权重不为零。
派单使用 Pareto 永久随机数，随机键由派单批次种子和授权单号共同决定，
因此同一批次失败后重试，只要沿用同一 batch_id 就复现原名单和各件抽中机会。

复盘按各件抽中机会折算全班漏判金额（Hansen-Hurwitz 估计）：
抽中且确认为错件的，按 amount / inclusion_probability 放大。
未结案同时保留好件/错件两种可能，给出漏判金额上下界；
两端落在警戒线同一侧才签结论。
"""
from __future__ import annotations

from .contracts import SamplingRelease

from dataclasses import dataclass
from hashlib import sha256
from math import fsum


# 每件至少保留 1 分钱的基础权重，低额放行件也有抽中机会。
DEFAULT_FLOOR_CENTS = 1
DEFAULT_AMOUNT_POWER = 0.5


@dataclass(frozen=True, slots=True)
class SampledItem:
    rma: str
    shop: str
    score: float
    amount: int
    arrival: int
    weight: float
    permanent_key: float
    inclusion_probability: float
    selected: bool
    desk_slot: int | None


def _permanent_key(batch_id: str, rma: str) -> float:
    """同一 (批次, 授权单号) 永远得到同一个均匀随机键。"""
    digest = sha256(f'{batch_id}|{rma}'.encode('utf-8')).digest()
    # 取 64 位大整数映射到 (0, 1)，避开 0/1 端点以保证 Pareto 键有限。
    value = int.from_bytes(digest[:8], 'big') / (1 << 64)
    return min(max(value, 1e-12), 1 - 1e-12)


def inclusion_weights(records, *, amount_power=DEFAULT_AMOUNT_POWER,
                      floor_cents=DEFAULT_FLOOR_CENTS):
    """混合权重：金额倾斜 + 低额保底。"""
    if amount_power <= 0 or floor_cents < 0:
        raise ValueError('INVALID_SAMPLING_WEIGHT')
    weights = []
    for row in records:
        weight = row.amount ** amount_power + floor_cents
        weights.append(weight)
    return weights


def _pareto_keys(records, probabilities, batch_id):
    keys = []
    for row, probability in zip(records, probabilities):
        uniform = _permanent_key(batch_id, row.rma)
        # Pareto πps 排名键：设计抽中机会越大键值越小，越容易入选。
        bounded = min(max(probability, 1e-12), 1 - 1e-12)
        odds = bounded / (1 - bounded)
        keys.append((1 - uniform) / uniform / odds)
    return keys


def _inclusion_probabilities(weights, sample_size):
    """按总体规模缩放的一阶抽中机会。

    样本量为 n 时给定期望抽中概率，再按权重分配并裁到 (0, 1]，
    循环缩放使期望入选数恰好等于 sample_size。
    """
    population = len(weights)
    if population == 0:
        return []
    target = min(sample_size, population)
    probabilities = [target * weight / fsum(weights) for weight in weights]
    # 迭代裁剪：超过 1 的概率钉到 1，剩余预算在其余件之间再分配。
    for _ in range(population + 2):
        fixed = sum(1 for value in probabilities if value >= 1.0)
        if fixed == 0 and target >= population:
            probabilities = [1.0] * population
            break
        free_weight = fsum(weight for weight, value in zip(weights, probabilities) if value < 1.0)
        free_budget = target - fixed
        updated = []
        changed = False
        for weight, value in zip(weights, probabilities):
            if value >= 1.0:
                updated.append(1.0)
            else:
                scaled = 1.0 if free_weight == 0 else free_budget * weight / free_weight
                scaled = min(1.0, scaled)
                updated.append(scaled)
                changed = changed or abs(scaled - value) > 1e-12
        probabilities = updated
        if not changed:
            break
    return probabilities


def dispatch(records, *, sample_size, batch_id, amount_power=DEFAULT_AMOUNT_POWER,
             floor_cents=DEFAULT_FLOOR_CENTS):
    """派出抽验单。sample_size 为紧张的抽验位数量。"""
    if type(sample_size) is not int or sample_size < 1:
        raise ValueError('INVALID_SAMPLE_SIZE')
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError('INVALID_BATCH_ID')
    # 同一授权单号只占一个抽验位；重复且内容冲突时直接报错，避免名单歧义。
    unique = {}
    for row in records:
        if row.rma in unique and unique[row.rma] != row:
            raise ValueError(f'SAMPLING_CONTRADICTORY_RELEASE:{row.rma}')
        unique[row.rma] = row
    ordered = sorted(unique.values(), key=lambda row: (row.arrival, row.shop, row.rma))
    if not ordered:
        return []
    target = min(sample_size, len(ordered))
    weights = inclusion_weights(ordered, amount_power=amount_power, floor_cents=floor_cents)
    probabilities = _inclusion_probabilities(weights, target)
    keys = _pareto_keys(ordered, probabilities, batch_id)
    # Pareto：键值最小的 target 件入选。
    ranked = sorted(range(len(ordered)), key=lambda index: (keys[index], ordered[index].rma))
    selected_positions = set(ranked[:target])
    result = []
    for position, row in enumerate(ordered):
        selected = position in selected_positions
        result.append(SampledItem(
            rma=row.rma,
            shop=row.shop,
            score=row.score,
            amount=row.amount,
            arrival=row.arrival,
            weight=weights[position],
            permanent_key=keys[position],
            inclusion_probability=probabilities[position],
            selected=selected,
            desk_slot=sum(1 for earlier in ranked[:target] if earlier <= position) if selected else None,
        ))
    result.sort(key=lambda item: (item.desk_slot is None, item.desk_slot or 0, item.rma))
    return result


def _confirmed_mismatch_amount(items, outcomes):
    """已抽中且已结案确认的错件，按抽中机会折算。"""
    total = 0.0
    detail = []
    by_rma = {item.rma: item for item in items}
    for rma, mismatch in outcomes.items():
        item = by_rma.get(rma)
        if item is None or not item.selected or not mismatch:
            continue
        scaled = item.amount / item.inclusion_probability
        total += scaled
        detail.append({'rma': rma, 'amount_cents': item.amount,
                       'inclusion_probability': item.inclusion_probability,
                       'scaled_cents': scaled})
    return total, detail


def _open_item_bounds(items, outcomes):
    """未结案件的好件/错件两种可能，按抽中机会折算后的上下界贡献。"""
    bounds = []
    for item in items:
        if item.rma in outcomes:
            continue
        if item.selected:
            # 已抽中但未结案：若确认为错件按 1/π 折算，好件贡献 0。
            upper = item.amount / item.inclusion_probability
        else:
            # 未抽中件没有抽中机会可借，错件只能按本金全额计入上界。
            upper = float(item.amount)
        bounds.append({'rma': item.rma, 'amount_cents': item.amount,
                       'selected': item.selected,
                       'inclusion_probability': item.inclusion_probability,
                       'lower_cents': 0.0, 'upper_cents': upper})
    return bounds


def shift_bounds(items, *, outcomes, alert_cents, shift_id):
    """交班区间：未结案按好件/错件两种可能给出漏判金额上下界。

    outcomes 为已结案映射 rma -> mismatch（好件 False / 错件 True）。
    只有上下界在警戒线同一侧才签结论，否则挂起等待晚到结案。
    """
    if type(alert_cents) is not int or alert_cents < 1:
        raise ValueError('INVALID_ALERT_CENTS')
    if not isinstance(shift_id, str) or not shift_id.strip():
        raise ValueError('INVALID_SHIFT_ID')
    known_rma = {item.rma for item in items}
    unknown = sorted(rma for rma in outcomes if rma not in known_rma)
    if unknown:
        raise ValueError(f'CLOSURE_WITHOUT_RELEASE:{unknown[0]}')
    confirmed, confirmed_detail = _confirmed_mismatch_amount(items, outcomes)
    open_bounds = _open_item_bounds(items, outcomes)
    lower = confirmed + fsum(part['lower_cents'] for part in open_bounds)
    upper = confirmed + fsum(part['upper_cents'] for part in open_bounds)
    decision, reason = _decide(lower, upper, alert_cents)
    return {
        'kind': 'shift_settlement',
        'shift_id': shift_id,
        'alert_cents': alert_cents,
        'confirmed_mismatch_cents': confirmed,
        'confirmed_detail': confirmed_detail,
        'open_cases': open_bounds,
        'open_case_count': len(open_bounds),
        'lower_cents': lower,
        'upper_cents': upper,
        'decision': decision,
        'reason': reason,
        'conclusive': decision != 'HOLD_PENDING_CLOSURE',
    }


def _decide(lower, upper, alert):
    if upper <= alert:
        return 'PASS_WITHIN_LINE', 'BOUNDS_BELOW_ALERT'
    if lower >= alert:
        return 'FAIL_OVER_LINE', 'BOUNDS_ABOVE_ALERT'
    return 'HOLD_PENDING_CLOSURE', 'BOUNDS_STRADDLE_ALERT'


def narrow(settlement, closures):
    """晚到结案记录接着缩窄原区间。

    closures 为 rma -> mismatch 的新增结案映射；每个未结案件结案后，
    其贡献由 [0, upper] 收缩为确定的 0（好件）或 upper（错件）。
    区间会单调收窄：即便上一轮已能签结论，晚到记录仍继续把剩余未结案件钉死。
    原区间不被修改，返回缩窄后的新结案证据。
    """
    open_by_rma = {part['rma']: part for part in settlement['open_cases']}
    if not settlement['open_cases']:
        raise ValueError('SETTLEMENT_FULLY_CLOSED')
    unknown = sorted(rma for rma in closures if rma not in open_by_rma)
    if unknown:
        raise ValueError(f'CLOSURE_NOT_OPEN:{unknown[0]}')
    newly_closed = []
    confirmed = settlement['confirmed_mismatch_cents']
    confirmed_detail = list(settlement['confirmed_detail'])
    for rma, mismatch in closures.items():
        part = open_by_rma[rma]
        resolved = part['upper_cents'] if mismatch else 0.0
        newly_closed.append({'rma': rma, 'mismatch': mismatch,
                             'resolved_cents': resolved})
        confirmed += resolved
        if mismatch:
            confirmed_detail.append(
                {'rma': rma, 'amount_cents': part['amount_cents'],
                 'inclusion_probability': part['inclusion_probability'],
                 'scaled_cents': resolved})
    remaining = [part for part in settlement['open_cases'] if part['rma'] not in closures]
    lower = confirmed + fsum(part['lower_cents'] for part in remaining)
    upper = confirmed + fsum(part['upper_cents'] for part in remaining)
    decision, reason = _decide(lower, upper, settlement['alert_cents'])
    return {
        'kind': 'shift_settlement',
        'shift_id': settlement['shift_id'],
        'alert_cents': settlement['alert_cents'],
        'confirmed_mismatch_cents': confirmed,
        'confirmed_detail': confirmed_detail,
        'open_cases': remaining,
        'open_case_count': len(remaining),
        'lower_cents': lower,
        'upper_cents': upper,
        'decision': decision,
        'reason': reason,
        'conclusive': decision != 'HOLD_PENDING_CLOSURE',
        'newly_closed': sorted(newly_closed, key=lambda part: part['rma']),
    }
