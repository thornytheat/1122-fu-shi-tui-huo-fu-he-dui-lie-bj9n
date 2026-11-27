from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from . import audit_sampling, desk_quota, inspection_score, parcel_scan, return_replay, return_signals, shop_identity


DEFAULT_CAPACITY = 9
CLOSE = 140
MODEL_CUTOFF = 102
# 抽验位紧张：14 件放行建议只派 5 个抽验位。
AUDIT_SAMPLE_SIZE = 5
AUDIT_BATCH_ID = 'shift-20261127-1'
# 漏判金额警戒线（分），交班时两端在同一侧才签结论。
# 取在交班下界与晚到结案后的确定值之间：交班时区间横跨警戒线必须挂起，
# 晚到结案把区间钉死后才落到 FAIL 一侧。
AUDIT_ALERT_CENTS = 180000


def load_counter_statement():
    journal = Path(__file__).resolve().parents[2] / 'sample_data' / 'western_region_return_counter.json'
    return json.loads(journal.read_text(encoding='utf-8'))


def join_identity(accepted_scans, requests):
    declared = {row['rma']: row for row in requests}
    unmatched = []
    qualified = []
    for scan in accepted_scans:
        declaration = declared.get(scan['rma'])
        if declaration:
            qualified.append(declaration | scan)
        else:
            unmatched.append({'rma': scan['rma'], 'reason': 'NO_DECLARED_AUTHORIZATION'})
    return qualified, unmatched


def prepare_score_inputs(feature_rows):
    scored = []
    for record in feature_rows:
        if record['valid']:
            weight, seal, repeat, lateness = record['features']
            scored.append(record | {'weight_z': weight, 'open_seal': seal, 'repeat_log': repeat, 'extra_days': lateness,
                                    'found_mismatch': False, 'labeled': 0})
    return scored


def compute_rows(declared, identities, scans, desk):
    decisions = {item['rma']: item for item in desk}
    reason = {item['rma']: item['reason'] for item in scans if not item['valid']}
    reason.update({item['rma']: item['reason'] for item in identities if not item['valid']})
    result = []
    for authorization in declared:
        rma = authorization['rma']
        action = decisions.get(rma)
        confidence = action['score'] if action and action['in_scope'] else None
        result.append({
            'rma': rma,
            'shop': authorization['original_shop'],
            'category': authorization['category'],
            'refund': round(authorization['amount'] / 100, 2),
            'confidence': round(confidence, 3) if confidence is not None else None,
            'place': action['desk_slot'] if action else None,
            'status': action['state'] if action else '资料隔离',
            'reason': action['reason'] if action else reason.get(rma, 'MISSING_INSPECTABLE_PARCEL'),
        })
    return sorted(result, key=lambda row: (row['place'] is None, row['place'] or 0, row['shop'], row['rma']))


def audit_stage_records(audit):
    """把抽验派单与交班区间压平成工作台可渲染的证据行。"""
    outcomes = {detail['rma']: detail for detail in audit['settlement']['confirmed_detail']}
    open_cases = {part['rma']: part for part in audit['settlement']['open_cases']}
    records = []
    for item in audit['sampling']:
        if item['rma'] in outcomes:
            closure = '已确认错件'
        elif item['rma'] in open_cases:
            closure = '未结案'
        else:
            closure = '已结案好件'
        records.append({
            'rma': item['rma'],
            'shop': item['shop'],
            'amount_yuan': round(item['amount'] / 100, 2),
            'inclusion_probability': round(item['inclusion_probability'], 4),
            'desk_slot': item['desk_slot'],
            'selected': item['selected'],
            'closure': closure,
            'upper_bound_yuan': round(open_cases.get(item['rma'], {}).get('upper_cents', 0) / 100, 2),
        })
    settlement = audit['settlement']
    records.append({
        'rma': '交班结论',
        'shop': settlement['shift_id'],
        'amount_yuan': None,
        'inclusion_probability': None,
        'desk_slot': None,
        'selected': None,
        'closure': settlement['decision'],
        'upper_bound_yuan': round(settlement['upper_cents'] / 100, 2),
    })
    return records


def run(capacity: int | None = None) -> dict:
    source = load_counter_statement()
    scans = parcel_scan.evaluate(source['scans'], statement_close=CLOSE)
    valid_scans = [row for row in scans['records'] if row['valid']]
    authorizations, unmatched = join_identity(valid_scans, source['requests'])
    linked = shop_identity.evaluate(authorizations)
    candidates = {row['rma']: row for row in source['requests']}
    merged = [candidates[row['rma']] | row for row in linked['records'] if row['valid']]
    features = return_signals.evaluate(merged, history=source['history'], cutoff=MODEL_CUTOFF)
    serving_rows = prepare_score_inputs(features['records'])
    scores = inspection_score.evaluate(serving_rows, history=source['learned'], cutoff=MODEL_CUTOFF)
    features_by_rma = {row['rma']: row for row in serving_rows}
    requests = [features_by_rma[entry['rma']] | entry | {'score': entry['score'] or 0} for entry in scores['records']]
    desk = desk_quota.evaluate(requests, capacity=capacity if capacity is not None else DEFAULT_CAPACITY)
    replay = return_replay.evaluate(source['settled'], as_of=CLOSE)
    audit = audit_sampling.settle_shift(
        source['audit_releases'], source['audit_closures'],
        alert_cents=AUDIT_ALERT_CENTS, shift_id=AUDIT_BATCH_ID,
        sample_size=AUDIT_SAMPLE_SIZE, batch_id=AUDIT_BATCH_ID)
    audit_settlement = audit['settlement']
    # 晚到结案记录接着缩窄原区间。
    audit_narrowed = audit_sampling.narrow_with_closures(
        audit_settlement, source['audit_late_closures'])
    rows = compute_rows(source['requests'], linked['records'], scans['records'], desk['records'])
    states = Counter(row['status'] for row in rows)
    summaries = [
        ('验包流水', f'收到 {len(valid_scans)} 笔可检面单，另记录撤回与异常', scans),
        ('换店去重', f"归并到 {len(linked['records'])} 个授权", linked),
        ('退货特征', '只以结算前历史估计商品称重误差', features),
        ('验包评分', '历史按结算顺序切为训练和校准两段', scores),
        ('复核配额', f"已派件 {states['已派复核']} 单，门店集中度受限", desk),
        ('退货复盘', f"仅复核 {replay['records'][0]['settled']} 单已结单据", replay),
        ('抽验派单', f"派 {sum(item['selected'] for item in audit['sampling'])} 个抽验位，"
                     f"交班区间{'可签结论' if audit_settlement['conclusive'] else '挂起待结案'}",
         {'records': audit_stage_records(audit), 'errors': audit['errors']}),
    ]
    return {
        'reconciliation': {
            'counter_health': parcel_scan.inspect_counter_health(scans,statement_close=CLOSE),
            'refund_register': shop_identity.reconcile_refund_register(source['requests'], linked['records'], desk['records'], scans['records']),
            'rolling_validation': inspection_score.validate_availability(source['learned'], with_labels_before=MODEL_CUTOFF),
            'staffing_frontier': desk_quota.compare_desk_plans(requests),
            'location_review': return_replay.reconcile_counter_locations(source['settled'],as_of=CLOSE),
            'audit_shift': {
                'handover': audit_settlement,
                'after_late_closures': audit_narrowed,
            },
        },
        'metrics': {'退货申请': len(rows), '可放行': states['放行推荐'], '本轮复核': states['已派复核'],
                    '人工待处理': states['人工待处理'] + states['资料隔离'],
                    '抽验位': AUDIT_SAMPLE_SIZE,
                    '未结案件': audit_settlement['open_case_count']},
        'columns': {'rma': '申请编号', 'shop': '原门店', 'category': '商品组', 'refund': '退款金额',
                    'confidence': '模型概率', 'place': '复核位', 'status': '当前处理', 'reason': '复核依据'},
        'rows': rows,
        'series': [{'label': f"{round(item['threshold']*100)}%", 'value': item['missed_cents']/100}
                   for item in replay['records'][1:]],
        'stages': [{'title': title, 'summary': summary, 'records': record['records'] + (unmatched if title == '换店去重' else []),
                    'errors': record['errors']} for title, summary, record in summaries],
    }
