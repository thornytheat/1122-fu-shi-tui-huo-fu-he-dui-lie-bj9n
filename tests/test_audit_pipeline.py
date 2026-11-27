"""抽验派单接入完整工作台后的端到端证据。"""
from returnscope.delivery import MODULES, application
from returnscope.pipeline import (
    AUDIT_ALERT_CENTS,
    AUDIT_BATCH_ID,
    AUDIT_SAMPLE_SIZE,
    load_counter_statement,
    run,
)
from returnscope import audit_sampling


def test_audit_stage_is_the_seventh_module_and_exposed_over_http():
    assert MODULES[-1] == ('audit_sampling', '抽验派单')
    client = application.test_client()
    overview = client.get('/api/overview').get_json()
    assert len(overview['stages']) == len(MODULES) == 7
    stage = client.get('/api/stages/audit_sampling').get_json()
    assert stage['title'] == '抽验派单'
    assert stage['run_id'] == overview['run_id']


def test_handover_holds_when_bounds_straddle_then_late_closures_resolve():
    snapshot = run()
    shift = snapshot['reconciliation']['audit_shift']
    handover, narrowed = shift['handover'], shift['after_late_closures']
    # 交班时区间横跨警戒线，不能签结论。
    assert handover['decision'] == 'HOLD_PENDING_CLOSURE'
    assert handover['lower_cents'] < AUDIT_ALERT_CENTS <= handover['upper_cents']
    # 晚到结案把区间单调钉死到一个点，并落到 FAIL 一侧。
    assert narrowed['open_case_count'] == 0
    assert narrowed['lower_cents'] == narrowed['upper_cents']
    assert narrowed['decision'] == 'FAIL_OVER_LINE'
    assert narrowed['lower_cents'] >= AUDIT_ALERT_CENTS
    assert narrowed['upper_cents'] <= handover['upper_cents']


def test_retry_reuses_roster_while_probabilities_match_design():
    source = load_counter_statement()
    first = audit_sampling.dispatch_sampling(
        source['audit_releases'], sample_size=AUDIT_SAMPLE_SIZE, batch_id=AUDIT_BATCH_ID)
    retry = audit_sampling.dispatch_sampling(
        source['audit_releases'], sample_size=AUDIT_SAMPLE_SIZE, batch_id=AUDIT_BATCH_ID)
    assert retry == first
    assert sum(1 for row in first['records'] if row['selected']) == AUDIT_SAMPLE_SIZE
    assert all(0 < row['inclusion_probability'] <= 1 for row in first['records'])
    # 低额件（600 分）仍保留正的抽中机会。
    smallest = next(row for row in first['records'] if row['rma'] == 'RMA-2014')
    assert smallest['amount'] == 600 and smallest['inclusion_probability'] > 0


def test_audit_metrics_and_stage_records_are_complete():
    snapshot = run()
    assert snapshot['metrics']['抽验位'] == AUDIT_SAMPLE_SIZE
    stage = snapshot['stages'][-1]
    # 14 件放行建议 + 1 行交班结论。
    assert len(stage['records']) == 15
    assert stage['records'][-1]['rma'] == '交班结论'
    assert stage['errors'] == []
