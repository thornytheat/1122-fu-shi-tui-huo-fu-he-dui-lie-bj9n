import pytest

from returnscope.audit_sampling.contracts import InvalidRow, parse_closure, parse_release
from returnscope.audit_sampling.service import (
    dispatch_sampling,
    narrow_with_closures,
    settle_shift,
)
from returnscope.audit_sampling import algorithm


def release(name='R1', **changes):
    return dict(rma=name, shop='SX', score=.5, amount=5000, arrival=10) | changes


def selected_rmas(payload):
    return [row['rma'] for row in payload['records'] if row['selected']]


def by_rma(payload):
    return {row['rma']: row for row in payload['records']}


def test_high_amount_is_preferred_over_low_amount_for_scarce_slots():
    rows = [release('LOW', amount=1000), release('HIGH', amount=90000)]
    payload = dispatch_sampling(rows, sample_size=1, batch_id='b1')
    assert selected_rmas(payload) == ['HIGH']
    high, low = by_rma(payload)['HIGH'], by_rma(payload)['LOW']
    assert high['desk_slot'] == 1
    # 高额件抽中机会显著高于低额件，但低额件机会不为零。
    assert high['inclusion_probability'] > low['inclusion_probability'] > 0


def test_low_amount_release_keeps_a_strictly_positive_chance():
    rows = [release(f'R{i}', amount=amount)
            for i, amount in enumerate([50000, 40000, 30000, 20000, 50], 1)]
    payload = dispatch_sampling(rows, sample_size=2, batch_id='b1')
    smallest = by_rma(payload)['R5']
    assert smallest['inclusion_probability'] > 0
    # 换不同批次重试，低额件确实会在某些批次被抽中。
    ever_selected = any(
        'R5' in selected_rmas(dispatch_sampling(rows, sample_size=2, batch_id=f'batch-{b}'))
        for b in range(60)
    )
    assert ever_selected


def test_retry_after_failure_reuses_original_roster_and_probabilities():
    rows = [release(f'R{i}', amount=1000 * i, arrival=i) for i in range(1, 9)]
    first = dispatch_sampling(rows, sample_size=3, batch_id='shift-7')
    retry = dispatch_sampling(rows, sample_size=3, batch_id='shift-7')
    assert retry == first
    assert selected_rmas(retry) == selected_rmas(first)
    # 另一个批次才可能得到不同名单，但各件设计抽中机会保持不变。
    other = dispatch_sampling(rows, sample_size=3, batch_id='shift-8')
    probability_of = lambda payload: {r['rma']: r['inclusion_probability'] for r in payload['records']}
    # 设计抽中机会只取决于权重和名额，与批次随机键无关。
    assert probability_of(other) == probability_of(first)


def test_inclusion_probabilities_sum_to_sample_size_and_never_exceed_one():
    rows = [release(f'R{i}', amount=amount, arrival=i)
            for i, amount in enumerate([1_000_000, 100, 100, 100, 100], 1)]
    for size in (1, 2, 4):
        payload = dispatch_sampling(rows, sample_size=size, batch_id='b')
        probabilities = [row['inclusion_probability'] for row in payload['records']]
        assert all(0 < value <= 1 for value in probabilities)
        assert sum(probabilities) == pytest.approx(float(min(size, len(rows))))
        assert len(selected_rmas(payload)) == min(size, len(rows))


def test_sample_size_at_or_above_population_selects_every_release_once():
    rows = [release('A'), release('B'), release('C')]
    payload = dispatch_sampling(rows, sample_size=9, batch_id='b')
    assert selected_rmas(payload) == ['A', 'B', 'C']
    assert all(row['inclusion_probability'] == 1.0 for row in payload['records'])
    assert [row['desk_slot'] for row in payload['records']] == [1, 2, 3]


def test_duplicate_release_occupies_one_slot_but_conflicting_duplicate_is_blocked():
    rows = [release('A', amount=1000), release('A', amount=1000), release('B')]
    payload = dispatch_sampling(rows, sample_size=2, batch_id='b')
    assert len(payload['records']) == 2 and selected_rmas(payload) == ['A', 'B']
    with pytest.raises(ValueError, match='SAMPLING_CONTRADICTORY_RELEASE'):
        dispatch_sampling([release('A'), release('A', amount=9999)], sample_size=1, batch_id='b')


def test_invalid_rows_are_quarantined_with_field_and_code():
    payload = dispatch_sampling(
        [release('GOOD'), dict(rma='BAD', shop='SX', score=2.0, amount=100, arrival=1),
         dict(rma='BAD2', shop='SX', score=.5, amount=0, arrival=1)],
        sample_size=1, batch_id='b')
    assert payload['accepted_count'] == 1 and payload['rejected_count'] == 2
    assert {error['code'] for error in payload['errors']} == {'OUT_OF_RANGE'}
    assert {error['field'] for error in payload['errors']} == {
        'audit_sampling.score', 'audit_sampling.amount'}


def test_invalid_sample_size_and_batch_are_rejected():
    with pytest.raises(ValueError, match='INVALID_SAMPLE_SIZE'):
        dispatch_sampling([release()], sample_size=0, batch_id='b')
    with pytest.raises(ValueError, match='INVALID_BATCH_ID'):
        dispatch_sampling([release()], sample_size=1, batch_id='  ')


def test_unweighted_design_matches_realized_frequency_over_many_batches():
    rows = [release(f'R{i:02d}', amount=amount, arrival=i)
            for i, amount in enumerate([500, 1200, 300, 8000, 250, 2000, 900, 150, 3000, 600], 1)]
    design = {row['rma']: row['inclusion_probability']
              for row in dispatch_sampling(rows, sample_size=4, batch_id='b0')['records']}
    trials = 2000
    hits = {rma: 0 for rma in design}
    for t in range(trials):
        for rma in selected_rmas(dispatch_sampling(rows, sample_size=4, batch_id=f't-{t}')):
            hits[rma] += 1
    for rma, probability in design.items():
        assert hits[rma] / trials == pytest.approx(probability, abs=.04)


def test_open_shift_cannot_sign_when_bounds_straddle_the_alert_line():
    rows = [release('A', amount=80000), release('B', amount=40000), release('C', amount=20000)]
    settlement = settle_shift(rows, [], alert_cents=50000, shift_id='night',
                              sample_size=2, batch_id='b')['settlement']
    assert settlement['lower_cents'] == 0
    assert settlement['upper_cents'] > 50000
    assert settlement['decision'] == 'HOLD_PENDING_CLOSURE'
    assert settlement['conclusive'] is False


def test_bounds_below_alert_signs_pass_and_confirmed_mismatch_signs_fail():
    rows = [release('A', amount=1000), release('B', amount=2000)]
    passing = settle_shift(rows, [], alert_cents=1_000_000, shift_id='s1',
                           sample_size=1, batch_id='b')['settlement']
    assert passing['upper_cents'] <= 1_000_000
    assert passing['decision'] == 'PASS_WITHIN_LINE' and passing['conclusive'] is True
    # 已抽中确认的错件折算后越过警戒线，下界即越线即可签 FAIL。
    failing = settle_shift([release('A', amount=200000)],
                           [dict(rma='A', mismatch=True, closed=130)],
                           alert_cents=100, shift_id='s2', sample_size=1,
                           batch_id='b')['settlement']
    assert failing['lower_cents'] >= 100 and failing['lower_cents'] == failing['upper_cents']
    assert failing['decision'] == 'FAIL_OVER_LINE' and failing['conclusive'] is True


def test_sampled_mismatch_is_expanded_by_inclusion_probability():
    rows = [release('A', amount=10000), release('B', amount=10000), release('C', amount=10000)]
    result = settle_shift(rows, [dict(rma='A', mismatch=True, closed=130)],
                          alert_cents=1_000_000, shift_id='s', sample_size=2, batch_id='b')
    settlement = result['settlement']
    probability = by_rma(dispatch_sampling(rows, sample_size=2, batch_id='b'))['A']['inclusion_probability']
    assert probability == pytest.approx(2 / 3)
    # 抽中错件按 1/π 折算全班漏判金额。
    assert settlement['confirmed_mismatch_cents'] == pytest.approx(10000 / probability)
    assert settlement['confirmed_detail'][0]['scaled_cents'] == pytest.approx(10000 / probability)


def test_late_good_closures_shrink_upper_bound_without_moving_lower_bound():
    rows = [release('A', amount=60000), release('B', amount=30000)]
    initial = settle_shift(rows, [], alert_cents=90000, shift_id='s',
                           sample_size=1, batch_id='b')['settlement']
    narrowed = narrow_with_closures(initial, [dict(rma='B', mismatch=False, closed=141)])
    good_part = next(part for part in initial['open_cases'] if part['rma'] == 'B')
    assert narrowed['upper_cents'] == pytest.approx(initial['upper_cents'] - good_part['upper_cents'])
    assert narrowed['lower_cents'] == initial['lower_cents'] == 0
    assert narrowed['newly_closed'] == [
        {'rma': 'B', 'mismatch': False, 'resolved_cents': 0.0}]


def test_late_mismatch_closure_lifts_lower_bound_until_the_interval_flips_to_fail():
    rows = [release('A', amount=80000), release('B', amount=40000), release('C', amount=20000)]
    initial = settle_shift(rows, [], alert_cents=50000, shift_id='s',
                           sample_size=1, batch_id='b')['settlement']
    assert initial['decision'] == 'HOLD_PENDING_CLOSURE'
    narrowed = narrow_with_closures(initial, [dict(rma='A', mismatch=True, closed=141)])
    assert narrowed['lower_cents'] >= 50000
    assert narrowed['decision'] == 'FAIL_OVER_LINE' and narrowed['conclusive'] is True
    # 区间单调收窄，上界不会反弹。
    assert narrowed['upper_cents'] <= initial['upper_cents']


def test_narration_continues_after_a_conclusion_until_every_case_is_closed():
    rows = [release('A', amount=200000), release('B', amount=500)]
    # 抽中件 A 已确认错件，折算漏判 200000 分，远超 100 分警戒线。
    initial = settle_shift(rows, [dict(rma='A', mismatch=True, closed=130)],
                           alert_cents=100, shift_id='s', sample_size=1,
                           batch_id='b')['settlement']
    assert initial['decision'] == 'FAIL_OVER_LINE' and initial['open_case_count'] == 1
    narrowed = narrow_with_closures(initial, [dict(rma='B', mismatch=False, closed=141)])
    assert narrowed['open_case_count'] == 0
    assert narrowed['lower_cents'] == narrowed['upper_cents']
    with pytest.raises(ValueError, match='SETTLEMENT_FULLY_CLOSED'):
        narrow_with_closures(narrowed, [dict(rma='A', mismatch=True, closed=143)])


def test_closure_for_unknown_or_non_open_release_is_rejected():
    rows = [release('A')]
    initial = settle_shift(rows, [], alert_cents=1000, shift_id='s',
                           sample_size=1, batch_id='b')['settlement']
    with pytest.raises(ValueError, match='CLOSURE_NOT_OPEN'):
        narrow_with_closures(initial, [dict(rma='GHOST', mismatch=False, closed=141)])
    settled = settle_shift(rows, [dict(rma='A', mismatch=False, closed=130)],
                           alert_cents=1000, shift_id='s2', sample_size=1, batch_id='b')['settlement']
    with pytest.raises(ValueError, match='SETTLEMENT_FULLY_CLOSED'):
        narrow_with_closures(settled, [dict(rma='A', mismatch=True, closed=141)])


def test_conflicting_closures_and_unknown_outcomes_are_explicit():
    rows = [release('A'), release('B')]
    with pytest.raises(ValueError, match='CLOSURE_DISAGREEMENT'):
        settle_shift(rows, [dict(rma='A', mismatch=True, closed=130),
                            dict(rma='A', mismatch=False, closed=131)],
                     alert_cents=1000, shift_id='s', sample_size=1, batch_id='b')
    with pytest.raises(ValueError, match='CLOSURE_WITHOUT_RELEASE'):
        algorithm.shift_bounds(
            algorithm.dispatch(
                [parse_release(release('A'))], sample_size=1, batch_id='b'),
            outcomes={'GHOST': True}, alert_cents=1000, shift_id='s')


def test_alert_and_shift_arguments_are_validated():
    rows = [release('A')]
    with pytest.raises(ValueError, match='INVALID_ALERT_CENTS'):
        settle_shift(rows, [], alert_cents=0, shift_id='s', sample_size=1, batch_id='b')
    with pytest.raises(ValueError, match='INVALID_SHIFT_ID'):
        settle_shift(rows, [], alert_cents=100, shift_id=' ', sample_size=1, batch_id='b')


def test_closure_contract_rejects_bad_fields():
    with pytest.raises(InvalidRow) as info:
        parse_closure(dict(rma='A', mismatch='yes', closed=10))
    assert info.value.code == 'EXPECTED_FLAG'
    assert parse_closure(dict(rma='A', mismatch=False, closed=10)).closed == 10


def test_empty_release_population_produces_empty_roster_and_zero_interval():
    payload = dispatch_sampling([], sample_size=3, batch_id='b')
    assert payload['records'] == [] and payload['sample_size'] == 0
    settlement = settle_shift([], [], alert_cents=1000, shift_id='s',
                              sample_size=3, batch_id='b')['settlement']
    assert settlement['lower_cents'] == settlement['upper_cents'] == 0
    assert settlement['decision'] == 'PASS_WITHIN_LINE'
