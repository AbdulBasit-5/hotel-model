"""API tests for the Stage 2 (time-to-cancellation) endpoints."""

import pytest

import backend.app as app_module
from backend.app import app

BOOKING = {
    'hotel': 'City Hotel', 'lead_time': 120, 'deposit_type': 'No Deposit',
    'market_segment': 'Online TA', 'distribution_channel': 'TA/TO', 'adr': 110.0,
}


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c


def test_health_reports_stage2(client):
    data = client.get('/api/health').get_json()
    assert 'Stage 2' in data['stage']
    assert data['stage_2_loaded'] is True
    assert 'DC-CRH' in data['stage_2_status']


def test_summary_contains_novelties_and_paper(client):
    res = client.get('/api/stage2/summary')
    assert res.status_code == 200
    data = res.get_json()
    assert len(data['summary']['novelties']) >= 5
    assert data['paper_comparison']['stage2_c_index'] == 0.812


def test_benchmarks_filtering(client):
    data = client.get('/api/stage2/benchmarks?hotel=H1&protocol=P3').get_json()
    assert data['count'] == 2
    models = {r['model'] for r in data['benchmarks']}
    assert any('DC-CRH' in m for m in models) and any('Kaplan' in m for m in models)
    for r in data['benchmarks']:
        assert 'H1' in r['hotel'] and 'P3' in r['protocol']
        assert {'c_index_td', 'ibs', 'ipa', 'arrival_auc'} <= set(r)


def test_dc_crh_beats_kaplan_meier_on_p3(client):
    rows = client.get('/api/stage2/benchmarks?protocol=P3').get_json()['benchmarks']
    for hotel in ('H1', 'H2'):
        ours = next(r for r in rows if hotel in r['hotel'] and 'DC-CRH' in r['model'])
        km = next(r for r in rows if hotel in r['hotel'] and 'Kaplan' in r['model'])
        assert ours['ibs'] < km['ibs']
        assert ours['c_index_td'] > 0.6
        assert ours['ipa'] > 0


def test_ablation_and_landmarks(client):
    data = client.get('/api/stage2/ablation').get_json()
    assert len(data['ablation']) == 8
    assert len(data['landmarks']) > 0
    assert 'dc_crh_auc' in data['landmarks'][0]


def test_cohorts(client):
    assert client.get('/api/stage2/cohorts').status_code == 200
    data = client.get('/api/stage2/cohorts?by=competing').get_json()
    assert len(data['curves']) == 2
    assert client.get('/api/stage2/cohorts?by=nonsense').status_code == 400


def test_predict_returns_profile(client):
    res = client.post('/api/stage2/predict', json=BOOKING)
    assert res.status_code == 200
    d = res.get_json()
    assert d['success'] is True
    assert d['risk_tier'] in {'LOW', 'MEDIUM', 'HIGH'}
    assert 0 <= d['total_attrition_probability'] <= 1
    assert d['days_remaining'] == 120
    assert len(d['curve']) >= 2 and len(d['bins']) >= 2
    assert d['bins'][-1]['label'] == 'Arrival day'
    assert isinstance(d['contributing_factors'], list)


def test_predict_conditional_on_days_elapsed(client):
    early = client.post('/api/stage2/predict', json={**BOOKING, 'days_elapsed': 0}).get_json()
    late = client.post('/api/stage2/predict', json={**BOOKING, 'days_elapsed': 113}).get_json()
    assert late['days_remaining'] == 7
    assert late['early_cancel_probability'] <= early['early_cancel_probability'] + 1e-6


def test_non_refund_is_riskier(client):
    nd = client.post('/api/stage2/predict', json=BOOKING).get_json()
    nr = client.post('/api/stage2/predict', json={**BOOKING, 'deposit_type': 'Non Refund'}).get_json()
    assert nr['total_attrition_probability'] > nd['total_attrition_probability']


@pytest.mark.parametrize('payload, fragment', [
    ({**BOOKING, 'days_elapsed': 500}, 'cannot exceed'),
    ({**BOOKING, 'days_elapsed': -1}, 'out of bounds'),
    ({**BOOKING, 'otb_same_night': 'many'}, 'must be a valid'),
    ({**BOOKING, 'deposit_type': 'Free'}, 'Invalid value'),
    ({**BOOKING, 'lead_time': -3}, 'out of bounds'),
])
def test_predict_validation(client, payload, fragment):
    res = client.post('/api/stage2/predict', json=payload)
    assert res.status_code == 400
    assert fragment in res.get_json()['error']


def test_predict_malformed_json(client):
    res = client.post('/api/stage2/predict', data='not json', content_type='text/plain')
    assert res.status_code == 400


def test_batch(client):
    res = client.post('/api/stage2/predict/batch', json={'bookings': [BOOKING, {**BOOKING, 'lead_time': 5}]})
    assert res.status_code == 200
    d = res.get_json()
    assert d['count'] == 2
    assert client.post('/api/stage2/predict/batch', json={'bookings': []}).status_code == 400
    assert client.post('/api/stage2/predict/batch', json={'bookings': [BOOKING] * 101}).status_code == 400


def test_stage2_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setattr(app_module, 'survival_artifact', None)
    assert client.post('/api/stage2/predict', json=BOOKING).status_code == 503
    assert client.post('/api/stage2/predict/batch', json={'bookings': [BOOKING]}).status_code == 503
