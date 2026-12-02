import io
import os
import sys

import pytest
import requests
from PIL import Image

APP_DIR = os.path.join(os.path.dirname(__file__), '..', 'app')
os.chdir(APP_DIR)  # the app loads models and data by relative path
sys.path.insert(0, os.getcwd())

import app as site  # noqa: E402

SOIL = {'nitrogen': 90, 'phosphorous': 42, 'pottasium': 43}
CROP_FORM = dict(SOIL, ph=6.5, rainfall=200, stt='Maharashtra', city='Pune')


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code, self.body = status, body

    def json(self):
        if self.body is None:
            raise ValueError('not JSON')
        return self.body


@pytest.fixture
def client():
    return site.app.test_client()


@pytest.mark.parametrize('path', ['/', '/crop-recommend', '/fertilizer', '/disease-predict'])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_every_disease_has_advice():
    assert set(site.disease_classes) == set(site.disease_dic)


def test_weather_converts_to_celsius(monkeypatch):
    monkeypatch.setattr(site.config, 'weather_api_key', 'key')
    monkeypatch.setattr(site.requests, 'get',
                        lambda *a, **k: FakeResponse(200, {'main': {'temp': 298.15, 'humidity': 80}}))
    assert site.weather_fetch('Pune') == (25.0, 80)


@pytest.mark.parametrize('response', [
    FakeResponse(404, {}), FakeResponse(401, {}), FakeResponse(200, {}), FakeResponse(200, None)])
def test_weather_errors_return_none(monkeypatch, response):
    monkeypatch.setattr(site.config, 'weather_api_key', 'key')
    monkeypatch.setattr(site.requests, 'get', lambda *a, **k: response)
    assert site.weather_fetch('Pune') is None


def test_weather_timeout_returns_none(monkeypatch):
    def timeout(*a, **k):
        raise requests.Timeout()
    monkeypatch.setattr(site.config, 'weather_api_key', 'key')
    monkeypatch.setattr(site.requests, 'get', timeout)
    assert site.weather_fetch('Pune') is None


def test_missing_key_makes_no_request(monkeypatch):
    def unexpected(*a, **k):
        raise AssertionError('request sent without a key')
    monkeypatch.setattr(site.config, 'weather_api_key', '')
    monkeypatch.setattr(site.requests, 'get', unexpected)
    assert site.weather_fetch('Pune') is None


def test_crop_result_shows_reasons(client, monkeypatch):
    monkeypatch.setattr(site, 'weather_fetch', lambda city: (21.0, 82))
    page = client.post('/crop-predict', data=CROP_FORM).get_data(as_text=True)
    assert 'rice' in page
    assert 'Why this crop' in page and 'points' in page


def test_crop_without_weather(client, monkeypatch):
    monkeypatch.setattr(site, 'weather_fetch', lambda city: None)
    response = client.post('/crop-predict', data=CROP_FORM)
    assert "get the weather" in response.get_data(as_text=True)


# Banana's reference values are N 100, P 75, K 50
@pytest.mark.parametrize('n, p, k, expected', [
    (200, 75, 50, 'The N value of your soil is high'),
    (0, 75, 50, 'The N value of your soil is low'),
    (100, 200, 50, 'The P value of your soil is high'),
    (100, 0, 50, 'The P value of your soil is low'),
    (100, 75, 200, 'The K value of your soil is high'),
    (100, 75, 0, 'The K value of your soil is low')])
def test_fertilizer_branches(client, n, p, k, expected):
    page = client.post('/fertilizer-predict', data={
        'cropname': 'banana', 'nitrogen': n, 'phosphorous': p, 'pottasium': k}).get_data(as_text=True)
    assert expected in page


def test_nitrogen_advice_is_the_right_way_round():
    assert 'sawdust' in site.fertilizer_dic['NHigh'] and 'sawdust' not in site.fertilizer_dic['Nlow']
    assert 'high N value' in site.fertilizer_dic['Nlow']


def test_leaf_upload(client):
    buffer = io.BytesIO()
    Image.new('RGB', (300, 200), 'green').save(buffer, 'PNG')
    buffer.seek(0)
    response = client.post('/disease-predict', data={'file': (buffer, 'leaf.png')})
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'data:image/jpeg;base64,' in page and page.count('class="bar"') == 3


def test_bad_upload_explains_the_problem(client):
    response = client.post('/disease-predict', data={'file': (io.BytesIO(b'not an image'), 'leaf.jpg')})
    assert response.status_code == 400
    assert 'could not be read' in response.get_data(as_text=True)
