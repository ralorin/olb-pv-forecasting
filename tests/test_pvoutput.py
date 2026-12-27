import pandas as pd
import pytest

from pvf.data import pvoutput as pvo


class Reply:
    def __init__(self, code, text, **headers):
        self.status_code, self.text = code, text
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}


class Session:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def get(self, url, params, timeout):
        self.asked.append(params)
        return self.replies.pop(0)


DAY = pd.Timestamp("2022-06-01")
TWO = "20220601,10:30,239,0.054,710,708,0.159,NaN,NaN,NaN,NaN;20220601,10:35,298,0.067,NaN,720,0.159,NaN,NaN,NaN,240.4"


def test_day_is_saved_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(pvo, "folder", lambda plant: tmp_path)
    s = Session(Reply(200, TWO))
    (tmp_path / "20220601.csv").write_text(pvo.fetch_day(s, 7, DAY))
    (tmp_path / "20220602.csv").write_text("")
    df = pvo.read(7)
    assert s.asked[0]["sid1"] == 7 and s.asked[0]["d"] == "20220601"
    assert list(df.index) == [pd.Timestamp("2022-06-01 10:30"), pd.Timestamp("2022-06-01 10:35")]
    assert df["avg_power"].tolist() == [708, 720]
    assert df["inst_power"].isna().tolist() == [False, True]


def test_empty_day_limit_and_refusal(monkeypatch):
    waits = []
    monkeypatch.setattr(pvo, "wait", lambda headers: waits.append(headers))
    assert pvo.fetch_day(Session(Reply(400, "Bad request 400: No status found")), 7, DAY) == ""
    s = Session(Reply(403, "Forbidden 403: Exceeded 300 requests per hour"), Reply(200, TWO))
    assert pvo.fetch_day(s, 7, DAY).count("\n") == 2 and len(waits) == 1
    with pytest.raises(SystemExit):
        pvo.fetch_day(Session(Reply(401, "Unauthorized 401: Inaccessible System ID")), 7, DAY)


def test_wait_until_reset():
    slept = []
    pvo.wait({"X-Rate-Limit-Reset": "1100"}, now=lambda: 1000.0, sleep=slept.append)
    assert slept == [105]
