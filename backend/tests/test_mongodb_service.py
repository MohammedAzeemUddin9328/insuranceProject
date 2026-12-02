from app.services.quote_service import QuoteService


class FakeCursor:
    def __init__(self, items):
        self.items = list(items)

    def sort(self, field, direction=-1):
        self.items = sorted(self.items, key=lambda item: item.get(field, 0), reverse=direction == -1)
        return self

    def limit(self, count):
        return self.items[:count]


class FakeCollection:
    def __init__(self):
        self.items = []

    def insert_one(self, payload):
        self.items.append(payload)
        return type("Result", (), {"inserted_id": len(self.items)})()

    def find(self, query=None):
        return FakeCursor(self.items)


class FakeDatabase:
    def __init__(self):
        self.quotes = FakeCollection()

    def __getitem__(self, key):
        return self.quotes


def test_quote_service_persists_record(monkeypatch):
    fake_db = FakeDatabase()

    monkeypatch.setattr(
        "app.services.quote_service.get_database",
        lambda: fake_db,
    )

    service = QuoteService()
    record = service.save_quote(
        {
            "age": 35,
            "sex": "female",
            "bmi": 28.5,
            "children": 2,
            "smoker": False,
            "region": "southwest",
            "premium_estimate": 1100.0,
            "risk_score": 0.08,
        }
    )

    assert record["status"] == "saved"
    assert len(fake_db.quotes.items) == 1
    assert fake_db.quotes.items[0]["premium_estimate"] == 1100.0


def test_quote_service_get_history(monkeypatch):
    fake_db = FakeDatabase()
    fake_db.quotes.items = [
        {"age": 35, "premium_estimate": 1100.0},
        {"age": 40, "premium_estimate": 1200.0},
    ]

    monkeypatch.setattr(
        "app.services.quote_service.get_database",
        lambda: fake_db,
    )

    service = QuoteService()
    history = service.get_history(limit=10)

    assert len(history) == 2
    assert history[0]["premium_estimate"] == 1100.0
