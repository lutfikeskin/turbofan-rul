"""cards.json içindeki görevlerden özel (private) bir Trello panosu kurar.

Önizleme: python trello/setup_board.py
Kurulum:  python trello/setup_board.py --create

1. https://trello.com/power-ups/admin adresinde bir Power-Up oluşturup API key alın.
2. API key'in yanındaki Token bağlantısıyla token üretin.
3. Proje klasöründe .env dosyası açıp iki satır yazın (dosya git'e girmez):
   TRELLO_KEY=...
   TRELLO_TOKEN=...
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = "https://api.trello.com/1"


def credentials():
    values = dict(os.environ)
    env_file = HERE.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    if not values.get("TRELLO_KEY") or not values.get("TRELLO_TOKEN"):
        raise SystemExit("TRELLO_KEY ve TRELLO_TOKEN bulunamadı. Dosyanın başındaki adımlara bakın.")
    return values["TRELLO_KEY"], values["TRELLO_TOKEN"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true", help="panoyu gerçekten oluştur")
    args = parser.parse_args()
    plan = json.loads((HERE / "cards.json").read_text(encoding="utf-8"))

    for card in plan["cards"]:
        print(f"{card['due'].replace('T', ' ')}  {card['name']}")
    if not args.create:
        print(f"\nÖnizleme: {len(plan['cards'])} kart. Oluşturmak için --create ekleyin.")
        return

    key, token = credentials()
    session = requests.Session()
    session.headers["Authorization"] = f'OAuth oauth_consumer_key="{key}", oauth_token="{token}"'

    def call(method, path, **data):
        response = session.request(method, f"{API}/{path}", json=data or None, timeout=30)
        if not response.ok:
            raise SystemExit(f"Trello hatası {response.status_code} ({path}): {response.text[:200]}\n"
                             "Yarım kalmış bir pano oluştuysa Trello'da kapatıp yeniden çalıştırın.")
        return response.json()

    boards = call("GET", "members/me/boards?fields=name,closed,url")
    for board in boards:
        if board["name"] == plan["board"] and not board["closed"]:
            raise SystemExit(f"Bu adda bir pano zaten var: {board['url']}")

    board = call("POST", "boards", name=plan["board"], defaultLists=False, defaultLabels=False,
                 prefs_permissionLevel="private")
    print("\nPano:", board["url"])
    lists = {name: call("POST", "lists", name=name, idBoard=board["id"], pos="bottom")["id"]
             for name in plan["lists"]}
    labels = {name: call("POST", "labels", name=name, color=color, idBoard=board["id"])["id"]
              for name, color in plan["labels"].items()}
    for card in plan["cards"]:
        due = datetime.fromisoformat(card["due"]).astimezone().isoformat()
        created = call(
            "POST", "cards",
            idList=lists["Yapılacak"],
            name=card["name"],
            desc="Parçaları paylaşın, akşam birlikte kontrol edin. Ekip kontrolü bitmeden sonraki adıma geçmeyin.",
            due=due, idLabels=[labels[card["label"]]], pos="bottom",
        )
        parts = [f"Parça {i} (isim: ...): {part}" for i, part in enumerate(card["parts"], 1)]
        for title, items in (("Parçalar", parts), ("Ekip kontrolü", card["check"])):
            checklist = call("POST", "checklists", idCard=created["id"], name=title, pos="bottom")
            for item in items:
                call("POST", f"checklists/{checklist['id']}/checkItems", name=item, pos="bottom")
    cards = call("GET", f"boards/{board['id']}/cards?fields=id")
    if len(cards) != len(plan["cards"]):
        raise SystemExit(f"Beklenen {len(plan['cards'])} kart, panoda {len(cards)} var. Panoyu kontrol edin.")
    print(f"{len(lists)} liste, {len(cards)} kart kuruldu.")
    print("Tamam. Ekip arkadaşlarınızı panodaki Paylaş düğmesinden davet edin.")


if __name__ == "__main__":
    main()
