# Zodiac solution (instructor reference)

The finished version of the student `zodiac` folder: same files, with every TODO completed,
plus the tests. Don't share this folder with students before the session ends.

Use it to:
- Check a student's TODO against the answer (`tools.py`, `agent.py`).
- Rescue a student who fell behind: copy the file they're stuck on into their `zodiac` folder.
- Demo the finished app if your own live coding breaks.

```bash
cp .env.example .env            # your own keys
docker compose up -d --build
docker compose exec lab bash
python setup/check_setup.py
uvicorn app:app --reload --port 8000
pytest -q                       # 24 pass; the live Wikipedia test may skip
```

The tests need no Azure: they fake the model and the speech service.
