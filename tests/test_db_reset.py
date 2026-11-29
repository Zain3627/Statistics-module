import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from statistics_module import db
from statistics_module.db import __main__ as db_cli


class EnvFileTests(unittest.TestCase):
    def test_parses_values_comments_quotes_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text('# comment\n\nexport DATABASE_URL="postgresql://u:p@h:5432/db"\nOTHER=a=b\n', encoding="utf-8")
            self.assertEqual(db.read_env_file(path), {"DATABASE_URL": "postgresql://u:p@h:5432/db", "OTHER": "a=b"})

    def test_missing_file_is_empty(self):
        self.assertEqual(db.read_env_file(Path("/nonexistent/.env")), {})

    def test_environment_wins_over_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text("DATABASE_URL=from-file\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"DATABASE_URL": "from-env"}):
                self.assertEqual(db.database_url(path), "from-env")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(db.database_url(path), "from-file")

    def test_bracketed_password_is_rejected(self):
        with mock.patch.dict(os.environ, {"DATABASE_URL": "postgresql://u.ref:[secret]@host:5432/postgres"}):
            with self.assertRaises(SystemExit) as raised:
                db.database_url(Path("/nonexistent/.env"))
        self.assertIn("square brackets", str(raised.exception))

    def test_missing_url_exits(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            db.database_url(Path("/nonexistent/.env"))


class ResetGuardTests(unittest.TestCase):
    def _connection(self):
        connection = mock.MagicMock()
        connection.__enter__.return_value = connection
        connection.execute.return_value.fetchone.return_value = (3, 1, 2)
        return connection

    def test_without_yes_nothing_is_executed(self):
        connection = self._connection()
        with mock.patch.object(db_cli, "database_url", return_value="x"), \
             mock.patch.object(db_cli.psycopg, "connect", return_value=connection), \
             mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(db_cli.main(["reset"]), 1)
        executed = [call.args[0] for call in connection.execute.call_args_list]
        self.assertTrue(all(sql == db_cli.COUNTS_SQL for sql in executed))

    def test_with_yes_runs_reset_script(self):
        connection = self._connection()
        with mock.patch.object(db_cli, "database_url", return_value="x"), \
             mock.patch.object(db_cli.psycopg, "connect", return_value=connection), \
             mock.patch("sys.stdout"):
            self.assertEqual(db_cli.main(["reset", "--yes"]), 0)
        executed = [call.args[0] for call in connection.execute.call_args_list]
        self.assertIn((db.SQL_DIR / "reset.sql").read_text(encoding="utf-8"), executed)


class CreateGuardTests(unittest.TestCase):
    def test_refuses_when_public_not_empty(self):
        connection = mock.MagicMock()
        connection.__enter__.return_value = connection
        connection.execute.return_value.fetchone.return_value = (5, 0, 0)
        with mock.patch.object(db_cli, "database_url", return_value="x"), \
             mock.patch.object(db_cli.psycopg, "connect", return_value=connection), \
             mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(db_cli.main(["create"]), 1)
        executed = [call.args[0] for call in connection.execute.call_args_list]
        self.assertNotIn((db.SQL_DIR / "schema.sql").read_text(encoding="utf-8"), executed)

    def test_schema_has_agreed_tables(self):
        sql = (db.SQL_DIR / "schema.sql").read_text(encoding="utf-8")
        tables = re.findall(r"^create table public\.(\w+)", sql, re.M)
        self.assertEqual(sorted(tables), sorted([
            "competitions", "competition_seasons", "teams", "players", "player_team_memberships",
            "player_competition_season_stats", "scouting_players", "player_embeddings",
            "team_embeddings", "league_embeddings"]))


if __name__ == "__main__":
    unittest.main()
