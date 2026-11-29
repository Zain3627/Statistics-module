"""Conservative domestic-league labels inferred from training team rosters.

Competition strings contain continental cups and historical clubs after
transfers. A team is assigned only if at least three training players have an
unambiguous domestic slug and >=70% of those votes agree. Other teams remain
unknown; unknown is *not* a ninth league shared by unrelated clubs.
"""

from collections import Counter

import numpy as np
import pandas as pd


DOMESTIC_LEAGUES = (
    "premier_league", "la_liga", "serie_a", "bundesliga", "ligue_1",
    "egyptian_premier_league", "saudi_pro_league", "turkish_super_lig",
)


def _domestic_vote(competition: str) -> str | None:
    found = set(str(competition).split(",")) & set(DOMESTIC_LEAGUES)
    return next(iter(found)) if len(found) == 1 else None


class DomesticLeagueEncoder:
    def __init__(self, minimum_votes: int = 3, minimum_agreement: float = 0.7):
        self.minimum_votes = minimum_votes
        self.minimum_agreement = minimum_agreement
        self.teams: dict[str, dict] = {}
        self.fitted = False

    @staticmethod
    def _key(team_id: object) -> str | None:
        return str(int(float(team_id))) if pd.notna(team_id) else None

    def fit(self, training: pd.DataFrame) -> "DomesticLeagueEncoder":
        if training.empty or not {"team_id", "competition"}.issubset(training.columns):
            raise ValueError("Training rows require team_id and competition")
        self.teams = {}
        for team_id, group in training.groupby("team_id", dropna=True):
            votes = Counter(filter(None, (_domestic_vote(value) for value in group["competition"])))
            if not votes:
                continue
            league, count = votes.most_common(1)[0]
            agreement = count / sum(votes.values())
            if count >= self.minimum_votes and agreement >= self.minimum_agreement:
                self.teams[self._key(team_id)] = {
                    "league": league, "votes": count, "agreement": agreement,
                }
        self.fitted = True
        return self

    def transform(self, players: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
        if not self.fitted:
            raise ValueError("Fit the league mapping on training players first")
        if "team_id" not in players:
            raise ValueError("Players need team_id for league assignment")
        league = players["team_id"].map(
            lambda team_id: self.teams.get(self._key(team_id), {}).get("league", "unknown")
        )
        one_hot = np.zeros((len(players), len(DOMESTIC_LEAGUES)), dtype=np.float32)
        for index, slug in enumerate(DOMESTIC_LEAGUES):
            one_hot[:, index] = league.eq(slug).to_numpy(dtype=np.float32)
        return one_hot, league

    def settings(self) -> dict:
        return {
            "leagues_in_order": list(DOMESTIC_LEAGUES),
            "minimum_votes": self.minimum_votes,
            "minimum_agreement": self.minimum_agreement,
            "unknown_handling": "all-zero input, excluded from league reconstruction loss",
            "mapping_is_train_only": True,
            "teams": self.teams,
        }
