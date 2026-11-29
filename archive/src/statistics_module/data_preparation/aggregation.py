"""Aggregate player statistics across competitions and seasons."""

import numpy as np
import pandas as pd


RATE_COLUMNS = {
    "rating",
    "accuratePassesPercentage",
    "successfulDribblesPercentage",
    "accurateCrossesPercentage",
    "groundDuelsWonPercentage",
    "aerialDuelsWonPercentage",
    "totalDuelsWonPercentage",
    "goalConversionPercentage",
    "accurateLongBallsPercentage",
    "penaltyConversion",
    "setPieceConversion",
    "tacklesWonPercentage",
    "scoringFrequency",
}

IDENTITY_COLUMNS = {
    "player_id",
    "player_name",
    "player_slug",
    "team_id",
    "team_name",
    "season_year",
    "competition",
}


def aggregate_players_by_year(
    dataframes: list[pd.DataFrame],
) -> list[pd.DataFrame]:
    """Combine competition statistics into one player table per season.

    Args:
        dataframes: Competition-season DataFrames returned by the CSV loader.

    Returns:
        One DataFrame per season. Each player appears once in each DataFrame,
        even when the player appeared in several competitions that season.
    """
    if not dataframes:
        return []

    all_data = pd.concat(dataframes, ignore_index=True)
    return [
        _aggregate_players(season_data)
        for _, season_data in all_data.groupby("season_year", sort=True)
    ]


def aggregate_players_by_team_year(
    dataframes: list[pd.DataFrame],
) -> pd.DataFrame:
    """Combine competitions while preserving player, historical team, and season.

    This table is the historical boundary used by team-fit calculations. A
    transferred player therefore remains associated with every team-season in
    which the statistics were produced.
    """
    if not dataframes:
        return pd.DataFrame()
    data = pd.concat(dataframes, ignore_index=True)
    required = {"player_id", "team_id", "season_year"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Player-team aggregation source is missing: {missing}")

    group_columns = ["player_id", "team_id", "season_year"]
    data = data.sort_values(group_columns).copy()
    grouped = data.groupby(group_columns, sort=True, dropna=False)

    metadata_columns = [
        column
        for column in ["player_name", "player_slug", "team_name", "player_position"]
        if column in data.columns
    ]
    metadata = grouped[metadata_columns].last() if metadata_columns else pd.DataFrame()
    metadata["competition"] = grouped["competition"].agg(_join_unique_values)

    numeric_columns = set(data.select_dtypes(include="number").columns)
    additive_columns = sorted(
        numeric_columns
        - IDENTITY_COLUMNS
        - RATE_COLUMNS
        - {"topSpeed", *group_columns}
    )
    totals = grouped[additive_columns].sum(min_count=1)
    result = metadata.join(totals)
    if "topSpeed" in data:
        result["topSpeed"] = grouped["topSpeed"].max()
    return _recalculate_rates(result).reset_index()


def aggregate_weighted_seasons(
    yearly_dataframes: list[pd.DataFrame],
    year_weights: dict[int, float],
) -> pd.DataFrame:
    """Create one weighted multi-season profile per player.

    Counts and minutes are multiplied by their season weight before they are
    summed. Percentages and ratings are then recalculated from those weighted
    totals, so recent seasons can contribute more without averaging rates
    incorrectly.

    Args:
        yearly_dataframes: DataFrames produced by
            :func:`aggregate_players_by_year`.
        year_weights: Weight for each season start year. A missing year uses a
            weight of ``1.0``; a weight of ``0`` excludes that year.

    Returns:
        A single DataFrame containing one weighted profile per player.
    """
    if not yearly_dataframes:
        return pd.DataFrame()
    if any(weight < 0 for weight in year_weights.values()):
        raise ValueError("Season weights cannot be negative")

    all_years = pd.concat(yearly_dataframes, ignore_index=True)
    all_years["_season_weight"] = all_years["season_year"].map(year_weights).fillna(1.0)
    all_years = all_years[all_years["_season_weight"] > 0].copy()
    if all_years.empty:
        return pd.DataFrame()

    seasons = (
        all_years.groupby("player_id")["season_year"]
        .agg(lambda values: ",".join(str(year) for year in sorted(values.unique())))
        .rename("seasons_aggregated")
    )
    teams = (
        all_years.groupby("player_id")["team_name"]
        .agg(_join_unique_values)
        .rename("teams_represented")
    )
    aggregated = _aggregate_players(all_years, weight_column="_season_weight")
    return (
        aggregated.merge(seasons, on="player_id", how="left")
        .merge(teams, on="player_id", how="left")
    )


def add_player_metadata(
    player_statistics: pd.DataFrame,
    player_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich aggregated player profiles with current player metadata.

    Current names and teams from the metadata file replace statistical-source
    values when available. A left join keeps historical players that are not in
    the current metadata file.

    Args:
        player_statistics: One aggregated statistical profile per player.
        player_metadata: Player data loaded from ``teams_players.csv``.

    Returns:
        Player statistics enriched with the available metadata columns.

    Raises:
        ValueError: If the metadata contains more than one row for a player.
    """
    if player_metadata["player_id"].duplicated().any():
        raise ValueError("Player metadata must contain one row per player_id")

    shared_columns = (
        set(player_statistics.columns) & set(player_metadata.columns)
    ) - {"player_id"}
    enriched = player_statistics.merge(
        player_metadata,
        on="player_id",
        how="left",
        suffixes=("", "_metadata"),
        validate="one_to_one",
    )

    for column in shared_columns:
        metadata_column = f"{column}_metadata"
        enriched[column] = enriched[metadata_column].combine_first(enriched[column])

    metadata_duplicates = [f"{column}_metadata" for column in shared_columns]
    return enriched.drop(columns=metadata_duplicates)


def _aggregate_players(
    dataframe: pd.DataFrame,
    weight_column: str | None = None,
) -> pd.DataFrame:
    """Aggregate rows and recalculate non-additive statistics."""
    data = dataframe.sort_values("season_year").copy()
    grouped = data.groupby("player_id", sort=False)

    metadata = grouped[
        ["player_name", "player_slug", "team_id", "team_name", "season_year"]
    ].last()
    metadata["competition"] = grouped["competition"].agg(_join_unique_values)

    numeric_columns = set(data.select_dtypes(include="number").columns)
    additive_columns = sorted(
        numeric_columns
        - IDENTITY_COLUMNS
        - RATE_COLUMNS
        - {"topSpeed", weight_column}
    )

    if weight_column:
        data[additive_columns] = data[additive_columns].mul(
            data[weight_column], axis="index"
        )

    totals = data.groupby("player_id", sort=False)[additive_columns].sum(min_count=1)
    result = metadata.join(totals)
    if "topSpeed" in data:
        result["topSpeed"] = grouped["topSpeed"].max()

    result = _recalculate_rates(result)
    return result.reset_index()


def _recalculate_rates(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Recalculate ratings and percentages from aggregated totals."""
    ground_duels_lost = (dataframe["duelLost"] - dataframe["aerialLost"]).clip(
        lower=0
    )
    rates = pd.DataFrame(
        {
            "rating": _divide(dataframe["totalRating"], dataframe["countRating"]),
            "accuratePassesPercentage": 100
            * _divide(dataframe["accuratePasses"], dataframe["totalPasses"]),
            "successfulDribblesPercentage": 100
            * _divide(dataframe["successfulDribbles"], dataframe["totalContest"]),
            "accurateCrossesPercentage": 100
            * _divide(dataframe["accurateCrosses"], dataframe["totalCross"]),
            "aerialDuelsWonPercentage": 100
            * _divide(
                dataframe["aerialDuelsWon"],
                dataframe["aerialDuelsWon"] + dataframe["aerialLost"],
            ),
            "groundDuelsWonPercentage": 100
            * _divide(
                dataframe["groundDuelsWon"],
                dataframe["groundDuelsWon"] + ground_duels_lost,
            ),
            "totalDuelsWonPercentage": 100
            * _divide(
                dataframe["totalDuelsWon"],
                dataframe["totalDuelsWon"] + dataframe["duelLost"],
            ),
            "goalConversionPercentage": 100
            * _divide(dataframe["goals"], dataframe["totalShots"]),
            "accurateLongBallsPercentage": 100
            * _divide(dataframe["accurateLongBalls"], dataframe["totalLongBalls"]),
            "penaltyConversion": 100
            * _divide(dataframe["penaltyGoals"], dataframe["penaltiesTaken"]),
            "setPieceConversion": 100
            * _divide(dataframe["freeKickGoal"], dataframe["shotFromSetPiece"]),
            "tacklesWonPercentage": 100
            * _divide(dataframe["tacklesWon"], dataframe["tackles"]),
            "scoringFrequency": _divide(
                dataframe["minutesPlayed"], dataframe["goals"]
            ),
            "goalsAssistsSum": dataframe["goals"] + dataframe["assists"],
        },
        index=dataframe.index,
    )
    replaced_columns = RATE_COLUMNS | {"goalsAssistsSum"}
    return pd.concat(
        [dataframe.drop(columns=replaced_columns, errors="ignore"), rates],
        axis="columns",
    ).copy()


def _divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two Series and return zero where the denominator is zero."""
    return pd.Series(
        np.divide(
            numerator,
            denominator,
            out=np.zeros(len(numerator), dtype=float),
            where=denominator.fillna(0).to_numpy() != 0,
        ),
        index=numerator.index,
    )


def _join_unique_values(values: pd.Series) -> str:
    """Join unique comma-separated values while preserving their order."""
    unique_values: list[str] = []
    for value in values.dropna().astype(str):
        for item in value.split(","):
            item = item.strip()
            if item and item not in unique_values:
                unique_values.append(item)
    return ",".join(unique_values)
