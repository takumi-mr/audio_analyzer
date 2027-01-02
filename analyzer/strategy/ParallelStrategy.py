from collections.abc import Sequence
from functools import partial
from typing import Any

from analyzer.AudioAnalyzer import merge_result
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from analyzer.parallel import run_parallel
from model.AudioSignal import AudioSignal


class ParallelStrategy(IAnalysisStrategy):
    """互いの結果を使わない strategy を同時に実行し、結果を並び順にまとめる戦略"""

    def __init__(self, strategies: Sequence[IAnalysisStrategy]) -> None:
        self.strategies = strategies

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        results = run_parallel(
            partial(strategy.analyze, dict(signals), dict(params or {}))
            for strategy in self.strategies
        )
        merged: dict[str, Any] = {"status": "success"}
        for result in results:
            merge_result(merged, result)
        return merged
