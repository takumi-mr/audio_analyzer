"""互いに依存しない計算を同時に実行する補助関数。"""

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor


def run_parallel[T](calls: Iterable[Callable[[], T]]) -> list[T]:
    """
    引数のない関数を同時に実行し、結果を渡した順に返す。

    librosa や numpy は重い計算の間に GIL を離すため、スレッドでも速くなる。
    """
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(lambda call: call(), calls))
