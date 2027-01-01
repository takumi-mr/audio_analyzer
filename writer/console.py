import io
import sys


def tolerate_unencodable_output() -> None:
    """
    表示できない文字を ? に置き換え、曲名などが原因で処理全体が止まるのを防ぐ。
    日本語版 Windows で出力をファイルに保存すると文字コードが cp932 になり、
    「é」や「—」などを print した時点で例外になる。
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
