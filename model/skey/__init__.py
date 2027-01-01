"""S-KEY (Deezer, MIT License) の推論部分の移植。

出典: https://github.com/deezer/skey
chromanet.py / convnext.py / hcqt.py は原典のまま (import のみ変更)、
重み skey.safetensors は原典の skey.pt から推論に必要なテンソルだけを取り出したもの。
"""
