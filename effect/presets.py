"""ジャンル変換プリセットの宣言。新しいジャンルは PRESETS に1件追加するだけで増やせる"""

from dataclasses import dataclass

from effect.dsp import (
    Fx,
    bitcrush,
    chorus,
    compress,
    delay,
    eq,
    high_shelf,
    hp,
    low_shelf,
    lp,
    peak,
    reverb,
    saturate,
    widen,
)


@dataclass(frozen=True)
class StemFx:
    gain_db: float = 0.0
    chain: tuple[Fx, ...] = ()


@dataclass(frozen=True)
class DrumPart:
    """16分音符ステップのパターン。X=強 x=中 o=弱 .=休み。長さは16の倍数 (複数小節可)"""

    kit: str
    pattern: dict[str, str]
    level: float  # 原曲の平均音量に対する比
    chain: tuple[Fx, ...] = ()


@dataclass(frozen=True)
class NotePart:
    """コード進行に追従するパート。pattern は16分ステップ、gate は音の長さ(拍)。

    ベースの pattern: r=ルート 5=五度 8=オクターブ上 w=ウォーキング
    和音の pattern: X/x/o=強弱。空文字ならコードごとに伸ばす
    """

    tone: str
    pattern: str
    level: float
    gate: float = 0.25
    power_chord: bool = False
    chain: tuple[Fx, ...] = ()


@dataclass(frozen=True)
class GenrePreset:
    id: str
    label: str
    description: str
    target_bpm: float
    max_stretch: float  # テンポ変更の上限 (0.12 = ±12%)
    stems: dict[str, StemFx]
    drums: DrumPart | None = None
    bass: NotePart | None = None
    chords: NotePart | None = None
    swing: float = 0.0  # 0=ストレート 0.33=三連
    swing_unit: int = 16  # 跳ねさせる音符 (8 or 16)
    humanize_ms: float = 0.0
    sidechain: float = 0.0  # 拍頭で音量を沈ませる量 (0-1)
    wow_ms: float = 0.0  # テープ風のピッチ揺れ
    vinyl: float = 0.0  # レコードノイズ量 (原曲比)


PRESETS: dict[str, GenrePreset] = {
    p.id: p
    for p in (
        GenrePreset(
            id="dance",
            label="Dance / House",
            description="4つ打ちキックとサイドチェイン、スーパーソウの裏打ち",
            target_bpm=124,
            max_stretch=0.14,
            stems={
                "vocals": StemFx(0, (eq(hp(120)), compress(), delay(0.75, 0.18))),
                "drums": StemFx(-16, (eq(hp(250)),)),
                "bass": StemFx(-15, (eq(lp(400)),)),
                "other": StemFx(-1, (eq(hp(200), high_shelf(6000, 3)), widen(1.3))),
            },
            drums=DrumPart(
                "electronic",
                {
                    "kick": "X...X...X...X...",
                    "snare": "....x.......x...",
                    "hat": "x.o.x.o.x.o.x.oo",
                    "open": "..x...x...x...x.",
                },
                level=0.58,
            ),
            bass=NotePart("synthbass", "..rr..rr..rr..r8", 0.5, 0.22),
            chords=NotePart(
                "supersaw", "x..x..x...x..x..", 0.32, 0.4, chain=(reverb(1.4, 0.25),)
            ),
            sidechain=0.7,
        ),
        GenrePreset(
            id="lofi",
            label="Lo-Fi Hip Hop",
            description="遅めのヨレたビート、エレピ、レコードノイズとテープの揺れ",
            target_bpm=80,
            max_stretch=0.15,
            stems={
                "vocals": StemFx(-3, (eq(hp(250), lp(3800)), reverb(1.0, 0.2))),
                "drums": StemFx(-18, (eq(lp(3500)),)),
                "bass": StemFx(-3, (eq(lp(700)), saturate(1.5))),
                "other": StemFx(
                    0, (bitcrush(10, 2), eq(hp(150), lp(3200)), saturate(1.8))
                ),
            },
            drums=DrumPart(
                "dusty",
                {
                    "kick": "X......xX.x.....X.....x.X..x....",
                    "snare": "....X.......X..o....X.......X...",
                    "hat": "x.o.x.o.x.o.x.o.x.o.x.oox.o.x.o.",
                },
                level=0.5,
                chain=(saturate(1.6), eq(lp(5500))),
            ),
            chords=NotePart(
                "epiano",
                "x.....o...x.....",
                0.35,
                1.4,
                chain=(eq(lp(2800)), chorus(), reverb(0.9, 0.2)),
            ),
            swing=0.24,
            humanize_ms=9,
            wow_ms=1.6,
            vinyl=0.045,
        ),
        GenrePreset(
            id="rock",
            label="Rock",
            description="生ドラム風8ビートと、コードに追従する歪みギター",
            target_bpm=132,
            max_stretch=0.10,
            stems={
                "vocals": StemFx(
                    1, (eq(hp(130), peak(3000, 3)), saturate(1.4), compress())
                ),
                "drums": StemFx(-9, (saturate(1.6),)),
                "bass": StemFx(-8, (saturate(2.5), eq(lp(2500)))),
                "other": StemFx(-2, (saturate(2.0), eq(hp(180), peak(2200, 3)))),
            },
            drums=DrumPart(
                "rock",
                {
                    "kick": "X.....x.X.x.....X.....x.X.x...x.",
                    "snare": "....X.......X.......X.......X...",
                    "hat": "X.x.X.x.X.x.X.x.X.x.X.x.X.x.X...",
                    "open": "..............................x.",
                },
                level=0.55,
                chain=(compress(), reverb(0.5, 0.15)),
            ),
            bass=NotePart(
                "pickbass", "r.r.r.r.r.r.r.r.", 0.4, 0.45, chain=(saturate(1.6),)
            ),
            chords=NotePart(
                "guitar",
                "X.x.x.X.x.x.X.x.",
                0.42,
                0.48,
                power_chord=True,
                chain=(saturate(9.0), eq(hp(110), peak(1600, 4), lp(4200))),
            ),
            humanize_ms=4,
        ),
        GenrePreset(
            id="jazz",
            label="Jazz",
            description="スウィングするライドとブラシ、ウォーキングベース、エレピ",
            target_bpm=128,
            max_stretch=0.10,
            stems={
                "vocals": StemFx(0, (eq(high_shelf(7000, -3)), reverb(1.3, 0.22))),
                "drums": StemFx(-20, (eq(lp(6000)),)),
                "bass": StemFx(-18, (eq(lp(500)),)),
                "other": StemFx(-2, (eq(lp(5000), low_shelf(250, 2)),)),
            },
            drums=DrumPart(
                "brush",
                {
                    "open": "X...x.x.X...x.x.",
                    "hat": "....x.......x...",
                    "kick": "o.......o.......",
                    "snare": "......o.........o.....o...o.....",
                },
                level=0.32,
                chain=(reverb(0.8, 0.15),),
            ),
            bass=NotePart("upright", "w...w...w...w...", 0.5, 0.9),
            chords=NotePart(
                "epiano",
                "x.....x...........o...x.........",
                0.32,
                0.6,
                chain=(reverb(1.2, 0.2),),
            ),
            swing=0.33,
            swing_unit=8,
            humanize_ms=8,
        ),
        GenrePreset(
            id="ambient",
            label="Ambient",
            description="ドラムを消し、長い残響と柔らかいパッドで包む",
            target_bpm=72,
            max_stretch=0.15,
            stems={
                "vocals": StemFx(
                    -5, (eq(lp(5000)), delay(1.5, 0.35), reverb(4.5, 0.9))
                ),
                "drums": StemFx(-30, (eq(lp(1500)), reverb(4.0, 0.9))),
                "bass": StemFx(-6, (eq(lp(300)),)),
                "other": StemFx(
                    -3, (eq(lp(3500)), chorus(4, 0.25), reverb(5.0, 1.0), widen(1.5))
                ),
            },
            chords=NotePart("pad", "", 0.45, chain=(reverb(4.0, 0.7), widen(1.3))),
        ),
        GenrePreset(
            id="hiphop",
            label="Hip Hop / Trap",
            description="808サブベース、細かいハイハット、ハーフタイムのクラップ",
            target_bpm=142,
            max_stretch=0.10,
            stems={
                "vocals": StemFx(
                    1, (eq(hp(120), high_shelf(6000, 2)), compress(-8, 5))
                ),
                "drums": StemFx(-20, (eq(hp(300)),)),
                "bass": StemFx(-20, (eq(lp(300)),)),
                "other": StemFx(-1, (eq(hp(180), lp(6000)), reverb(1.2, 0.2))),
            },
            drums=DrumPart(
                "trap",
                {
                    "kick": "X.....x...x.....X..x......x.....",
                    "snare": "........X...............X.......",
                    "hat": "x.x.x.x.x.x.xxxxx.x.x.x.xoxox.x.",
                    "open": "..............x.................",
                },
                level=0.55,
            ),
            bass=NotePart(
                "sub",
                "r.....r...r.....r..r......r.....",
                0.7,
                1.2,
                chain=(saturate(1.5),),
            ),
        ),
        GenrePreset(
            id="synthwave",
            label="80s Synthwave",
            description="16分のシンセベース、広いパッド、残響の深いスネア",
            target_bpm=108,
            max_stretch=0.12,
            stems={
                "vocals": StemFx(
                    0, (eq(hp(120)), chorus(2, 0.8, 0.35), reverb(2.0, 0.3))
                ),
                "drums": StemFx(-16, (eq(hp(200)),)),
                "bass": StemFx(-14, (eq(lp(400)),)),
                "other": StemFx(-1, (eq(hp(180)), chorus(), widen(1.4))),
            },
            drums=DrumPart(
                "retro",
                {
                    "kick": "X.......X.......X.......X.x.....",
                    "snare": "....X.......X.......X.......X...",
                    "hat": "x.x.x.x.x.x.x.x.x.x.x.x.x.x.x.x.",
                },
                level=0.52,
                chain=(reverb(0.7, 0.3, 8000),),
            ),
            bass=NotePart("synthbass", "r.rrr.rrr.rrr.r8", 0.5, 0.22),
            chords=NotePart("pad", "", 0.38, chain=(eq(high_shelf(1500, 5)), chorus())),
            sidechain=0.3,
        ),
    )
}
