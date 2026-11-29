"""Reference outputs: texts written by hand and the vectors that an encoder gave them.

A program compares the vectors of its encoder with stored ones when it starts, and the
manifest of an index build keeps those of the encoder that built it. A model that computes
differently after an upgrade of a library therefore fails a check, instead of giving query
vectors that quietly stop matching an index.
"""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import Field, FiniteFloat

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError
from explorer.models.embedding import EmbeddingProvider, Vectors

SAME = 0.999
"""The lowest cosine between a vector and its reference that `check_reference_outputs` accepts.

On the notebook, the vectors that BGE-M3 gives one text on the GPU and on the CPU have
a cosine of 0.999999, so one set of reference outputs fits both devices.
"""

# Decimals of a stored vector. The rounding moves a cosine by far less than `SAME` allows.
_DECIMALS = 6

type TextKind = Literal["query", "chunk"]
"""Whether a reference text is embedded as a query or as a chunk."""


class ReferenceOutput(ConfigModel):
    """One text, embedded as a query or as a chunk, and its vector."""

    kind: TextKind
    text: str
    # A NaN or an infinity would fail every check, so a reference refuses it when computed or read.
    vector: tuple[FiniteFloat, ...] = Field(min_length=1)


class ReferenceOutputs(ConfigModel):
    """The vectors that one encoder gave to texts written by hand."""

    outputs: tuple[ReferenceOutput, ...] = Field(min_length=1)


# Written for the checks, not taken from a thesis. The last text is longer than 512 tokens,
# where the adapter of BGE-M3 cuts a text, so a change of truncation shows too.
REFERENCE_TEXTS: tuple[tuple[TextKind, str], ...] = (
    ("query", "vliv sucha na výnosy pšenice"),
    ("query", "vplyv sucha na úrodu pšenice"),
    ("query", "effect of drought on wheat yields"),
    (
        "chunk",
        "Práce sleduje, jak dlouhá období sucha mění výnosy ozimé pšenice na jižní Moravě. "
        "Data pocházejí z pokusných polí za posledních dvacet let.",
    ),
    (
        "chunk",
        "Práca skúma, ako dlhé obdobia sucha menia úrodu ozimnej pšenice na južnom Slovensku. "
        "Údaje pochádzajú z pokusných polí za posledných dvadsať rokov.",
    ),
    (
        "chunk",
        "The thesis follows how long dry periods change the yields of winter wheat in southern "
        "Moravia. The data come from trial fields over the last twenty years.",
    ),
    (
        "chunk",
        "Na okraji malého města stál starý mlýn, který už dávno nemlel obilí. Místní lidé "
        "do něj chodili jen v létě, když v jeho stínu hledali chládek. Jednoho jara se do "
        "mlýna nastěhovala mladá truhlářka a začala opravovat shnilé trámy. Sousedé jí "
        "nosili staré nářadí, které léta leželo ve stodolách, a ona jim na oplátku spravovala "
        "židle a stoly. Za rok měl mlýn novou střechu a v přízemí dílnu, ze které bylo slyšet "
        "pilu od rána do večera. Děti ze školy se tam zastavovaly cestou domů a dívaly se, jak "
        "z prken vznikají police, truhly a houpací koně. Truhlářka jim dovolila zatloukat "
        "hřebíky do odřezků a z nejlepších kousků pak skládala obrázky na zeď. Na podzim se "
        "řeka rozvodnila a voda zaplavila louky až k cestě. Mlýn stál na kamenné podezdívce, "
        "takže dílna zůstala suchá, ale most přes náhon se zřítil. Truhlářka vzala nejsilnější "
        "fošny, které měla, a s pomocí sousedů postavila za týden nový most. Starosta jí za to "
        "slíbil, že město zaplatí opravu kola, které se točilo naposledy před válkou. V zimě "
        "přijeli dva kováři z vedlejší vesnice a vykovali nové osy a obruče. Kolo se roztočilo "
        "na jaře, právě když na stráních kvetly třešně, a celé město se přišlo podívat. Od té "
        "doby mlýn znovu mele, i když jen pro radost a pro pár pekařů z okolí. Truhlářka "
        "v přízemí dál vyrábí nábytek a v patře zařídila malé muzeum starých řemesel. "
        "Návštěvníci si tam mohou vyzkoušet ruční mlýnek, soustruh na šlapání i kolovrat, na "
        "kterém babička jednoho z kovářů předla vlnu. Každou sobotu se v dílně koná kurz pro "
        "začátečníky, kteří si z dubového dřeva vyrobí prkénko nebo ptačí budku. Muzeum nemá "
        "vstupné, jen kasičku u dveří, do které lidé hází drobné na údržbu kola. Z peněz se "
        "loni opravila stará sýpka za mlýnem, kde teď bydlí sovy a netopýři. Ornitologové "
        "z univerzity tam každý měsíc počítají mláďata a zapisují, kolik myší sovy uloví. "
        "Podle jejich záznamů se počet sov za tři roky zdvojnásobil a v okolních polích "
        "ubylo škod na úrodě. Zemědělci proto začali na mezích nechávat staré stromy a "
        "pověsili na ně další budky, které jim truhlářka vyrobila za symbolickou cenu. Na "
        "konci léta se u mlýna slaví dožínky s muzikou, koláči a soutěží v přetahování lanem. "
        "Vítězné družstvo dostane pytel mouky semleté ještě ten den, a poražení musí uklidit "
        "louku. Večer se na hrázi náhonu rozsvítí lampiony a starší lidé vyprávějí, jak to "
        "v mlýně vypadalo, když byli malí. Někteří si pamatují mlynáře, který prý uměl "
        "předpovědět počasí podle toho, jak zněla voda pod kolem. Jiní tvrdí, že to byla jen "
        "pověra a že mlynář prostě poslouchal rozhlas. Pravdu už nikdo nezjistí, ale děti "
        "každý rok v létě sedí u náhonu a zkoušejí, jestli voda zní jinak před bouřkou.",
    ),
)


def compute_reference_outputs(
    provider: EmbeddingProvider, texts: Sequence[tuple[TextKind, str]] = REFERENCE_TEXTS
) -> ReferenceOutputs:
    """Return the vectors that `provider` gives to `texts`, rounded for storage.

    Each text is embedded as a query or as a chunk, as its `TextKind` says.
    """
    vectors = _embed(provider, [kind for kind, _ in texts], [text for _, text in texts])
    return ReferenceOutputs(
        outputs=tuple(
            ReferenceOutput(
                kind=kind,
                text=text,
                vector=tuple(round(float(value), _DECIMALS) for value in vector),
            )
            for (kind, text), vector in zip(texts, vectors, strict=True)
        )
    )


def check_reference_outputs(
    provider: EmbeddingProvider, expected: ReferenceOutputs, source: str
) -> None:
    """Raise `ConfigurationError` when `provider` no longer gives the vectors in `expected`.

    A vector differs when its cosine with the stored one is below `SAME`.

    Raises:
        ConfigurationError: The dimensions differ, or a vector differs. The message starts
            with `source`, and for vectors it names their positions and cosines.
    """
    outputs = expected.outputs
    dimensions = {len(output.vector) for output in outputs}
    if dimensions != {provider.dimension}:
        found = ", ".join(str(dimension) for dimension in sorted(dimensions))
        raise ConfigurationError(
            f"{source}: reference vectors of dimension {found}, "
            f"the encoder gives {provider.dimension}"
        )
    actual = _embed(provider, [o.kind for o in outputs], [o.text for o in outputs])
    stored = np.array([output.vector for output in outputs], dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosines = np.sum(_normalized(actual) * _normalized(stored), axis=1)
    # Only positions and numbers go into the message, so it stays short in a log. A zero or
    # NaN vector gives a NaN cosine, which no comparison with SAME passes.
    if differing := [
        f"{position} ({outputs[position].kind}) has {cosines[position]:.4f}"
        for position in np.flatnonzero(~(cosines >= SAME)).tolist()
    ]:
        raise ConfigurationError(
            f"{source}: the encoder no longer gives its reference outputs, cosine at least "
            f"{SAME} needed: output {', '.join(differing)}"
        )


def _embed(provider: EmbeddingProvider, kinds: Sequence[TextKind], texts: Sequence[str]) -> Vectors:
    vectors = np.zeros((len(texts), provider.dimension), dtype=np.float32)
    # One text per call, so that a batch does not pad the short texts to the long one, which
    # on the CPU takes several times longer.
    for row, (kind, text) in enumerate(zip(kinds, texts, strict=True)):
        embed = provider.embed_queries if kind == "query" else provider.embed_chunks
        vectors[row] = embed([text])[0]
    return vectors


def _normalized(vectors: Vectors) -> Vectors:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
