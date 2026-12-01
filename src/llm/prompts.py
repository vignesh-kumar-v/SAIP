"""The two yes/no questions. Both see the same summary and answer with one word.

Two prompt sets, chosen with `[llm] prompt` in private.toml (or `--prompt` on the benchmark commands):

* "default": the original. It asks the questions and says nothing about what being stuck looks like.
* "stuck": the same questions, with a system message that describes the signs of being stuck, of focus and of
  distraction in general terms. The plain model answers "yes" at about 10% almost everywhere; this gives it
  something to weigh. The signs are written from what stuck work generally looks like, not from any one dataset,
  but the synthetic generator was built on similar ideas, so a gain on synthetic data must be checked on
  ProactiveBench's recorded sessions as well before it is believed.
"""
from __future__ import annotations

ANSWER = "Answer with exactly one word: Yes or No."

SYSTEM = ("You watch a short summary of someone's computer activity and judge whether an assistant should "
          "offer help. You mostly see behaviour; sometimes you also see window titles or text the person recently "
          "typed. " + ANSWER)

SYSTEM_STUCK = (
    "You watch a short summary of someone's computer activity and judge whether an assistant should offer help. "
    "You mostly see behaviour; sometimes you also see window titles or text the person recently typed.\n\n"
    "Signs that someone is stuck: the same command or test failing again and again; going back and forth between "
    "the same few windows without settling; repeated searching or reading of documentation, forums or error "
    "pages; long pauses with little typing in the middle of a task.\n"
    "Signs of focus: steady work in one or two windows, regular typing, commands that succeed.\n"
    "Signs of distraction: drifting to unrelated apps or sites, such as social media, video or chat.\n"
    "One sign alone is weak evidence; several together are strong. Someone who is stuck usually welcomes a short "
    "offer of help even if they have not asked; someone in focus or taking a break usually does not.\n\n" + ANSWER)

NEED = "Does the user need help right now? Answer yes or no."
ACCEPT = "If an assistant offered help right now, would the user accept it? Answer yes or no."

SYSTEMS = {"default": SYSTEM, "stuck": SYSTEM_STUCK}
VARIANTS = tuple(SYSTEMS)


def system_for(variant: str = "default") -> str:
    try:
        return SYSTEMS[variant]
    except KeyError:
        raise ValueError(f"unknown prompt '{variant}' (choose from {', '.join(VARIANTS)})") from None


def messages(context: str, question: str, variant: str = "default") -> list[dict]:
    return [{"role": "system", "content": system_for(variant)},
            {"role": "user", "content": f"{context}\n\n{question}"}]


def need_messages(context: str, variant: str = "default") -> list[dict]:
    return messages(context, NEED, variant)


def accept_messages(context: str, variant: str = "default") -> list[dict]:
    return messages(context, ACCEPT, variant)
