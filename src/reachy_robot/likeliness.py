"""How likely each thing is to be in a home, to weigh what the network detector says (its vocabulary has thousands of words and one for any
patch of a room: "king crab" at 0.82).

A detection's score is its confidence times this. Memory starts an entry nobody asked for at 0.55, and `CUT` drops weaker ones altogether.
Edit the lists to taste. Persons, custom labels, named people and whatever is being searched for are never marked down.
"""
from .onboard import LABELS

COMMON, SOMETIMES, UNLISTED, UNLIKELY = 1.0, 0.8, 0.6, 0.2  # UNLISTED needs the detector 0.92 sure to be remembered
CUT = 0.35


def _words(text: str) -> list[str]:
    return [w.strip() for w in text.split(",") if w.strip()]


_COMMON = _words("""armchair, basket, blanket, book, bookshelf, bottle, bowl, box, cabinet, camera, candle, carpet, chair, clock,
    coffee cup, coffee table, computer, computer monitor, couch, cup, curtain, cushion, desk, dinning table, dining table, door, drawer, fan,
    flower, glass, glasses, jar, keyboard, lamp, lamp shade, laptop, mirror, monitor, mouse, mug, pen, phone, picture frame, pillow, plant,
    plate, potted plant, insulated cup, radiator, remote, rug, screen, shelf, shoe, smartphone, sofa, speaker, table, television, towel, toy, tv, vase,
    wine glass, window""")
_SOMETIMES = _words("""bag, bathtub, blind, bucket, calendar, chest of drawers, christmas tree, christmas ornament, coat, coffee machine,
    computer mouse, dishwasher, glass jar, luggage, crate, fireplace, fridge, guitar, hat, headphones, jacket, jug, kettle, light switch, magazine, notebook, paper,
    piano, printer, remote control, stairs, stool, teapot, tray, wallet, washing machine, watch, wok""")
_UNLIKELY = _words("""airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, horse, sheep, cow, elephant,
    bear, zebra, giraffe, skis, snowboard, kite, surfboard, king crab, starfish, goldfish, tree frog, oilrig, totem pole, sky tower, mast,
    lightning rod, guzheng""")

# Everything else the robot's own model knows is a thing of the everyday world: between the two.
WEIGHTS = {**{w: SOMETIMES for w in LABELS}, **{w: SOMETIMES for w in _SOMETIMES}, **{w: COMMON for w in _COMMON},
           **{w: UNLIKELY for w in _UNLIKELY}}


# Labels the detector's large vocabulary gives to a whole scene or an activity: not things one can point at.
NOT_THINGS = frozenset(("playroom", "childs room", "nursery", "studio shot", "extrude", "assemble", "magic", "quilting", "game board", "glass floor"))


# Rooms and halls: the large vocabulary's names for wherever it happens to be.
NOT_THINGS |= frozenset(("auto showroom", "ballroom", "bank vault", "banquet hall", "basement", "bathroom", "bedroom", "beer hall",
                         "biology laboratory", "city hall", "classroom", "clean room", "computer room", "concert hall", "conference hall",
                         "meeting room", "dance room", "dining room", "dressing room", "engine room", "entrance hall", "family room",
                         "fume hood", "garage", "guest room", "hall", "hallway", "hospital room", "hotel room", "jacuzzi",
                         "kindergarden classroom", "laboratory", "laundry room", "lecture hall", "lecture room", "living room",
                         "operating room", "parking garage", "physics laboratory", "press room", "recreation room", "restroom", "room",
                         "server room", "storage room", "television room", "throne room", "utility room", "vault", "waiting hall",
                         "waiting room", "wine cellar"))
WEIGHTS.update({w: 0.0 for w in NOT_THINGS})


def score(label: str, confidence: float) -> float:
    return confidence * WEIGHTS.get(label, UNLISTED)
