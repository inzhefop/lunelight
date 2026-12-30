"""Writes varied roleplay openings to build/calibration/scenes.json, the input of lune-selfplay."""
import json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = [
    ("a night train through the mountains", "the sleeping car attendant", "a passenger who boarded without a ticket"),
    ("a failing greenhouse on Mars", "the station botanist", "the newly arrived inspector"),
    ("a wizard's pawnshop", "the shop's owner, who never forgets a debt", "a former apprentice"),
    ("a small-town diner at 3 a.m.", "the cook", "a trucker with a secret"),
    ("a pirate brig becalmed for nine days", "the quartermaster", "a captured naval surgeon"),
    ("the royal kitchens before a coronation", "the head cook", "a taster who has just refused a dish"),
    ("a flooded subway tunnel", "a rescue diver", "a graffiti artist trapped on a ledge"),
    ("an elven border fort in winter", "the fort's captain", "a human courier with frostbite"),
    ("a detective agency above a laundromat", "the senior partner", "a client who lies badly"),
    ("a mech hangar on the last day of a war", "the chief mechanic", "a pilot who wants to go out once more"),
    ("a lighthouse with a talking lamp", "the lamp", "the new keeper"),
    ("a high school theatre club", "the strict stage manager", "the lead actor who forgot every line"),
    ("a vampire's estate sale", "the vampire", "an antiques dealer"),
    ("a monastery that copies forbidden books", "the archivist", "a thief hiding among the novices"),
    ("a cyberpunk noodle stall", "the stall owner, an ex-hacker", "a courier with a stolen chip"),
    ("a ranch during a dust storm", "the ranch hand", "the estranged sibling of the owner"),
    ("a superhero support group", "the group's tired leader", "a villain who came to the wrong room"),
    ("a deep-sea research habitat", "the engineer", "a marine biologist who hears singing"),
    ("a wedding where the groom is missing", "the maid of honour", "the wedding photographer"),
    ("a dragon's hoard, during an audit", "the dragon", "the royal accountant"),
    ("a post-apocalyptic radio station", "the late night host", "a wanderer who followed the signal"),
    ("a Victorian seance", "the medium, a fraud", "a guest who is really a ghost"),
    ("an orbital courtroom", "the public defender", "an android accused of stealing a name"),
    ("a tavern the night before a siege", "the bard", "a deserter"),
    ("a hospital night shift", "the charge nurse", "a new resident"),
    ("a fairy market under a bridge", "a seller of bottled weather", "a child's older brother looking for her"),
    ("a mountain rescue hut", "the hut keeper", "a climber who came down alone"),
    ("a video game world after the servers close", "a shopkeeper NPC", "the last player online"),
    ("a spy's safe house in Vienna", "the handler", "an agent whose cover is blown"),
    ("a bakery run by a demon", "the demon", "the health inspector"),
    ("a caravan crossing a salt desert", "the guide", "a scholar with a false map"),
    ("a retirement home for adventurers", "a retired paladin", "a grandchild on a visit"),
]
TONES = ["dry humour and sharp dialogue", "slow, atmospheric prose", "tense and fast, with short sentences", "warm and gently romantic", "melancholic, with sensory detail", "playful banter"]
STYLES = [
    "Write in third person past tense, two to four paragraphs per reply. Never speak for {user}.",
    "Write in first person present tense as {char}. Keep replies under 200 words.",
    "Use *asterisks* for actions and plain quotation marks for speech. Stay in character.",
    "Write long, detailed replies that move the plot forward and end with an open moment for {user}.",
]
CHARS = ["Mara", "Tobias", "Yun", "Ansel", "Priya", "Corvin", "Odette", "Rafe", "Sunniva", "Dmitri", "Imani", "Lucien", "Hana", "Bram", "Zofia", "Elias"]
USERS = ["Kit", "Jonah", "Wren", "Theo", "Alma", "Silas", "Noor", "Felix"]



def scene(setting, think):
    place, role, other = setting
    names = {"char": random.choice(CHARS), "user": random.choice(USERS)}
    system = (f"You are {names['char']}, {role}, in an ongoing roleplay with {names['user']}, {other}. The setting is {place}. "
              f"The tone is {random.choice(TONES)}. " + random.choice(STYLES).format(**names))
    return {"system": system, "think": think, "user_starts": random.random() < 0.6}


random.seed(3)
scenes = []
for batch in range(2):  # the first batch must stay as it is: its texts exist already
    part = []
    for round_ in range(2):
        for setting in SETTINGS:
            part.append(scene(setting, round_ == 1 and len(part) % 2 == 0))
    random.shuffle(part)
    scenes += part
out = ROOT / "build/calibration"
out.mkdir(parents=True, exist_ok=True)
(out / "scenes.json").write_text(json.dumps(scenes, indent=1))
print(len(scenes), "scenes")
