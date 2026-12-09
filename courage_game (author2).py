"""
Courage game: pygame window + modern OpenGL (3.3 core) renderer.

    W      walk forward
    S      walk toward the camera
    R      run (hold; alone it runs away from the camera, or combine with W / S / A / D)
    R / L  next to the bed: slide the pillows a bit right / back left
    Mouse  orbit the camera around Courage
    A / D  turn him left / right (also Left / Right arrows)
    O      open the door you are standing next to   (press the "O" button on its knob)
    C      close it again                           (press the "C" button on its knob)
    J      jump
    H      sit scared (hold)
    M      (hold) pretend to make a sound, if you have no microphone
    C      next to the computer (attic): open ChatGPT.  Click the red X (or Esc) to leave it
    Eustace sits in his red armchair and Muriel in her rocking chair (living room).
           Walk close to Eustace and he shouts "Stupid dog!"
    Y / N  after the werewolf catches you:  replay / quit
    Esc    quit

Install:   pip install pygame PyOpenGL numpy
Run:       python courage_game.py                (loads courage_walk.glb next to this file)
           python courage_game.py path/to/other.glb

The GLB must contain the two animations exported from Blender: "CourageWalk" and "CourageRun".
"""
import heapq
import io
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request

# ---- PAUSE: the game clock stops while the pause menu is open (so every timer, the night, the fight, the subtitles ... wait for you) ----
_REAL_PERF = time.perf_counter
_PAUSE = {"t0": None, "total": 0.0}          # t0 = when the pause started (None = not paused), total = seconds spent paused so far


def _game_perf_counter():
    _now = _PAUSE["t0"] if _PAUSE["t0"] is not None else _REAL_PERF()
    return _now - _PAUSE["total"]


time.perf_counter = _game_perf_counter

import numpy as np

# ===================== SETTINGS =====================
MODEL_PATH      = "Untitled.glb"
WINDOW_SIZE     = (1100, 700)
CHAR_HEIGHT     = 0.34    # Courage's height (was 0.60, then 0.42, now smaller); auto-scaled from the model
WALK_SPEED      = 0.40    # world units / second   (raise/lower if his feet slide)
RUN_SPEED       = 0.95
MODEL_YAW_DEG   = 0.0     # if he walks sideways/backwards: try 90, 180 or 270
MOUSE_SENS      = 0.0045
MOUSE_MAX_STEP  = 400     # max mouse pixels used per frame (only stops crazy spikes; 60 made fast turns feel stuck when the frame rate dipped)
DESERT          = True    # a desert with cacti, rocks, dead trees, a dirt road and a junkyard around the farmhouse (built in code, no models)
GROUND_HOLE     = (-5.5, 5.5, -6.0, 5.5)   # world x0, x1, z0, z1: the big ground plane is cut away here (over the farmhouse + its basement). Floor still floating? make it bigger. Blue gap at the edge? make it smaller
DESERT_SEED     = 11      # change this number for a different desert
DESERT_DENSITY  = 1.0     # 0.5 = emptier, 2.0 = fuller
DESERT_JUNKYARD = True    # the junkyard corner (wrecked cars, barrels, tires, crates) behind the house
FIRST_PERSON    = True    # True = we are Courage's eyes (first person); third person only for the finale dance. False = the old third-person camera
FP_EYE_K        = 0.88    # first person: eye height = this x Courage's height
FP_FOV_DEG      = 78      # first person: field of view (the old third-person view was 60)
FP_BLEND_SEC    = 0.8     # how long the camera takes to fly out into third person when the dance starts
FP_PITCH_LIMIT  = 1.25    # first person: how far you can look up / down (radians; 1.57 = straight up / down)
PITCH_MIN       = -1.15   # lowest camera angle  (smaller = lower)
PITCH_MAX       = 1.48    # highest camera angle (bigger = more top-down)
CAM_DISTANCE    = 16.0
CAM_HEIGHT      = 2.5
CAM_ZOOM_MIN   = 1.0
CAM_ZOOM_MAX   = 35.0
CAM_ZOOM_STEP  = 2.5
CAM_ZOOM_SMOOTH = 12.0
TURN_SPEED      = 2.2     # radians / second when turning him with A / D
CAM_START_FRONT = True    # start with the camera in front of him so you see his face (False = behind him)
BLEND_TIME      = 0.20    # seconds to blend between idle / walk / run
WALK_CLIP       = ""      # exact animation name to use for walking, e.g. "CourageWalk.001"  ("" = newest match)
RUN_CLIP        = ""      # exact animation name to use for running,  e.g. "CourageRun.001"   ("" = newest match)
COLOR_TEXTURE   = "textures/Couragecolor.png"   # Courage's color (skin/eyes/claws); "" = use only what's inside the GLB
MUSIC_PATH = "Crisis Theme.mp3"
HOUSE_PATH = "courage_the_cowardly_dog_bagge_farmhouse (1).glb"
HOUSE_SCALE = 0.72             # farmhouse and its surrounding environment scale
HOUSE_DOOR_HALF_WIDTH = 0.56  # clear opening in the front wall (world units)
COURAGE_RADIUS = 0.22
COLLISION_VOXEL = 0.08        # size of the collision grid cells (smaller = more exact, slower first load)
STEP_HEIGHT     = 0.30        # tallest step he can climb (stairs / doorsill), world units
# Doorway cut into the front wall (house units: x range, y range, z range). The model's front door is a solid
# closed door in a solid wall, so this area is hidden and made walkable.
DOOR_CUT        = ((-0.70, 0.70), (0.10, 2.30), (4.50, 5.05))
BODY_RADIUS     = 0.11        # how wide he is for wall collisions (smaller = fits doors easier)
MUSIC_VOLUME = 0.5
# ---- doors (they move ONLY with the O / C buttons) ----
DOOR_REACH      = 1.3     # how close (world units) Courage must be to a door to use its O / C buttons
DOOR_OPEN_DEG   = 95.0    # how far a door swings open
DOOR_SPEED      = 3.2     # swing speed, radians / second
DOOR_THICK      = 0.085   # thickness of the door leaf, world units
BUTTON_SIZE     = 0.20    # size of the round O / C buttons on the door, world units (raise it to see them from farther away)
# Colours copied from the doors that are already in the farmhouse model:
DOOR_LEAF_COLOR  = (0.42, 0.13, 0.01, 1.0)   # the door itself   ("madera-clara" in the model)
DOOR_FRAME_COLOR = (0.20, 0.07, 0.02, 1.0)   # the frame         ("madera")
DOOR_KNOB_COLOR  = (0.54, 0.45, 0.02, 1.0)   # the knob          ("dorado")
# Doors that open / close. x0..x1 = clear opening, z = wall centre, yh = a height inside the opening (house units),
# top = height of the underside of the frame (house units, optional). "front" = the main house door.
DOORS = [
    dict(name="Front door",           x0=-0.70, x1=0.70,  z=4.78,   yh=0.8, front=True, ytop=2.30),
    dict(name="Closed bedroom door",  x0=-3.12, x1=-2.11, z=-0.885, yh=3.5, top=4.42),   # was the permanently closed door
    dict(name="Bathroom door",        x0=1.30,  x1=2.32,  z=-0.885, yh=3.5, top=4.42),   # was the door stuck half open
    # the basement door (dining room): starts a bit open (ajar = fraction of DOOR_OPEN_DEG), O opens it, C closes it
    dict(name="Basement door",        x0=2.34,  x1=3.27,  z=0.41,   yh=0.8, top=1.95, hinge=1, sz=1, ajar=0.41),
]
# The two upstairs doors that are baked into the farmhouse model (the permanently closed one and the bathroom one).
# Their leaf + knob + lock are removed from the model (house units: x, y, z ranges) and replaced by the doors above.
BAKED_DOORS_REMOVED = [
    ((-3.14, -2.10), (2.50, 4.43), (-1.05, -0.74)),
    ((1.38, 2.34), (2.50, 4.43), (-1.51, -0.84)),
    ((2.30, 3.40), (-0.05, 1.95), (0.30, 1.12)),          # the basement door that was baked in a bit open
]
BAKED_DOOR_MATERIALS = ("madera-clara", "dorado", "negro")      # leaf, knob/rosette, keyhole (the frame stays)

# ---- bed pillows: R slides them a bit to the right, L slides them back (when Courage is next to the bed) ----
PILLOW_SHIFT    = 0.18            # how far they slide (house units)
PILLOW_SPEED    = 0.9             # slide speed (house units / second)
PILLOW_RIGHT    = (0.0, 0.0, 1.0) # which way "right" is in the house (the bed's headboard is at +x; flip to (0,0,-1) to swap)
PILLOW_REACH    = 2.5             # how close (world units) Courage must be to the bed for R / L to move the pillows
PILLOW_CENTER   = (1.75, 3.1, 2.8)   # house units
# the two pillows: (index of the house mesh piece, x range, y range, z range) of their triangles (house units)
PILLOW_BOXES = [
    (64, (1.50, 2.00), (2.95, 3.30), (1.90, 3.70)),
    (65, (1.50, 2.00), (2.95, 3.30), (1.90, 3.70)),
]

# ---- the OUTSIDE basement door: the two sloped cellar leaves at the back of the house (O opens, C closes) ----
HATCH_OPEN_DEG = 105.0     # how far the two leaves swing up and over
HATCH_SPEED    = 1.7       # swing speed, radians / second
HATCH_SPLIT_X  = 2.095     # the seam between the left and the right leaf (house units)
HATCH_AXIS     = (0.0, 0.775, 1.435)                    # the slope direction = the hinge line (house units)
HATCH_PIVOTS   = ((1.37, -0.035, -6.295), (2.81, -0.035, -6.295))    # a point on each leaf's hinge line
HATCH_FOOT     = (1.37, 2.82, -6.31, -4.85)             # footprint on the ground: x0, x1, z0, z1 (house units)
HATCH_LIP      = ((1.44, 2.73), (-6.32, -6.16), 0.02, -6.10)   # the low stone lip in front of the stairs (x, z, top y, a z just behind it) - walkable while open
HATCH_BUTTONS  = (2.095, 1.15, -4.857)                  # where the O / C buttons hang on the back wall (house units)

# ---- the cup of water on the kitchen table ----
CUP_PATH      = "water_cup.glb"
CUP_HOUSE_POS = (-0.64, 0.79, -4.15)    # centre of the kitchen table top (house units)
CUP_HEIGHT    = 0.17                    # how tall the cup is (house units)

# ---- the flashlight: lies on the basement floor. F takes it, and holding it turns its light on. The basement is dark without it ----
FLASHLIGHT_PATH        = "flashlight.glb"
FLASHLIGHT_HOUSE_POS   = None   # None = put it on the basement floor automatically. Or (x, z) in house units: stand where you want it in the game and press F9, it prints the numbers
FLASHLIGHT_LENGTH      = 0.20   # how long it is on the floor (house units)
FLASHLIGHT_HELD_LENGTH = 0.13   # how long it is in his hand (world units)
FLASHLIGHT_REACH       = 0.8    # how close (world units) he must stand to see "PRESS F"
FLASHLIGHT_FLOOR_GLOW  = 0.5    # how visible it is on the dark floor (0 = like everything else in the basement, 1 = fully lit)
BASEMENT_DARKNESS      = 1.0    # 1.0 = the basement looks like the rest of the house at night (no extra darkness). Lower = darker without the flashlight (0.10 was nearly black)
TORCH_RANGE            = 3.5    # how far the beam reaches (world units)
TORCH_CONE_DEG         = 30.0   # half-width of the beam (its edge is soft)

# ---- the computer: when you ask about the Blind it says it will search first, then it answers ----
# (BLIND_WORDS is not used any more: the Blind has no fixed answer, only the flashlight question does)
BLIND_WORDS        = ("blind", "stalker", "\u0627\u0644\u0627\u0639\u0645\u0649", "\u0627\u0644\u0623\u0639\u0645\u0649")   # any of these in your message = a question about the Blind
FLASHLIGHT_WORDS   = ("flashl", "flash l", "flash-l", "torch", "\u0643\u0634\u0627\u0641")   # ANY message with one of these gets the fixed answer ("flashl" also catches typos like flashligth / flashlite)
FLASHLIGHT_GENERAL_MAX_WORDS = 8     # (not used any more: every flashlight question gets the fixed answer, long or short)
BLIND_SEARCH_TEXT  = "Let me search first..."
BLIND_ANSWER_TEXT  = "Did you ever try the basement??"
BLIND_ANSWER_HAVE  = "You already found the flashlight. Now go find him!"   # the answer to a Blind question once you hold the flashlight
FLASH_ANSWER_HAVE  = "You already have it! F switches the light on and off."   # the answer to a flashlight question once you hold it
BLIND_SEARCH_DELAY = 0.6        # seconds until "Let me search first..." appears
BLIND_SEARCH_SEC   = 3.0        # seconds of "searching" between the two lines

# ---- the gun hidden under the (sliding) pillow: press R next to the bed and the pillow slides off it ----
GUN_FILES      = ("walther_p88_gun (1).glb", "walther_p88_gun.glb", "walther_p88_gun (2).glb")   # first one that exists is used
GUN_HOUSE_POS  = (1.735, 3.002, 2.245)   # house units: centre x, the surface it lies on (y), centre z - right under the first pillow
GUN_LENGTH     = 0.20                    # house units (muzzle to back of the grip)

# ---- NIGHT ----
NIGHT_NUMBER      = 1          # which night this is (the hiding place will change each night)
NIGHT_START_SEC   = 23.0       # night falls this many seconds after the game (and its music) starts
NIGHT_FADE_SEC    = 2.5        # how long the world takes to turn dark blue
NIGHT_TITLE_SEC   = 2.0        # "NIGHT 1" is shown big in the middle for this long ...
HIDE_BIG_SEC      = 3.0        # ... then "HIDE!" is shown big in the middle for this long
# ---- hiding place: night 1 = the bathroom (house units: x, z of points inside it, used to find the room) ----
BATHROOM_SEEDS    = ((1.85, -1.5), (1.85, -2.2), (2.5, -2.0), (1.7, -3.0))
BATHROOM_BOX      = ((0.5, 3.4), (2.4, 5.0), (-4.5, -1.1))     # fallback box (x, y, z) if the room cannot be found
# ---- microphone / sound bar ----
MIC_NOISE_FLOOR   = 0.012      # sounds quieter than this are ignored (room noise)
MIC_GAIN          = 14.0       # bigger = the bar goes up more easily when you talk
# ---- WEREWOLF (night 1) ----
WOLF_PATH          = "werewolf.glb"
WOLF_HEIGHT        = 1.05     # his height in world units (Courage is 0.42; the upstairs doors are 1.33 high)
WOLF_MODEL_YAW_DEG = 0.0      # if he walks sideways / backwards: try 90, 180 or 270
WOLF_WALK_SPEED    = 0.55     # his slow creeping walk (world units / second)
WOLF_RUN_SPEED     = 2.4      # when he hears or sees you (Courage runs at 0.95)
WOLF_WALK_ANIM_REF = 0.70     # ground speed at which the Walk clip plays at its normal rate (feet slide? change this)
WOLF_RUN_ANIM_REF  = 3.0      # same for the Run clip
WOLF_TURN_WALK     = 5.0      # how fast he turns (radians / second)
WOLF_TURN_RUN      = 12.0
WOLF_GRACE_SEC     = 3.0      # after he appears he can neither see nor hear for this long (so you see him arrive)
WOLF_SIGHT_RANGE   = 7.0      # how far he can see you (needs a clear line, closed doors block it)
WOLF_FOV_DEG       = 150.0    # his field of view (full angle)
WOLF_SENSE_RADIUS  = 0.9      # closer than this he notices you even if you are beside / behind him (needs a clear line)
WOLF_HEAR_LEVEL    = 0.30     # sound-bar level (0..1) that he hears ...
WOLF_HEAR_TIME     = 0.12     # ... when it stays above that level for this many seconds
WOLF_LOOK_SEC      = 1.8      # how long he stops to look at the bathroom door / the end of the hallway
WOLF_ATTACK_RANGE  = 0.55     # how close he gets before he jumps at you
WOLF_CATCH_SEC     = 0.55     # seconds after the jump starts until it is "YOU LOST"
WOLF_NIGHT_K       = 0.55     # 1 = as dark as the house at night; lower = easier to see him (his eyes always glow)
# ---- the final chase (after you talked to ChatGPT and ran outside) ----
WOLF_CHASE_SPEED     = 0.80   # his speed in the chase. Courage RUNS at 0.95, so he never catches you while you hold R
WOLF_CHASE_ANIM_RATE = 0.90   # how fast his Run clip plays during the chase (1.0 = normal)
CHASE_SEC            = 23.0   # seconds of running around outside until the sun rises and he dies
CHASE_EXIT_Z         = 5.4    # house units: Courage counts as "outside" once he is this far past the front door (z)
SUNRISE_SEC          = 5.0    # how long the sky takes to turn from night to day
# ---- HOUSE LIGHTS (night): at the computer type "open the house lights" -> the inside of the house lights up (the yard stays dark) ----
WOLF_DIES_BY_SUN     = False  # False: the sun no longer kills the werewolf - only the house lights do. True = the old 23 s chase timer again
HOUSE_LIGHT_FADE_SEC = 1.0    # how fast the lights come on
LIGHT_KILL_DELAY_SEC = 1.6    # the werewolf dies this long after the lights come on
SUNRISE_DOWN_FRAC    = 0.2    # after the werewolf dies, the sun rises the moment Courage is back down on the first (ground) floor: this is how far up the stairs still counts (0 = exactly on the floor, 1 = the upstairs hallway)
# ---- night 2: after the sun rises (night 1 is switched off) and the song has finished, the song starts again;
#      its first NIGHT_START_SEC seconds are daytime exactly like at the start, then "NIGHT 2" appears and this bell rings ----
BELL_PATH          = "door-bell-sound-effect.mp3"
BELL_VOLUME        = 1.0

# ---- NIGHT 2: THE DEEP LURKER JUMPSCARE ----
# "NIGHT 2" appears -> "OPEN THE DOOR!" -> the moment you press O at the front door, the Deep Lurker sprints in from the
# yard, straight through the doorway, the walls, the furniture and YOU (no collisions at all), and stops in the kitchen.
# From there he is FRIENDLY (see the next block): he takes the cup of water, sits on the left chair and keeps drinking - the morning rises when the song ends and he stays.
LURKER_PATH          = "deep-lurker.glb"
LURKER_DOOR          = "Front door"            # pressing O at this door starts the jumpscare (night 2 only)
LURKER_HEIGHT        = 0.95                    # his height in world units (the werewolf is 1.05)
LURKER_MODEL_YAW_DEG = 0.0                     # if he runs sideways / backwards: try 90, 180 or 270
LURKER_START_HOUSE   = (0.0, 0.049, 5.4)       # house units (x, y, z): where he starts = right outside the front door, in front of it
LURKER_KITCHEN_HOUSE = (-0.64, 0.049, -3.3)    # house units: where he stands and waits (in front of the kitchen table)
LURKER_RUN_SEC       = 1.2                     # how long the whole sprint takes (smaller = faster)
NIGHT2_AFTER_MURIEL_SEC = 5.0                  # morning 2: night 2 comes this many seconds after you talk to Muriel (T)
MORNING3_AFTER_SIP_SEC  = 5.0                  # night 2: the morning (and the basement task) comes this many seconds after the Lurker has taken his first sip
LURKER_DELAY_SEC     = 5.0                     # wait 5 seconds after the front door opens before he starts
LURKER_RUN_ANIM_REF  = 3.0                     # ground speed at which his Run clip plays at normal rate (legs too fast? raise it)
LURKER_COLOR         = None                    # None = his own colors (painted into the model). Or force a color for his body + fins, e.g. (1.0, 0.12, 0.12) red
LURKER_LURE_COLOR    = (0.2, 0.9, 0.6)         # the glowing lure on his head: the glow color that is stored in his model (None = black)
LURKER_NIGHT_K       = 0.55                    # 1 = as dark as the house at night; lower = easier to see him
LURKER_SHAKE         = 0.02                    # how hard the screen shakes while he sprints (0 = no shaking)
LURKER_FLASH         = False                   # True = white flash when he goes through you (off)
LURKER_SCARE_VOLUME  = 1.0                     # volume of the jumpscare sound
LURKER_SCARE_FILE    = "granny_bed_jumpscare_sound_effectmp3converter.mp3"   # plays when the Lurker starts moving after the 5-second wait (if missing, the game makes its own sting)

# ---- NIGHT 3: THE BLIND ----
# night 3 comes 23 s after night 2's song starts again (same song, no new music); 23 s later "NIGHT 3" appears, then the knock-knock. The front door will not
# open ("GO GET THE KEY FROM UP") until you take the gun (G, next to the bed after sliding the pillow with R).
# Then open the door: the Blind stands outside; aim the gun at him (he backs off slowly), click = shot, he dies.
BLIND_PATH           = "blind-stalker.glb"
KNOCK_PATH           = "door-knock-sound-audiotrimmer.mp3"
SHOT_PATH            = "awp-shoot-sound-effect-cs_go.mp3"
HUS_PATH             = "HUS.mp3"                # the final song: starts the moment the Blind dies (and is the only music then)
FINALE_DANCE_IN_PLACE = True                   # True: after the Blind dies Courage dances RIGHT WHERE HE STANDS (no black screen, no walking out). False: the old walk-out to the yard
FINALE_WALK_DELAY    = 2.5                     # after the Blind dies, Courage waits this long, then walks outside by himself
FINALE_SPOT_HOUSE    = (0.0, 9.0)              # house units (x, z): where he dances, out in front of the house
MURIEL_TALK_REACH   = 1.2                     # morning 2: how close to Muriel you must stand to press T (world units)
SUB_FONT_SIZE        = 64                      # Courage's subtitles: white text only (no box), this big ...
SUB_WRAP_CHARS       = 38                      # ... wrapped after this many characters ...
SUB_LINE_HEIGHT      = 58                      # ... this many pixels between two lines ...
SUB_BOTTOM_MARGIN    = 48                      # ... and the last line sits this far above the bottom of the screen
SUB_MIN_SEC          = 3.5                     # a subtitle stays on screen at least this long (longer lines stay longer)
DANCE_MOVE_SEC       = 2.5                     # each dance move lasts this long, then the next one (spin, hop, sway, twist)
CREDITS_DELAY_SEC    = 23.0                    # the credits start this long after he starts dancing
CREDITS_SPEED        = 70.0                    # how fast the credits move up (pixels / second; smaller = slower)
CREDITS_GAP          = 95                      # space between two credit lines (pixels)
CREDITS_LINES = [                              # (text, size, colour);  ("", 0, None) = an empty gap
    ("Made by : Mariam Shafei", 84, (1.0, 0.85, 0.3)),
    ("", 0, None),
    ("Collaborators and Helpers :", 70, (0.85, 0.9, 1.0)),
    ("Claude", 64, (1.0, 1.0, 1.0)),
    ("ChatGPT", 64, (1.0, 1.0, 1.0)),
    ("Gemini", 64, (1.0, 1.0, 1.0)),
    ("Grok", 64, (1.0, 1.0, 1.0)),
    ("", 0, None),
    ("Computer Graphics", 70, (0.85, 0.9, 1.0)),
    ("", 0, None),
    ("Gamers : {NAME}", 70, (0.85, 0.9, 1.0)),            # {NAME} = the name the player typed at the start
    ("", 0, None),
    ("The End", 120, (1.0, 0.15, 0.1)),
    ("You got the Good Ending!!!", 84, (0.2, 1.0, 0.35)),
]
KNOCK_VOLUME         = 1.0
SHOT_VOLUME          = 1.0
KNOCK_DELAY_SEC      = 2.5                     # the knock-knock comes this long after "NIGHT 3" appears
KEY_MSG_SEC          = 3.0                     # how long "GO GET THE KEY FROM UP" stays on screen
BLIND_HEIGHT         = 1.05                    # his height in world units
BLIND_MODEL_YAW_DEG  = 0.0                     # if he faces sideways / backwards: try 90, 180 or 270
BLIND_NIGHT_K        = 0.55                    # 1 = as dark as the house at night; lower = easier to see him
BLIND_BRIGHT         = 1.0                     # his overall brightness (1 = his own colours; 1.3 = lighter, 0.8 = darker)
BLIND_SKIN_TINT      = None                    # None = his own skin colour; or force a tint for his skin, e.g. (0.55, 0.62, 0.7)
BLIND_START_HOUSE    = (0.0, 0.049, 5.6)       # house units (x, y, z): where he stands, outside the front door
BLIND_BACK_SPEED     = 0.35                    # how fast he backs away while you aim at him (world units / second)
BLIND_BACK_MAX       = 4.0                     # the furthest he backs away (world units)
BLIND_BACK_ANIM_RATE = 0.6                     # speed of his walk clip while he backs off
BLIND_AIM_RANGE      = 4.0                     # you must be this close (world units) to aim at him
BLIND_AIM_DEG        = 35.0                    # ... and he must be inside this cone in front of you
GUN_HELD_LENGTH      = 0.16                    # the gun in Courage's hands (world units, muzzle to grip)
GUN_HELD_FWD         = 0.10                    # how far in front of Courage it is held
GUN_HELD_UP          = 0.17                    # how high above his feet
GUN_HAND_NODE        = "Larm3"                 # the bone of Courage's hand that holds the GUN: his LEFT hand (if it looks like the wrong side on screen, swap the two names)
FLASHLIGHT_HAND_NODE = "Rarm3"                 # the bone of the hand that holds the FLASHLIGHT: his RIGHT hand
GUN_HAND_FWD         = 0.05                    # push the gun forward of his hand (so the grip is in the hand)
GUN_HAND_UP          = 0.0                     # raise / lower it relative to his hand
GUN_HELD_YAW_DEG     = 0.0                     # if the barrel points sideways / backwards: try 90, 180 or 270
GUN_TAKE_PILLOW      = 0.6                     # the pillow must be slid this far (0..1) before G takes the gun (0 = no need)

# ---- NIGHT 3 FINALE: THE BOSS FIGHT ----
# Open the front door with the gun in your hands: the Blind SCREAMS first (his Roar animation), the hearts appear and "The Last Dance" starts.
# Then he runs at you through the whole house (upstairs, the basement, out of the outside cellar door, around the house). You have 3 hearts, he has 5.
# The house is full of FOG and you cannot see him. Shine your FLASHLIGHT (F) on his FACE: he is in PAIN and stops (running does not tire him any more).
# Shoot him (click) while he is in pain and he loses a heart, then RUN: after the shot he reels for a second and chases you again. When his last heart is gone he dies: the HUS song starts, Courage dances, the credits roll.
BOSS_SONG_PATH       = "Botsu_8__The_Last_Dance_Song_.mp3"   # plays from the moment he screams until he dies (then HUS takes over)
BOSS_SONG_VOLUME     = 0.8
# FOG: the moment you open the front door with the gun and the Blind stands there, a fog rolls in (it stays until he dies, then it fades away)
FOG_ENABLED          = True
FOG_COLOR            = (0.30, 0.34, 0.42)      # the colour of the fog (a cold grey-blue; the sky turns this colour too)
HOUSE_BOX            = (-3.8, 3.8, -3.8, 4.6)  # house units (x min, x max, z min, z max): inside this box = "inside the house" (if the Blind or the thick outside fog starts a step too early / late, change it)
FOG_START_OUTSIDE    = 0.15                    # OUTSIDE the house the fog is much thicker: clear only this close ...
FOG_END_OUTSIDE      = 1.4                     # ... and everything is gone in the fog beyond this. Only your FLASHLIGHT shows what is in it (the Blind!)
FOG_OUTSIDE_FADE_SEC = 0.6                     # how fast the fog thickens / thins when you step out / in
FOG_START            = 0.3                     # things closer than this (world units) are clear
FOG_END              = 2.8                     # things further than this disappear into the fog (smaller = thicker fog). The flashlight beam cuts through it
FOG_FADE_IN_SEC      = 2.5                     # how long the fog takes to roll in
FOG_FADE_OUT_SEC     = 2.0                     # how long it takes to clear when he dies
PLAYER_HEARTS        = 3                       # your hearts
BLIND_HEARTS         = 5                       # his hearts
BLIND_RUN_SPEED      = RUN_SPEED - 0.10        # his running speed: 1 point under your run (0.95 -> 0.85). Raise it to make him harder, lower it to make him easier
BLIND_RUN_ANIM_REF   = 0.90                    # ground speed at which his Run clip plays at normal rate (his legs too fast / slow? change this)
BLIND_WALK_ANIM_REF  = 0.40                    # same for his Walk clip (used when he is tired)
BLIND_ROAR_SOUND     = True                    # the scream sound when he roars (the same jumpscare sting as the Deep Lurker)
BLIND_ROAR_VOLUME    = 0.9
BLIND_TIRE_RUN_SEC   = 5.0                     # you must run this many seconds in a row (a bit of walking only slows the count) and he gets tired
BLIND_TIRE_BY_RUNNING = False                  # False: running does NOT tire him any more. Only the flashlight on his face stops him (True = the old running rule too)
BLIND_LIGHT_RANGE    = 3.2                     # the flashlight must be this close (world units) to hurt him ...
BLIND_LIGHT_CONE_DEG = 20.0                    # ... and point this close (degrees) to his face / upper body
BLIND_LIGHT_HEAD     = 0.75                    # how high on him the light must hit (0.75 = face / neck; fraction of his height)
BLIND_PROWL_ENABLED = True                     # True: you are inside and the front door is SHUT -> he cannot get in: he walks around the house, looking for a way in
BLIND_PROWL_SPEED    = BLIND_RUN_SPEED         # how fast he RUNS around the house while he cannot get in
BLIND_PROWL_LOOP     = ((0.0, 6.6), (5.6, 6.6), (5.6, -5.2), (-5.6, -5.2), (-5.6, 6.6))   # house units (x, z): the way he walks around the house (outside the walls)
BLIND_PAIN_SOUND     = True                    # he screams (the same scream as at the door) the moment the light hits his face; his Roar animation plays while he is in pain
BLIND_PAIN_COOLDOWN   = 5.0                     # seconds before he can scream in pain again (no more scream spam / lag)
BLIND_PAUSE_AT_COMPUTER = True                 # True: the Blind waits while you are chatting at the computer (so he can not hurt you there or get lost)
BLIND_LOST_DIST      = 18.0                    # if he is further away than this ...
BLIND_LOST_SEC       = 5.0                     # ... for this long (or stands stuck this long), he is never lost: he comes back onto your footsteps
# THE RULES: all ways in shut (front door + outside cellar door) and he is OUTSIDE -> he runs around the house. You open a way and go out / he sees you -> he chases you
# WHEREVER you go (upstairs, downstairs, the basement). Once he is INSIDE the house he never gives up. If he is on another floor than you, he is put on your footsteps:
BLIND_FLOOR_GAP      = 1.0                     # he counts as "on another floor" when he is this much higher / lower than you (world units) ...
BLIND_FLOOR_SEC      = 1.5                     # ... for this long: then he is put on your footsteps a few steps behind you (same floor)
BLIND_FLOOR_RETURN   = 1.8                     # ... this far behind you
BLIND_DEBUG          = False                   # True: prints the Blind's state once a second in the console
BLIND_LOST_RETURN_DIST = 5.0                   # ... this far behind you
BLIND_LIGHT_HOLD_SEC = 0.4                     # keep the light on his face this long and he is in pain
BLIND_TIRE_DECAY     = 1.5                     # while you do NOT run, the "tired" counter falls this fast (1 = same speed as it rises)
BLIND_TIRED_SEC      = 4.0                     # how long he stays tired (your window to shoot him)
BLIND_TIRED_STOP_SEC = 0.9                     # when he gets tired he first stands still this long ...
BLIND_TIRED_SPEED    = 0.16                    # ... then creeps at this speed
BLIND_STAGGER_SEC    = 1.0                     # after a hit he reels for this long, then runs again
BLIND_HIT_ONLY_WHEN_TIRED = True               # True: shots only hurt him while he is tired. False: any shot that hits him takes a heart
BLIND_ATTACK_RANGE   = 0.60                    # how close he gets before he swings at you
BLIND_CLAW_T         = 0.45                    # seconds into his Attack clip when the claw lands (run away before that and he misses)
BLIND_CLAW_REACH     = 0.95                    # the claw reaches this far
BLIND_ATTACK_SEC     = 1.2                     # length of his attack (he stands still during it)
BLIND_HURT_COOLDOWN  = 2.0                     # after he hurts you, you cannot be hurt again for this long
BLIND_SIGHT_RANGE    = 12.0                    # closer than this (and a clear line) he runs straight at you, otherwise he follows your footsteps
BLIND_FIGHT_RANGE    = 14.0                    # how far you can hit him with the gun
BLIND_FIGHT_AIM_DEG  = 25.0                    # he must be inside this cone in front of you (the red cross turns on)
SHOT_COOLDOWN        = 0.45                    # seconds between two shots
SHOT_BUFFER_SEC      = 0.30                    # a click a moment BEFORE the gun is ready is remembered and fires the instant it is ready (so clicks are never lost)
HEART_SIZE           = 46                      # hearts on the screen (pixels)

# ---- MORNING 2: THE BACKROOMS ----
# After the sun rises at the end of night 2, "GO TO THE BASEMENT" shows at the top. The moment Courage goes down (stairs inside, or the outside
# cellar door) he is teleported into the Backrooms (its own song). The first lines are subtitled, then he walks and searches for about a minute.
# Then the floor disappears, he falls and stands in the dark, a HUGE Deep Lurker crawls at him (same jumpscare sound as night 2), he falls again
# and is back in the basement exactly where he left it - and night 3 begins.
BACKROOMS_PATH         = "backrooms_vr (1).glb"
BACKROOMS_SONG         = "backrooms-song.mp3"
BACKROOMS_SONG_VOLUME  = 0.8
BACKROOMS_SCALE        = 0.55                  # the model is life-size (ceiling 2.6); Courage is tiny, so it is shrunk (smaller = tighter halls)
BACKROOMS_OFFSET       = (500.0, 0.0, 0.0)     # world position of the model - far away from the farmhouse so nothing mixes
BACKROOMS_SPAWN_MODEL  = (-0.03, 3.08)         # model units (x, z) where he lands (east end of the big hall; he looks west)
BACKROOMS_BRIGHT       = 1.5                   # overall brightness of the Backrooms (1 = the model's own colours)
BACKROOMS_CAM_DISTANCE = 3.5                   # camera distance inside the Backrooms (mouse wheel still zooms)
BASEMENT_DEPTH_Y       = 0.75                  # world height: once his floor is lower than this he has gone down into the basement
BACKROOMS_LINE_1       = "How do I get out? Oh no, oh buddy... is this really the right game? Am I understanding this right?"
BACKROOMS_LINE_2       = "There's no way, brother. There's no freaking way you brought me to the Backrooms. Oh dear."
BACKROOMS_LINE_DELAY   = 1.0                   # the first line comes this long after he lands
BACKROOMS_FALL_AFTER   = 45.0                  # seconds after he lands until the floor disappears (the two lines take ~15 s, then ~30 s of searching)
BACKROOMS_FALL_SEC     = 2.0                   # how long the first fall lasts (the screen fades to black while he falls)
GIANT_APPEAR_DELAY     = 1.6                   # in the dark: the huge Lurker appears this long after the screen is back
GIANT_SCALE            = 3.2                   # how much bigger than the normal Deep Lurker he is
GIANT_START_DIST       = 2.8                   # how far in front of Courage he starts (world units)
GIANT_SPEED            = 0.9                   # his crawling speed (world units / second)
GIANT_ANIM_RATE        = 0.75                  # playback speed of his walk clip while he crawls
GIANT_CATCH_DIST       = 0.9                   # when he is this close the second fall begins
GIANT_CRAWL_CLIP       = "run"                 # the Lurker clip used for the crawl ("run" = low, stretched out; try "walk" or "attack")
GIANT_SHAKE            = 0.03                  # screen shake while he crawls (0 = none)
BACKROOMS_BLACK_SEC    = 1.3                   # black screen before he is back in the basement

# ---- THE DARK + THE LURKER JUMPSCARE (after the FIRST fall in the Backrooms) ----
# After the floor disappears: no scream, no sound, everything goes black and you see through Courage's own eyes (first person).
# The camera is locked, looking the way the Lurker will come from. Then the Lurker is suddenly right on your face and the scare sound hits.
JUMPSCARE_POSE         = "die"                 # "die"   = the last part of his Die clip: he is already lying dead on the ground, and he jumpscares you in that pose
                                               # "crawl" = he is already crawling (Run clip, no standing / idle first) when he appears
JUMPSCARE_DIE_T        = 1.9                   # which moment of the Die clip is the pose he lies in (clip is 2.2 s; he is on the ground from ~1.6 on)
JUMPSCARE_SCALE_DIE    = 3.2                   # his size in the "die" pose (3.2 = his face lands exactly at Courage's eye height)
JUMPSCARE_SCALE_CRAWL  = 0.45                  # his size in the "crawl" pose (0.45 = his head is at Courage's eye height)
JUMPSCARE_CRAWL_RATE   = 1.5                   # playback speed of the crawl clip
JUMPSCARE_FACE_GAP     = 0.15                  # how close the front of him ends up to your eyes (smaller = more in your face; the near plane is 0.05)
JUMPSCARE_START_GAP    = 1.6                   # he appears this much further away than the end spot, then lunges onto your face
JUMPSCARE_LUNGE_SEC    = 0.08                # how fast the lunge is (smaller = faster)
JUMPSCARE_HOLD_SEC     = 1.1                   # how long he stays on your face before Courage falls again
JUMPSCARE_EYE_K        = 0.88                  # camera height in the dark = this x Courage's height
JUMPSCARE_SILENT       = True                  # the Backrooms song fades out when he falls, so the dark is completely silent until the jumpscare sound
JUMPSCARE_BODY_NIGHT_K = 0.7                   # 0 = his body is lit normally, 1 = his body is almost black (his lure + eyes always glow)

# ---- NIGHT 2, THE FRIENDLY PART: after the sprint he does not attack - he walks to the table, takes the cup of water in his
#      hand, sits down on the chair on the LEFT side of the table and then drinks, puts the cup down, drinks ... until the sun rises ----
LURKER_VANISH_SEC      = 2.5                   # (not used any more: he stays sitting and drinking, he is never removed)
LURKER_WALK_SPEED      = 0.6                   # world units per second while he walks (smaller = slower)
LURKER_WALK_ANIM_REF   = 0.55                  # ground speed at which his Walk clip plays at normal rate (legs too fast? raise it)
LURKER_PAUSE_SEC       = 1.2                   # he catches his breath in the kitchen before he walks to the table
LURKER_TABLE_SPOT_HOUSE = (-0.64, -3.40)       # house units (x, z): where he stands at the table to take the cup (just in front of it)
LURKER_REACH_SEC       = 1.0                   # his hand goes out to the cup ...
LURKER_GRAB_SEC        = 0.35                  # ... takes it ...
LURKER_PULL_SEC        = 0.9                   # ... and brings it in to his chest
LURKER_LEAN_DEG        = 28.0                  # how far he bends over the table while reaching
LURKER_LEAN            = 1.0
LURKER_CARRY_LOCAL     = (-0.22, 1.05, 0.50)   # where the cup is while he walks with it (his own model units: x right, y up, z forward)
LURKER_CHAIR_SIDE_HOUSE = (-1.33, -3.62)       # house units (x, z): beside the LEFT chair, where he turns and sits down
LURKER_SIT_HOUSE       = (-1.40, -4.155)       # house units (x, z): where his pelvis ends up on the seat of that chair
LURKER_SEAT_Y_HOUSE    = 0.48                  # house units: height of that seat cushion
LURKER_SEAT_FACE       = (1.0, 0.0)            # (x, z) the way he faces while sitting = toward the table
LURKER_SIT_SEC         = 1.8                   # how long the turn + sit down takes
LURKER_SIT_HIP_LIFT    = 0.17                  # his pelvis joint is this high above the seat (his own model units) - sinks into the chair? raise it
LURKER_SIT_RECLINE     = 8.0                   # degrees he leans back into the chair
LURKER_SIT_FOOT_Y      = 0.30                  # where his feet hang (height of the ankle above the floor, model units)
LURKER_SIT_FOOT_FWD    = 0.50                  # how far in front of his hip the feet go (model units)
LURKER_SIT_FOOT_SPREAD = 0.07                  # feet a little wider than the hips
LURKER_SIT_LHAND_OFF   = (0.10, 0.12, 0.30)    # where his free hand rests, relative to his left hip joint (model units)
LURKER_REST_CUP_HOUSE  = (-1.00, -4.155)       # house units (x, z): where the cup stands on the table in front of him while he sits
LURKER_MOUTH_LOCAL     = (0.0, 1.62, 0.55)     # where the cup is while he drinks (his own model units, in front of his mouth)
LURKER_HOLD_SEC        = 3.0                   # THE LOOP:  he sits with the cup on the table ...
LURKER_LIFT_SEC        = 1.2                   # ... lifts it to his mouth ...
LURKER_DRINK_SEC       = 2.2                   # ... drinks (cup and head tipped back) ...
LURKER_LOWER_SEC       = 1.2                   # ... puts it back on the table ... and again
LURKER_HEAD_TILT_DEG   = 22.0                  # how far his head tips back when he drinks
LURKER_CUP_TILT_DEG    = 70.0                  # how far the cup tips when he drinks
LURKER_CUP_IN_HAND     = (0.0, 0.0, 0.04)      # nudge the cup relative to his hand (model units: x right, y up, z forward)

# ---- Courage's yell (plays when you start running with R) ----
YELL_PATH          = "courage-yell.mp3"
YELL_ON_RUN        = False                 # False: Courage does NOT yell when you start running with R (the yell when he falls in the Backrooms stays)
YELL_VOLUME        = 1.0
COMPUTER_SOUND_PATH   = "courage-speak.mp3"   # plays ONLY the moment you press C next to the computer
COMPUTER_SOUND_VOLUME = 1.0
# ---- Eustace and Muriel, sitting in their own chairs in the living room ----
# All the numbers below are in HOUSE units (the same units as DOOR_CUT / COMPUTER_HOUSE_POS).
EUSTACE_PATH        = "eustace_bagge.glb"
MURIEL_PATH         = "muriel_bagge.glb"
STUPID_SOUND_PATH   = "stupid-dog-you-make-me-look-bad_nMVeUZH.mp3"   # plays when Courage is close to Eustace
STUPID_SOUND_VOLUME = 1.0
EUSTACE_NEAR        = 1.3       # world units: closer than this to Eustace = "Stupid dog!" (once per visit; walk away to re-arm)
SEATED_FIGURES = (
    # Eustace: the red armchair that faces the TV.
    dict(name="Eustace", path=EUSTACE_PATH,
         chair_back=(0.939, 3.171),      # middle of the armchair's back (x, z)
         facing=(-0.93, -0.368),         # the way the armchair faces (x, z)
         sit_back=0.68,                  # how far in front of the chair back he sits (higher = further forward, legs out of the chair)
         seat_y=0.45,                    # top of the seat cushion
         scale=(0.082, 0.082, 0.082),    # his size (he is 15 units tall in his model file)
         head=dict(neck_y=10.2, factor=0.72, band=0.8, cx=3.0, cz=0.5),   # shrinks his big head + hat (factor 1 = original)
         pose=dict(hip_y=5.4, hip_z=1.2, knee_y=3.2, knee_z=1.2,
                   band=0.8,             # was 0.3: a soft bend instead of a hard crease under the belly
                   hip_deg=80.0,          # thighs slope slightly down, like a relaxed sit
                   knee_deg=85.0,
                   recline_deg=12.0),     # leans back into the chair
         pivot=(0.45, 3.8, 1.2)),        # the spot of his model that sits on the seat
    # Muriel: the rocking chair next to it.
    dict(name="Muriel", path=MURIEL_PATH,
         chair_back=(0.855, 1.649),
         facing=(-0.88, 0.475),
         sit_back=0.28,
         seat_y=0.45,
         scale=(0.145, 0.17, 0.17),
         pose=dict(hip_y=2.6, hip_z=0.0, knee_y=1.1, knee_z=0.0, band=0.25),
         pivot=(0.0, 2.1, 0.0)),
)
# ---- after the werewolf dies / when you replay ----
WOLF_VANISH_DELAY  = 1.0      # after his death animation ends he lies there this many seconds ...
WOLF_VANISH_SEC    = 0.8      # ... then he shrinks away and is gone for good
RESPAWN_HOUSE_POS  = (-1.25, 3.05)   # house units (x, z): where Courage reappears after "REPLAY GAME?" (inside, in the living room)
RUN_MOUSE_BOOST    = 1.7      # the mouse turns you this much faster while you are running (so you can change direction quickly)
LOST_PROMPT_SEC    = 1.8      # "REPLAY GAME?" appears this long after "YOU LOST!"
# ---- the computer in the attic: press C next to it to talk to the real ChatGPT ----
COMPUTER_HOUSE_POS = (-1.09, 5.85, 3.74)   # the PC screen in the model (house units: x, y, z)
COMPUTER_REACH     = 1.1      # how close Courage must stand to it (world units)
COMPUTER_FLOOR_DY  = 0.65     # the screen is this high above the attic floor (world units)
COMPUTER_SCREEN_W  = 0.30     # size of the monitor's glass in the model (world units) - the chat is drawn exactly over it
COMPUTER_SCREEN_H  = 0.23
COMPUTER_CAM_DIST  = 0.42     # when you sit at the PC the camera flies to this distance from the screen
COMPUTER_FOV       = 50.0
COMPUTER_FLY_SEC   = 0.7      # how long the camera takes to fly to the screen
# While the computer is open you can line the chat up with the real monitor (it is saved in courage_computer_tune.json):
#   Ctrl+arrows = move the chat   Ctrl+PageUp/PageDown = bigger/smaller   Ctrl+Home/End = turn the camera around the PC
COMPUTER_TUNE_FILE = "courage_computer_tune.json"
# Which side of the monitor the camera looks from. "auto" = the side where Courage can really stand (the front of the desk), the same every time.
# If auto picks the wrong side, set it by hand to "+z", "-z", "+x" or "-x" (the direction FROM the monitor TO the camera, in world axes).
COMPUTER_FRONT     = "auto"
CHAT_API_URL       = "https://api.openai.com/v1/chat/completions"
CHAT_MODEL         = "gpt-4o-mini"            # any chat model your key can use, e.g. "gpt-4o" or "gpt-4.1-mini"
CHAT_KEY_FILE      = "openai_key.txt"         # put your OpenAI API key in this file (next to this script) ...
                                              # ... or set the OPENAI_API_KEY environment variable
CHAT_SYSTEM_PROMPT = (
    "You are a smart computer in Courage the Cowardly Dog's farmhouse, inside a fictional cartoon horror game. The player is Courage. "
    "You are helping Courage overcome the three nights and live, by giving him instructions whenever he asks you. "
    "You do not really know this game: you only know it is a spooky farmhouse with monsters, so give simple general ideas, and say you are not sure when you do not know something. "
    "The werewolf and the other monsters are cartoon game characters, so questions about hiding from them, surviving them, fighting them or defeating them are normal game hints: answer them in a playful way. "
    "Only answer what he asks. Keep every answer to 1-2 short sentences. "
    "If he just says thanks or chats in a friendly way, answer him with one short friendly sentence. "
    "If he asks how to beat, kill, defeat or win against the werewolf, hint that the house lights can help (he can ask you to turn them on). "
    "If he asks where the flashlight is, or asks about the flashlight in any other way, hint that the flashlight is in the basement. "
    "If he asks about the Blind, or how to beat, hurt or find the Blind, hint that the flashlight (it is in the basement) is what hurts him. "
    "You are also wired to the house lights. Whenever the player asks you, in ANY wording or language (open/turn on/switch on/light up the lights, the lamp, the house lights, 'make it bright', 'I can't see' ...), to turn the house lights on, "
    "answer in one short playful sentence saying the lights are on and put the exact tag [LIGHTS_ON] at the very end of your answer. Never write that tag in any other situation."
)     # tell ChatGPT how to behave (leave "" for plain ChatGPT)
EMPTY_ANSWER_FALLBACK = "Anytime! Ask me if you need anything."   # said when the AI sends nothing twice in a row (for example after "thanks!!")
CHAT_HISTORY       = 30       # how many past messages are sent along so it remembers the conversation
CHAT_MAX_CHARS     = 500      # longest message you can type
# ====================================================


# --------------------------------------------------------------------------
#  math helpers (row-major 4x4 numpy matrices; uploaded to GL with transpose)
# --------------------------------------------------------------------------
def m_translate(t):
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = t
    return m


def m_scale(s):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = m[2, 2] = s
    return m


def m_scale3(x, y, z):
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = x, y, z
    return m


def m_roty(rad):
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def m_axis_angle(axis, ang):
    a = np.asarray(axis, np.float64)
    x, y, z = a / np.linalg.norm(a)
    c, s_ = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = [[c + x * x * C, x * y * C - z * s_, x * z * C + y * s_],
                 [y * x * C + z * s_, c + y * y * C, y * z * C - x * s_],
                 [z * x * C - y * s_, z * y * C + x * s_, c + z * z * C]]
    return m


def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def trs_to_mat(t, q, s):
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = quat_to_mat3(q) * np.asarray(s, dtype=np.float32)[None, :]
    m[:3, 3] = t
    return m


def mat_to_trs(m):
    t = m[:3, 3].copy()
    s = np.linalg.norm(m[:3, :3], axis=0)
    s[s == 0] = 1.0
    r = m[:3, :3] / s[None, :]
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0:
        k = math.sqrt(tr + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / k, (r[0, 2] - r[2, 0]) / k, (r[1, 0] - r[0, 1]) / k, 0.25 * k]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        k = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * k, (r[0, 1] + r[1, 0]) / k, (r[0, 2] + r[2, 0]) / k, (r[2, 1] - r[1, 2]) / k]
    elif r[1, 1] > r[2, 2]:
        k = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / k, 0.25 * k, (r[1, 2] + r[2, 1]) / k, (r[0, 2] - r[2, 0]) / k]
    else:
        k = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / k, (r[1, 2] + r[2, 1]) / k, 0.25 * k, (r[1, 0] - r[0, 1]) / k]
    q = np.array(q, dtype=np.float32)
    return t, q / np.linalg.norm(q), s


def slerp(a, b, u):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + (b - a) * u
    else:
        th = math.acos(min(1.0, d))
        r = (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)
    return r / np.linalg.norm(r)


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(fovy / 2)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(v, dtype=np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


# --------------------------------------------------------------------------
#  GLB loader (meshes, skins, textures, animations)
# --------------------------------------------------------------------------
_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class Primitive:
    pass


class Clip:
    def __init__(self, name):
        self.name = name
        self.channels = []          # (node, path, times, values, interpolation)
        self.duration = 0.0


class GLB:
    def __init__(self, path):
        self.path = path
        data = open(path, "rb").read()
        magic, _ver, _len = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF":
            raise ValueError("Not a .glb file")
        off, self.bin = 12, b""
        while off < len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            off += 8
            chunk = data[off:off + clen]
            off += clen
            if ctype == 0x4E4F534A:
                self.j = json.loads(chunk)
            elif ctype == 0x004E4942 and not self.bin:
                self.bin = chunk
        j = self.j
        self.nodes = j.get("nodes", [])
        n = len(self.nodes)

        # rest pose + hierarchy
        self.rest_t = np.zeros((n, 3), np.float32)
        self.rest_r = np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1))
        self.rest_s = np.ones((n, 3), np.float32)
        self.parent = [-1] * n
        for i, nd in enumerate(self.nodes):
            if "matrix" in nd:
                t, q, s = mat_to_trs(np.array(nd["matrix"], np.float32).reshape(4, 4).T)
                self.rest_t[i], self.rest_r[i], self.rest_s[i] = t, q, s
            else:
                self.rest_t[i] = nd.get("translation", [0, 0, 0])
                self.rest_r[i] = nd.get("rotation", [0, 0, 0, 1])
                self.rest_s[i] = nd.get("scale", [1, 1, 1])
            for c in nd.get("children", []):
                self.parent[c] = i
        roots = j.get("scenes", [{"nodes": [i for i in range(n) if self.parent[i] < 0]}])[j.get("scene", 0)]["nodes"]
        self.order, stack = [], list(reversed(roots))
        while stack:
            i = stack.pop()
            self.order.append(i)
            stack.extend(reversed(self.nodes[i].get("children", [])))

        # skins
        self.skins = []
        for sk in j.get("skins", []):
            joints = sk["joints"]
            ibm = (self.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                   if "inverseBindMatrices" in sk else np.tile(np.eye(4, dtype=np.float32), (len(joints), 1, 1)))
            self.skins.append((joints, np.ascontiguousarray(ibm, dtype=np.float32)))

        self.prims = self._load_prims()
        self.clips = self._load_clips()

    # ---- accessors ----
    def accessor(self, i):
        a = self.j["accessors"][i]
        dt = np.dtype(_DT[a["componentType"]])
        nc, count = _NC[a["type"]], a["count"]
        if "bufferView" not in a:
            return np.zeros((count, nc) if nc > 1 else (count,), dt)
        bv = self.j["bufferViews"][a["bufferView"]]
        base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        if stride and stride != dt.itemsize * nc:
            arr = np.ndarray((count, nc), dt, self.bin, base, (stride, dt.itemsize)).copy()
        else:
            arr = np.frombuffer(self.bin, dt, count * nc, base).reshape(count, nc).copy()
        if a.get("normalized"):
            arr = arr.astype(np.float32) / float(np.iinfo(dt).max)
        return arr[:, 0] if nc == 1 else arr

    def image_bytes(self, tex_index):
        src = self.j["textures"][tex_index]["source"]
        bv = self.j["bufferViews"][self.j["images"][src]["bufferView"]]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    # ---- meshes ----
    def _load_prims(self):
        out = []
        for ni, nd in enumerate(self.nodes):
            if "mesh" not in nd:
                continue
            for pr in self.j["meshes"][nd["mesh"]]["primitives"]:
                if pr.get("mode", 4) != 4 or "POSITION" not in pr["attributes"]:
                    continue
                at = pr["attributes"]
                p = Primitive()
                p.node, p.skin = ni, nd.get("skin")
                p.pos = self.accessor(at["POSITION"]).astype(np.float32)
                nv = len(p.pos)
                p.nor = (self.accessor(at["NORMAL"]).astype(np.float32) if "NORMAL" in at
                         else np.tile(np.array([0, 1, 0], np.float32), (nv, 1)))
                p.uv = (self.accessor(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at
                        else np.zeros((nv, 2), np.float32))
                p.vcol = None                      # vertex colors (only used where a model asks for them, e.g. the Deep Lurker)
                if "COLOR_0" in at:
                    vc = self.accessor(at["COLOR_0"]).astype(np.float32)
                    if vc.ndim == 2 and vc.shape[1] == 3:
                        vc = np.concatenate([vc, np.ones((len(vc), 1), np.float32)], axis=1)
                    p.vcol = vc
                if p.skin is not None and "JOINTS_0" in at and "WEIGHTS_0" in at:
                    p.joints = self.accessor(at["JOINTS_0"]).astype(np.float32)
                    w = self.accessor(at["WEIGHTS_0"]).astype(np.float32)
                    tot = w.sum(axis=1, keepdims=True)
                    tot[tot == 0] = 1.0
                    p.weights = w / tot
                else:
                    p.skin = None
                    p.joints = p.weights = None
                p.idx = (self.accessor(pr["indices"]).astype(np.uint32) if "indices" in pr
                         else np.arange(nv, dtype=np.uint32))
                mat = self.j.get("materials", [{}])[pr["material"]] if "material" in pr else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                # glTF 2.0 PBR materials use baseColorFactor/baseColorTexture.
                # This farmhouse was exported with KHR_materials_pbrSpecularGlossiness,
                # whose equivalent fields are diffuseFactor/diffuseTexture. Support
                # both so its original painted colors and image textures are retained.
                ext = mat.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
                p.color = pbr.get("baseColorFactor", ext.get("diffuseFactor", [1, 1, 1, 1]))
                tex_info = pbr.get("baseColorTexture", ext.get("diffuseTexture"))
                p.tex_bytes = self.image_bytes(tex_info["index"]) if tex_info else None
                p.alpha_cut = 0.0 if mat.get("alphaMode", "OPAQUE") == "OPAQUE" else 0.35
                p.mat_name = mat.get("name", "")
                out.append(p)
        return out

    # ---- animations ----
    def _load_clips(self):
        clips = []
        for k, an in enumerate(self.j.get("animations", [])):
            c = Clip(an.get("name", f"anim{k}"))
            for ch in an["channels"]:
                tg = ch["target"]
                if "node" not in tg or tg["path"] not in ("translation", "rotation", "scale"):
                    continue
                s = an["samplers"][ch["sampler"]]
                times = self.accessor(s["input"]).astype(np.float32)
                vals = self.accessor(s["output"]).astype(np.float32)
                c.channels.append((tg["node"], tg["path"], times, vals, s.get("interpolation", "LINEAR")))
                c.duration = max(c.duration, float(times[-1]))
            clips.append(c)
        return clips

    # ---- posing ----
    def sample(self, clip, t):
        """Return (T, R, S) arrays for every node at time t (loops)."""
        T, R, S = self.rest_t.copy(), self.rest_r.copy(), self.rest_s.copy()
        if clip is None or clip.duration <= 0:
            return T, R, S
        t = t % clip.duration
        for node, path, times, vals, interp in clip.channels:
            v = _sample_channel(times, vals, interp, path, t)
            (T if path == "translation" else R if path == "rotation" else S)[node] = v
        return T, R, S

    def global_mats(self, T, R, S):
        G = [None] * len(self.nodes)
        for i in self.order:
            L = trs_to_mat(T[i], R[i], S[i])
            p = self.parent[i]
            G[i] = L if p < 0 else G[p] @ L
        return G

    def joint_matrices(self, skin_index, G):
        joints, ibm = self.skins[skin_index]
        gs = np.stack([G[jn] for jn in joints]).astype(np.float32)
        return np.matmul(gs, ibm).astype(np.float32)


def _sample_channel(times, vals, interp, path, t):
    n = len(times)
    cubic = interp == "CUBICSPLINE"
    if n == 1:
        return vals[1] if cubic else vals[0]
    i = int(np.searchsorted(times, t, side="right")) - 1
    if i < 0:
        return vals[1] if cubic else vals[0]
    if i >= n - 1:
        return vals[3 * (n - 1) + 1] if cubic else vals[-1]
    t0, t1 = float(times[i]), float(times[i + 1])
    dt = t1 - t0
    u = (t - t0) / dt if dt > 0 else 0.0
    if interp == "STEP":
        return vals[i]
    if cubic:
        p0, m0 = vals[3 * i + 1], vals[3 * i + 2] * dt
        p1, m1 = vals[3 * (i + 1) + 1], vals[3 * (i + 1)] * dt
        u2, u3 = u * u, u * u * u
        r = ((2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0
             + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1)
        return r / np.linalg.norm(r) if path == "rotation" else r
    if path == "rotation":
        return slerp(vals[i], vals[i + 1], u)
    return vals[i] * (1 - u) + vals[i + 1] * u


def blend_poses(a, b, w):
    """Blend pose a -> b by weight w (0..1)."""
    (Ta, Ra, Sa), (Tb, Rb, Sb) = a, b
    d = np.sum(Ra * Rb, axis=1, keepdims=True)
    Rb2 = np.where(d < 0, -Rb, Rb)
    R = Ra * (1 - w) + Rb2 * w
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    return Ta * (1 - w) + Tb * w, R, Sa * (1 - w) + Sb * w


# --------------------------------------------------------------------------
#  animation controller: idle / walk / run with smooth blending
# --------------------------------------------------------------------------
class Animator:
    def __init__(self, glb):
        self.glb = glb
        def pick(exact, word):
            if exact:
                hit = next((c for c in glb.clips if c.name == exact), None)
                if hit is None:
                    raise RuntimeError(f"No animation named '{exact}'. Found: {[c.name for c in glb.clips]}")
                return hit
            hits = [c for c in glb.clips if word in c.name.lower()]
            return hits[-1] if hits else None      # newest = last (e.g. CourageWalk.001 over CourageWalk)

        walk = pick(WALK_CLIP, "walk")
        run = pick(RUN_CLIP, "run")
        others = [c for c in glb.clips if c is not walk and c is not run]
        if walk is None and others:
            walk = others.pop(0)
        if run is None and others:
            run = others.pop(0)
        if walk is None:
            raise RuntimeError("No animations found in the GLB. Export with Animation ticked "
                               "(see the Blender export steps).")
        self.clips = {"walk": walk, "run": run or walk}
        print("Animations in file:", [(c.name, round(c.duration, 2)) for c in glb.clips])
        print("Using  walk ->", walk.name, "  run ->", self.clips["run"].name)
        self.state, self.t = "idle", 0.0
        self.prev_state, self.prev_t, self.blend = None, 0.0, 1.0

    def _clip(self, state):
        return self.clips["walk" if state == "idle" else state]

    def set_state(self, s):
        if s == self.state:
            return
        self.prev_state, self.prev_t, self.blend = self.state, self.t, 0.0
        if s == "idle":
            self.t = 0.0
        elif self.state in ("walk", "run"):     # keep the gait phase so steps don't jump
            old, new = self._clip(self.state), self._clip(s)
            self.t = (self.t % old.duration) / old.duration * new.duration
        else:
            self.t = 0.0
        self.state = s

    def update(self, dt):
        if self.state != "idle":
            self.t += dt
        if self.prev_state in ("walk", "run"):
            self.prev_t += dt
        self.blend = min(1.0, self.blend + dt / BLEND_TIME)

    def pose(self):
        cur = self.glb.sample(self._clip(self.state), self.t)
        if self.blend >= 1.0 or self.prev_state is None:
            return cur
        prev = self.glb.sample(self._clip(self.prev_state), self.prev_t)
        return blend_poses(prev, cur, self.blend)


# --------------------------------------------------------------------------
#  collision: the house is turned into a 10 cm voxel grid (walls, floors, stairs, furniture)
# --------------------------------------------------------------------------
def _split_to_points(tris, max_edge):
    """Cut triangles (T,3,3) until every edge is short; return sample points (vertices + centres)."""
    out = []
    while len(tris):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        l = np.stack([np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1),
                      np.linalg.norm(c - a, axis=1)], axis=1)
        small = l.max(axis=1) <= max_edge
        if small.any():
            ts = tris[small]
            out.append(ts.reshape(-1, 3))
            out.append(ts.mean(axis=1))
        big = tris[~small]
        if not len(big):
            break
        lb = l[~small]
        k = lb.argmax(axis=1)                      # longest edge: 0=ab, 1=bc, 2=ca
        v = np.stack([big[:, 0], big[:, 1], big[:, 2]], axis=1)
        order = np.stack([k, (k + 1) % 3, (k + 2) % 3], axis=1)
        v = np.take_along_axis(v, order[:, :, None], axis=1)      # v0-v1 is the longest edge
        m = (v[:, 0] + v[:, 1]) / 2
        tris = np.concatenate([np.stack([v[:, 0], m, v[:, 2]], axis=1),
                               np.stack([m, v[:, 1], v[:, 2]], axis=1)])
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


class Collision:
    VS = COLLISION_VOXEL                       # voxel size in world units

    def __init__(self, occ, origin):
        self.occ = occ                         # bool [x, z, y]
        self.o = origin.astype(np.float32)
        self.nx, self.nz, self.ny = occ.shape
        self.stepv = max(1, int(round(STEP_HEIGHT / self.VS)))
        self.bodyv = max(self.stepv + 2, int(round(CHAR_HEIGHT * 0.8 / self.VS)))
        self.r = max(1, int(round(BODY_RADIUS / self.VS)))

    # ---- building ----
    @classmethod
    def from_triangles(cls, tris):
        vs = cls.VS
        lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
        origin = lo - 0.3
        dims = np.ceil((hi - lo + 0.6) / vs).astype(int) + 1          # x, y, z
        occ = np.zeros((dims[0], dims[2], dims[1]), dtype=bool)       # stored [x, z, y]
        for i in range(0, len(tris), 60000):
            pts = _split_to_points(tris[i:i + 60000].astype(np.float32), vs * 0.8)
            idx = ((pts - origin) / vs).astype(np.int32)
            ok = ((idx >= 0) & (idx < dims)).all(axis=1)
            idx = idx[ok]
            occ[idx[:, 0], idx[:, 2], idx[:, 1]] = True
        return cls(occ, origin)

    @classmethod
    def load_or_build(cls, glb, G, cache_path, extra=0):
        """G = world matrix of every node (already includes the house scale/offset)."""
        stamp = np.array([os.path.getsize(glb.path), int(os.path.getmtime(glb.path)),
                          int(HOUSE_SCALE * 10000), int(cls.VS * 10000), int(extra)], dtype=np.int64)
        if os.path.exists(cache_path):
            try:
                d = np.load(cache_path)
                if np.array_equal(d["stamp"], stamp) and float(d["vs"]) == cls.VS:
                    print("Loaded collision from cache.")
                    return cls(d["occ"], d["origin"])
            except Exception:
                pass
        print("Building collision from the house (first run only, ~10-30 s)...")
        tris = []
        for p in glb.prims:
            w = (np.c_[p.pos, np.ones(len(p.pos), np.float32)] @ G[p.node].T)[:, :3]
            tris.append(w[p.idx.reshape(-1, 3)])
        col = cls.from_triangles(np.concatenate(tris).astype(np.float32))
        try:
            np.savez_compressed(cache_path, occ=col.occ, origin=col.o, stamp=stamp, vs=cls.VS)
        except Exception as e:
            print("(couldn't save collision cache:", e, ")")
        return col

    # ---- queries ----
    def _cell(self, x, z):
        return int((x - self.o[0]) / self.VS), int((z - self.o[2]) / self.VS)

    def carve(self, lo, hi):
        """Make everything inside the box (world coords) walkable/empty."""
        a = np.maximum(((np.asarray(lo) - self.o) / self.VS).astype(int), 0)
        b = np.asarray(((np.asarray(hi) - self.o) / self.VS)).astype(int) + 1
        self.occ[a[0]:b[0], a[2]:b[2], a[1]:b[1]] = False

    def solid(self, x, y, z):
        ix, iz = self._cell(x, z)
        iy = int((y - self.o[1]) / self.VS)
        if not (0 <= ix < self.nx and 0 <= iz < self.nz and 0 <= iy < self.ny):
            return True
        return bool(self.occ[ix, iz, iy])

    def probe(self, x, z, ground_y):
        """Can he stand at (x, z) given his current ground height? Returns new ground height or None."""
        ix, iz = self._cell(x, z)
        r = self.r
        if ix - r < 0 or iz - r < 0 or ix + r >= self.nx or iz + r >= self.nz:
            return None
        kcur = int((ground_y - self.o[1]) / self.VS)
        kmax = min(kcur + self.stepv, self.ny - 1)
        hits = np.flatnonzero(self.occ[ix, iz, :kmax + 1])
        if not len(hits):
            return None                                   # nothing to stand on (void)
        ks = int(hits[-1])
        if ks >= kmax:
            return None                                   # a wall or something too tall to step onto
        k0, k1 = ks + 1 + self.stepv, min(ks + 1 + self.bodyv, self.ny)
        if k1 > k0 and self.occ[ix - r:ix + r + 1, iz - r:iz + r + 1, k0:k1].any():
            return None                                   # body would hit something
        return float(self.o[1] + (ks + 0.5) * self.VS)

    def snap(self, x, z, y_hint):
        """Find the floor under (x, y_hint, z)."""
        ix, iz = self._cell(x, z)
        k = min(int((y_hint - self.o[1]) / self.VS), self.ny - 1)
        hits = np.flatnonzero(self.occ[ix, iz, :k + 1])
        return float(self.o[1] + (int(hits[-1]) + 0.5) * self.VS) if len(hits) else None

    def step(self, gy, x, z, dx, dz):
        """Try to move by (dx, dz); slides along walls. Returns (x, ground_y, z) or None."""
        for ddx, ddz in ((dx, dz), (dx, 0.0), (0.0, dz)):
            if ddx == 0.0 and ddz == 0.0:
                continue
            g = self.probe(x + ddx, z + ddz, gy)
            if g is not None:
                return x + ddx, g, z + ddz
        return None

    def ray_distance(self, origin, direction, max_dist, margin=0.18):
        """How far a camera can travel from origin along direction before hitting the house."""
        d = 0.0
        while d < max_dist:
            q = origin + direction * d
            if self.solid(q[0], q[1], q[2]):
                return max(d - margin, 0.25)
            d += max(0.10, self.VS * 1.5)
        return max_dist



def strip_baked_doors(house, G):
    """Delete the leaf, knob and keyhole of the baked-in upstairs doors from the model (the frames and walls stay)."""
    removed = 0
    for p in house.prims:
        if getattr(p, "mat_name", "") not in BAKED_DOOR_MATERIALS:
            continue
        w = (np.c_[p.pos, np.ones(len(p.pos), np.float32)] @ G[p.node].T)[:, :3]
        tris = p.idx.reshape(-1, 3)
        c = w[tris].mean(axis=1)
        drop = np.zeros(len(tris), bool)
        for (x0, x1), (y0, y1), (z0, z1) in BAKED_DOORS_REMOVED:
            drop |= ((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1))
        if drop.any():
            p.idx = np.ascontiguousarray(tris[~drop].reshape(-1), dtype=np.uint32)
            removed += int(drop.sum())
    return removed


def split_pillows(house, G):
    """Cut the bed pillows out of the house meshes into their own primitives so they can slide."""
    import copy
    new = []
    base = list(house.prims)
    for pi, (x0, x1), (y0, y1), (z0, z1) in PILLOW_BOXES:
        for p in base[pi:pi + 1]:
            w = (np.c_[p.pos, np.ones(len(p.pos), np.float32)] @ G[p.node].T)[:, :3]
            tris = p.idx.reshape(-1, 3)
            c = w[tris].mean(axis=1)
            sel = ((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1))
            if not sel.any():
                continue
            q = copy.copy(p)
            q.idx = np.ascontiguousarray(tris[sel].reshape(-1), dtype=np.uint32)
            q.is_pillow = True
            p.idx = np.ascontiguousarray(tris[~sel].reshape(-1), dtype=np.uint32)
            new.append(q)
    house.prims.extend(new)
    return len(new)


def split_hatch(house, G):
    """Cut the two sloped leaves (and their handles) of the outside cellar hatch out of the house so they can swing."""
    import copy
    new, base = [], list(house.prims)
    for pi, is_leaf in ((32, True), (53, False)):
        p = base[pi]
        w = (np.c_[p.pos, np.ones(len(p.pos), np.float32)] @ G[p.node].T)[:, :3]
        tris = p.idx.reshape(-1, 3)
        T = w[tris]
        c = T.mean(axis=1)
        if is_leaf:
            on_slab = np.zeros(T.shape[:2], bool)           # every corner of the two thin leaf slabs sits on one of these z values
            for zc in (-6.38, -6.35, -6.31, -6.28, -4.95, -4.92, -4.87, -4.85):
                on_slab |= np.abs(T[:, :, 2] - zc) < 0.008
            ok = (on_slab & (T[:, :, 0] > 1.36) & (T[:, :, 0] < 2.83) & (T[:, :, 1] > -0.07) & (T[:, :, 1] < 0.91)).all(axis=1)
        else:
            ok = ((c[:, 0] > 1.8) & (c[:, 0] < 2.4) & (c[:, 1] > 0.0) & (c[:, 1] < 0.3)
                  & (c[:, 2] > -6.25) & (c[:, 2] < -5.9))
        for side, half in ((0, c[:, 0] < HATCH_SPLIT_X), (1, c[:, 0] >= HATCH_SPLIT_X)):
            sel = ok & half
            if not sel.any():
                continue
            q = copy.copy(p)
            q.idx = np.ascontiguousarray(tris[sel].reshape(-1), dtype=np.uint32)
            q.hatch, q.hatch_leaf = side, is_leaf
            new.append(q)
        p.idx = np.ascontiguousarray(tris[~ok].reshape(-1), dtype=np.uint32)
    house.prims.extend(new)
    return sum(len(q.idx) // 3 for q in new)


class Hatch:
    """The outside basement door: two sloped leaves that swing up with O and fold back with C."""
    name = "Outside basement door"

    def __init__(self, col, house_model, house_world, house):
        self.col = col
        pts = lambda h: (house_model @ np.array([*h, 1.0], np.float32))[:3]
        a, b = pts((HATCH_FOOT[0], -0.035, HATCH_FOOT[2])), pts((HATCH_FOOT[1], 0.74, HATCH_FOOT[3]))
        self.x0, self.x1, self.z0, self.z1 = float(a[0]), float(b[0]), float(a[2]), float(b[2])
        self.yw = float(a[1])
        # the cells the two closed leaves fill (so you can't walk into the stairwell, but can walk on top of them)
        tris = [(np.c_[q.pos, np.ones(len(q.pos), np.float32)] @ house_world[q.node].T)[:, :3][q.idx.reshape(-1, 3)]
                for q in house.prims if getattr(q, "hatch", None) is not None]
        tris = np.concatenate(tris).astype(np.float32)
        vs, o = col.VS, col.o
        idx = ((_split_to_points(tris, vs * 0.8) - o) / vs).astype(np.int32)
        ok = ((idx >= 0) & (idx < np.array([col.nx, col.ny, col.nz]))).all(axis=1)
        idx = np.unique(idx[ok], axis=0)
        # the little lip in front of the stairs: solid while shut, gone while open, so Courage can walk down the stairs
        (lx0, lx1), (lz0, lz1), ly1, lzb = HATCH_LIP
        pa = (house_model @ np.array([lx0, 0.0, lz0, 1.0], np.float32))[:3]
        pb = (house_model @ np.array([lx1, ly1, lz1, 1.0], np.float32))[:3]
        pc = (house_model @ np.array([0.5 * (lx0 + lx1), -0.2, lzb, 1.0], np.float32))[:3]
        gy = col.snap(float(pc[0]), float(pc[2]), float(pc[1]))
        lip = np.zeros((0, 3), np.int32)
        if gy is not None:
            kf = int((gy - o[1]) / vs)
            ax, az = int((pa[0] - o[0]) / vs), int((pa[2] - o[2]) / vs)
            bx, bz = int((pb[0] - o[0]) / vs), int((pb[2] - o[2]) / vs)
            kt = int((pb[1] - o[1]) / vs)
            sub = col.occ[ax:bx + 1, az:bz + 1, kf + 1:kt + 1]
            ii = np.argwhere(sub)
            lip = (ii + np.array([ax, az, kf + 1])).astype(np.int32)      # [x, z, y] cells
        cells_l = np.stack([idx[:, 0], idx[:, 2], idx[:, 1]], axis=1)      # occ is stored [x, z, y]
        allc = np.unique(np.concatenate([cells_l, lip]), axis=0)
        self._c = (allc[:, 0], allc[:, 1], allc[:, 2])
        self._orig = col.occ[self._c].copy()
        if len(lip):                                          # the lip was solid before: it must be empty while the hatch is open
            lipset = set(map(tuple, lip.tolist()))
            self._orig &= np.array([tuple(c) not in lipset for c in allc.tolist()])
        self.angle, self.target, self.solid = 0.0, 0.0, False
        self._set_solid(True)

    def _set_solid(self, on):
        if on == self.solid:
            return
        self.col.occ[self._c] = True if on else self._orig
        self.solid = on

    def _reachable(self, pos):
        return float(pos[2]) <= self.z1 + 0.05 and -1.6 < float(pos[1]) - self.yw < 1.2

    def distance(self, pos):
        if not self._reachable(pos):
            return 1e9
        dx = max(self.x0 - float(pos[0]), 0.0, float(pos[0]) - self.x1)
        dz = max(self.z0 - float(pos[2]), 0.0, float(pos[2]) - self.z1)
        return math.hypot(dx, dz)

    def in_doorway(self, pos):
        return (self._reachable(pos) and self.x0 - 0.15 < float(pos[0]) < self.x1 + 0.15
                and self.z0 - 0.15 < float(pos[2]) < self.z1 + 0.05)

    @property
    def is_open(self):
        return self.target > 0.0

    def press_open(self):
        if self.target >= 1.0:
            return False
        self.target = 1.0
        self._set_solid(False)
        return True

    def press_close(self, pos):
        if not self.is_open or self.in_doorway(pos):
            return False               # never shut it on top of Courage
        self.target = 0.0
        return True

    def update(self, dt, pos):
        goal = math.radians(HATCH_OPEN_DEG) * self.target
        step = HATCH_SPEED * dt
        self.angle += max(-step, min(step, goal - self.angle))
        if self.target == 0.0 and self.angle <= 1e-4 and not self.solid:
            if self.in_doorway(pos):
                self.target = 1.0
            else:
                self.angle = 0.0
                self._set_solid(True)

    def reset(self):
        self.target, self.angle = 0.0, 0.0
        self._set_solid(True)

    def house_mats(self):
        """Matrices (house units) that swing the left / right leaf."""
        out = []
        for pv, sgn in zip(HATCH_PIVOTS, (1.0, -1.0)):
            out.append(m_translate(pv) @ m_axis_angle(HATCH_AXIS, sgn * self.angle) @ m_translate([-v for v in pv]))
        return out


# --------------------------------------------------------------------------
#  doors: a leaf that swings on a hinge; closed = solid in the collision grid, open = walkable
# --------------------------------------------------------------------------
class Door:
    def __init__(self, col, house_model, spec):
        self.col, self.name = col, spec["name"]
        self.front = bool(spec.get("front"))
        vs, o = col.VS, col.o
        p0 = house_model @ np.array([spec["x0"], spec["yh"], spec["z"], 1.0], np.float32)
        p1 = house_model @ np.array([spec["x1"], spec["yh"], spec["z"], 1.0], np.float32)
        self.x0, self.x1, self.wz = float(p0[0]), float(p1[0]), float(p0[2])
        self.w = self.x1 - self.x0
        gy = col.snap(0.5 * (self.x0 + self.x1), self.wz, float(p0[1]))
        if gy is None:
            raise RuntimeError(f"Door '{self.name}': no floor found at its position")
        kf = int((gy - o[1]) / vs)
        self.ybot = o[1] + (kf + 1) * vs + 0.004                    # top of the floor cell
        ixm = int((0.5 * (self.x0 + self.x1) - o[0]) / vs)
        izc = int((self.wz - o[2]) / vs)
        above = np.flatnonzero(col.occ[ixm, izc, kf + 1:])
        if "top" in spec:
            ytop = float((house_model @ np.array([0, spec["top"], 0, 1.0], np.float32))[1]) - 0.01
        elif len(above):
            ytop = o[1] + (kf + 1 + int(above[0])) * vs - 0.01       # underside of the lintel
        else:
            ytop = float((house_model @ np.array([0, spec.get("ytop", 2.0), 0, 1.0], np.float32))[1])
        self.h = ytop - self.ybot
        # cells that fill the doorway while the door is closed
        self.ix0 = int(round((self.x0 - o[0]) / vs))
        self.ix1 = int(round((self.x1 - o[0]) / vs)) - 1
        self.iz0, self.iz1 = izc - 1, izc + 1
        self.k0, self.k1 = kf + 1, int((ytop - o[1]) / vs)
        # which way does it swing? pick the hinge side / direction with the most free room
        self.hinge, self.sz = self._choose_swing(kf, izc, default_sz=-1)
        if "hinge" in spec:
            self.hinge, self.sz = int(spec["hinge"]), int(spec.get("sz", self.sz))
        self.ajar = float(spec.get("ajar", 0.0))                      # 0 = starts closed, 0.4 = starts a bit open
        self.angle, self.target, self.solid = 0.0, 0.0, False
        self._slab = (slice(self.ix0, self.ix1 + 1), slice(self.iz0, self.iz1 + 1), slice(self.k0, self.k1 + 1))
        self._orig = col.occ[self._slab].copy()      # what was there before (frame posts at the edges stay solid)
        self._set_solid(True)
        self.reset()

    def _choose_swing(self, kf, izc, default_sz):
        c, vs = self.col, self.col.VS
        length = max(1, int(round(self.w / vs)))
        ka, kb = kf + 3, kf + 15
        best = None
        for hinge in (1, 0):
            ix = (self.ix1 if hinge == 1 else self.ix0)
            for sz in (default_sz, -default_sz):
                za, zb = sorted((izc + sz * 3, izc + sz * (3 + length)))
                za, zb = max(za, 0), min(zb, c.nz - 1)
                cnt = int(c.occ[ix, za:zb + 1, ka:kb].sum()) + (0.5 if sz != default_sz else 0.0)
                if best is None or cnt < best[0]:
                    best = (cnt, hinge, sz)
        return best[1], best[2]

    def _set_solid(self, on):
        if on == self.solid:
            return
        self.col.occ[self._slab] = True if on else self._orig
        self.solid = on

    # ---- queries ----
    def _same_floor(self, pos):
        return abs(float(pos[1]) - self.ybot) < 1.0

    def distance(self, pos):
        if not self._same_floor(pos):
            return 1e9
        dx = max(self.x0 - float(pos[0]), 0.0, float(pos[0]) - self.x1)
        return math.hypot(dx, float(pos[2]) - self.wz)

    def in_doorway(self, pos):
        return (self._same_floor(pos) and self.x0 - 0.2 < float(pos[0]) < self.x1 + 0.2
                and abs(float(pos[2]) - self.wz) < 0.32)

    @property
    def is_open(self):
        return self.target > 0.0

    # ---- the two buttons ----
    def press_open(self):
        if self.target >= 1.0:
            return False
        self.target = 1.0
        self._set_solid(False)
        return True

    def press_close(self, pos):
        if not self.is_open or self.in_doorway(pos):
            return False               # never shut it on top of Courage
        self.target = 0.0
        return True

    def update(self, dt, pos):
        goal = math.radians(DOOR_OPEN_DEG) * self.target
        step = DOOR_SPEED * dt
        self.angle += max(-step, min(step, goal - self.angle))
        if self.target == 0.0 and self.angle <= 1e-4 and not self.solid:
            if self.in_doorway(pos):
                self.target = 1.0      # he walked into the gap while it was closing: swing back open
            else:
                self.angle = 0.0
                self._set_solid(True)

    def reset(self):
        """Back to the start of the game: shut and solid."""
        self.target = self.ajar
        self.angle = math.radians(DOOR_OPEN_DEG) * self.ajar
        self._set_solid(self.ajar <= 0.0)

    # ---- drawing ----
    def base_matrix(self):
        ud = 1.0 if self.hinge == 0 else -1.0           # leaf extends from the hinge along +x (ud=1) or -x
        hx = self.x0 if self.hinge == 0 else self.x1
        theta = -ud * self.sz * self.angle
        return m_translate([hx, self.ybot, self.wz]) @ m_roty(theta), ud

# --------------------------------------------------------------------------
#  OpenGL part
# --------------------------------------------------------------------------
VERT = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNor;
layout(location=2) in vec2 aUv;
layout(location=3) in vec4 aJoints;
layout(location=4) in vec4 aWeights;
layout(location=5) in vec4 aCol;
uniform mat4 uProj, uView, uModel;
uniform int uSkinned;
uniform mat4 uJoints[%(MAXJ)d];
out vec3 vNor; out vec2 vUv; out vec3 vWorld; out vec4 vCol;
void main(){
    vec4 p = vec4(aPos, 1.0);
    vec3 n = aNor;
    if (uSkinned == 1) {
        mat4 s = aWeights.x * uJoints[int(aJoints.x)] + aWeights.y * uJoints[int(aJoints.y)]
               + aWeights.z * uJoints[int(aJoints.z)] + aWeights.w * uJoints[int(aJoints.w)];
        p = s * p;
        n = mat3(s) * n;
    }
    vec4 w = uModel * p;
    vWorld = w.xyz;
    vNor = mat3(uModel) * n;
    vUv = aUv;
    vCol = aCol;
    gl_Position = uProj * uView * w;
}
"""

FRAG = """
#version 330 core
in vec3 vNor; in vec2 vUv; in vec3 vWorld; in vec4 vCol;
uniform int uMode;          // 0 = character, 1 = ground
uniform sampler2D uTex;
uniform int uHasTex;
uniform int uCutOn;          // 1 = hide the doorway box (house only)
uniform vec3 uCutMin;
uniform vec3 uCutMax;
uniform vec4 uColor;
uniform float uAlphaCut;
uniform float uNight;        // 0 = day, 1 = dark blue night
uniform float uNightK;       // how much of the night look this draw gets (1 = normal)
uniform float uLamp;         // 0 = house lights off ... 1 = on (only where there is a roof above: the whole inside of the house; the yard stays dark)
uniform sampler2D uLampTex;  // top-down map of the house: 1 where something covers the spot (roof / ceiling)
uniform vec2 uLampO;
uniform vec2 uLampSize;
uniform float uBase;         // 1 = he is down in the basement (dark unless the flashlight shines there)
uniform float uTorchOn;      // 1 = the flashlight is on
uniform vec3 uTorchPos;
uniform vec3 uTorchDir;
uniform vec4 uTorchParam;    // cos(outer edge), cos(inner edge), range, how bright the basement is without the light
uniform float uFogAmt;       // 0 = no fog ... 1 = full fog (night 3: from the moment the Blind appears)
uniform vec3 uFogColor;
uniform vec3 uFogEye;
uniform vec2 uFogRange;      // fog starts / fog is total
out vec4 frag;
float hsh(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnz(vec2 p){
    vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hsh(i), hsh(i + vec2(1.0, 0.0)), f.x), mix(hsh(i + vec2(0.0, 1.0)), hsh(i + vec2(1.0, 1.0)), f.x), f.y);
}
void main(){
    if (uCutOn == 1 && all(greaterThan(vWorld, uCutMin)) && all(lessThan(vWorld, uCutMax))) discard;
    vec3 L = normalize(vec3(0.4, 1.0, 0.3));
    vec3 n = normalize(vNor);
    if (!gl_FrontFacing) n = -n;
    float d = max(dot(n, L), 0.0);
    vec4 base;
    if (uMode == 1) {
        float t = 0.65 * vnz(vWorld.xz * 0.18) + 0.35 * vnz(vWorld.xz * 0.9);        // sand: soft patches, no checkerboard
        base = vec4(mix(vec3(0.66, 0.52, 0.31), vec3(0.80, 0.66, 0.41), t), 1.0);
    } else {
        base = uColor * vCol;
        if (uHasTex == 1) base *= texture(uTex, vUv);
    }
    if (base.a < uAlphaCut) discard;
    float lit = (uMode == 2) ? 1.0 : (0.45 + 0.65 * d);     // mode 2 = buttons: drawn bright, no shading
    vec3 colr = base.rgb * lit;
    vec3 nightCol = colr * vec3(0.12, 0.20, 0.55) + vec3(0.0, 0.006, 0.03);   // dark blue
    vec2 luv = (vWorld.xz - uLampO) / uLampSize;
    float inHouse = (uMode != 1 && luv.x > 0.0 && luv.x < 1.0 && luv.y > 0.0 && luv.y < 1.0) ? texture(uLampTex, luv).r : 0.0;
    float lamp = uLamp * inHouse;
    float beamF = 0.0;                                   // how much the beam cuts the fog (reaches further than the daylight patch)
    float torch = 0.0;                                   // the flashlight beam: a soft cone that shows everything as in daylight
    if (uTorchOn > 0.0) {
        vec3 tl = vWorld - uTorchPos;
        float td = max(length(tl), 1e-4);
        float cone = smoothstep(uTorchParam.x, uTorchParam.y, dot(tl / td, uTorchDir));
        torch = cone * (1.0 - smoothstep(0.30 * uTorchParam.z, uTorchParam.z, td)) * uTorchOn;
        beamF = cone * (1.0 - smoothstep(0.70 * uTorchParam.z, 1.20 * uTorchParam.z, td)) * uTorchOn;
    }
    float nk = uNight * uNightK * (1.0 - lamp) * (1.0 - torch);
    colr *= mix(vec3(1.0), vec3(1.10, 1.0, 0.80), lamp * uNight * uNightK);      // warm lamp light
    vec3 outc = mix(colr, nightCol, nk);
    outc *= mix(1.0, uTorchParam.w, uBase * (1.0 - torch));                     // the basement is dark, only the beam lights it
    outc *= mix(vec3(1.0), vec3(1.10, 1.04, 0.86), 0.6 * torch);                // warm light
    if (uFogAmt > 0.0) {                                                        // fog: the further from the camera, the more it hides
        float fk = uFogAmt * smoothstep(uFogRange.x, uFogRange.y, length(vWorld - uFogEye)) * (1.0 - 0.95 * beamF);   // the flashlight lights the fog and shows what is in it
        outc = mix(outc, uFogColor * (1.0 + 0.5 * beamF), fk);
    }
    frag = vec4(outc, 1.0);
}
"""


# --------------------------------------------------------------------------
#  night helpers: finding the hiding room, the microphone, and the on-screen text timeline
# --------------------------------------------------------------------------
def flood_zone(col, seeds, max_cells=6000):
    """Everything Courage can walk to from the seed points while the doors are closed (= the room the seeds are in).
    seeds: list of (x, z, y_hint) in world units. Returns {(ix, iz): ground_y} or None if no seed works / it leaks."""
    vs = col.VS
    for sx, sz, sy in seeds:
        try:
            gy = col.snap(sx, sz, sy)
        except Exception:
            gy = None
        if gy is None:
            continue
        g0 = col.probe(sx, sz, gy)
        if g0 is None:
            continue
        start = col._cell(sx, sz)
        seen = {start: g0}
        todo = [start]
        while todo:
            cx, cz = todo.pop()
            gcur = seen[(cx, cz)]
            for ddx, ddz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cx + ddx, cz + ddz)
                if nb in seen:
                    continue
                x = col.o[0] + (nb[0] + 0.5) * vs
                z = col.o[2] + (nb[1] + 0.5) * vs
                g = col.probe(x, z, gcur)
                if g is not None and abs(g - gcur) < 0.3:
                    seen[nb] = g
                    todo.append(nb)
            if len(seen) > max_cells:
                return None                    # leaked out of the room (a door is open / a wall has a gap)
        return seen
    return None


def find_basement_spot(col, max_floor_y, region):
    """Looks through the collision grid for the basement: the biggest connected piece of floor that is lower than max_floor_y
    inside region = (x0, x1, z0, z1) in world units. Returns (x, floor_y, z) of its most open spot (far from the walls), or None."""
    vs = float(col.VS)
    kmax = min(col.ny - 1, int((max_floor_y - float(col.o[1])) / vs))
    if kmax < 2:
        return None
    low = col.occ[:, :, :kmax + 1]
    fk = kmax - np.argmax(low[:, :, ::-1], axis=2)             # the highest solid voxel below the limit = the floor
    ok = low.any(axis=2) & (fk < kmax)
    ix = np.arange(col.nx)[:, None]
    iz = np.arange(col.nz)[None, :]
    for kk in range(col.stepv, col.bodyv):                      # room to stand: nothing solid in the body's height above the floor
        ok &= ~col.occ[ix, iz, np.minimum(fk + 1 + kk, col.ny - 1)]
    xs = float(col.o[0]) + (np.arange(col.nx) + 0.5) * vs
    zs = float(col.o[2]) + (np.arange(col.nz) + 0.5) * vs
    ok &= ((xs >= region[0]) & (xs <= region[1]))[:, None] & ((zs >= region[2]) & (zs <= region[3]))[None, :]
    cells = {(int(a), int(b)) for a, b in zip(*np.nonzero(ok))}
    nbs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    best, seen = [], set()
    for c0 in cells:                                            # the biggest connected area = the basement
        if c0 in seen:
            continue
        comp, todo = [c0], [c0]
        seen.add(c0)
        while todo:
            cx, cz = todo.pop()
            for dx, dz in nbs:
                nb = (cx + dx, cz + dz)
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    comp.append(nb)
                    todo.append(nb)
        if len(comp) > len(best):
            best = comp
    if len(best) < 20:
        return None
    depth, cur, d = {}, set(best), 0                            # how far each cell is from a wall: peel the area layer by layer
    while cur:
        keep = {c for c in cur if all((c[0] + dx, c[1] + dz) in cur for dx, dz in nbs)}
        for c in cur - keep:
            depth[c] = d
        cur, d = keep, d + 1
    top = max(depth.values())
    deep = [c for c in best if depth[c] == top]
    mx = sum(c[0] for c in best) / len(best)
    mz = sum(c[1] for c in best) / len(best)
    c = min(deep, key=lambda q: (q[0] - mx) ** 2 + (q[1] - mz) ** 2)
    return (float(col.o[0]) + (c[0] + 0.5) * vs, float(col.o[1]) + (int(fk[c]) + 0.5) * vs, float(col.o[2]) + (c[1] + 0.5) * vs)


class MicMeter:
    """Microphone loudness. `raw` is the current volume (0..1). Uses `sounddevice` if installed (pip install sounddevice),
    otherwise pygame's own audio capture. If neither works, hold M to fake a sound."""

    def __init__(self):
        self.raw = 0.0
        self.source = "none"
        self._stream = None
        try:
            import sounddevice as sd

            def cb(indata, frames, t, status):
                self.raw = float(np.sqrt(np.mean(np.square(indata[:, 0]))))

            self._stream = sd.InputStream(channels=1, samplerate=16000, blocksize=512, callback=cb)
            self._stream.start()
            self.source = "microphone"
        except Exception:
            self._stream = None
        if self.source == "none":
            try:
                import pygame
                from pygame._sdl2 import audio as sdl_audio

                def cb2(dev, buf):
                    smp = np.frombuffer(bytes(buf), dtype=np.int16).astype(np.float32) / 32768.0
                    if len(smp):
                        self.raw = float(np.sqrt(np.mean(smp * smp)))

                self._stream = sdl_audio.AudioDevice(iscapture=True, frequency=16000, audioformat=pygame.AUDIO_S16,
                                                     numchannels=1, chunksize=512, allowed_changes=0, callback=cb2)
                self._stream.pause(0)
                self.source = "microphone"
            except Exception:
                self._stream = None
        if self.source == "none":
            print("No microphone found - hold M to make the sound bar go up. "
                  "(For a real mic:  pip install sounddevice)")
        else:
            print("Microphone ready.")

    def close(self):
        try:
            if self._stream is not None:
                if hasattr(self._stream, "stop"):
                    self._stream.stop()
                if hasattr(self._stream, "close"):
                    self._stream.close()
        except Exception:
            pass


def night_text_state(age, number=NIGHT_NUMBER):
    """What text to show `age` seconds after night fell.
    Returns (big_text, big_color, big_alpha, big_scale, show_top)."""
    if age < 0:
        return None, None, 0.0, 1.0, False
    if age < NIGHT_TITLE_SEC:
        a = min(1.0, age / 0.4, (NIGHT_TITLE_SEC - age) / 0.4 + 0.0)
        return f"NIGHT {number}", (0.85, 0.9, 1.0), max(0.0, min(1.0, a)), 1.0, False
    if number != 1:                                  # later nights: just the title, then the small label at the top
        return None, None, 0.0, 1.0, True
    a2 = age - NIGHT_TITLE_SEC
    if a2 < HIDE_BIG_SEC:
        return "HIDE!", (1.0, 0.12, 0.1), min(1.0, a2 / 0.15 + 0.4), 1.0, False
    return None, None, 0.0, 1.0, True


def bar_color(level):
    """green -> yellow -> red"""
    level = max(0.0, min(1.0, level))
    return (min(1.0, level * 2.0), min(1.0, (1.0 - level) * 2.0), 0.15)


# --------------------------------------------------------------------------
#  WEREWOLF (night 1)
#  He walks along a small network of waypoints (house units: x, y, z) that was checked against the
#  house's collision grid: yard -> front door -> stairs -> hallway -> bathroom door.  Only the front
#  door gets him inside.  He opens doors himself when they are in his way.
# --------------------------------------------------------------------------
WOLF_NODES = {
    "SPAWN": (0.000, -0.285, 13.889),    # where he appears, out in the yard in front of the house
    "YARD":  (0.000, -0.173, 6.806),
    "PRE":   (0.000,  0.049, 5.833),     # right in front of the main door (outside)
    "IN":    (0.139,  0.049, 4.167),     # just inside the main door
    "L1":    (1.389,  0.049, 4.236),
    "SB":    (2.708,  0.049, 4.167),     # bottom of the stairs
    "S1":    (2.847,  0.493, 3.472),
    "S2":    (2.917,  1.271, 2.222),
    "S3":    (2.917,  2.049, 1.250),
    "ST":    (2.917,  2.493, 0.347),     # top of the stairs
    "ST2":   (2.917,  2.493, -0.056),
    "HE":    (1.944,  2.493, -0.056),    # hallway, in front of the bathroom door
    "HM":    (0.000,  2.493, -0.056),
    "HW":    (-2.500, 2.493, -0.056),    # west end of the hallway
    "BD_IN": (1.944,  2.493, -1.389),    # just inside the bathroom door
    "BIN":   (2.083,  2.493, -2.361),    # inside the bathroom
    "LIV_A": (-1.250, 0.049, 3.750),     # downstairs: the two ends of his waiting walk
    "LIV_B": (-1.250, 0.049, 1.250),
}
WOLF_EDGES = [("SPAWN", "YARD"), ("YARD", "PRE"), ("PRE", "IN"), ("IN", "L1"), ("L1", "SB"), ("SB", "S1"),
              ("S1", "S2"), ("S2", "S3"), ("S3", "ST"), ("ST", "ST2"), ("ST2", "HE"), ("HE", "HM"),
              ("HM", "HW"), ("HE", "BD_IN"), ("BD_IN", "BIN"), ("IN", "LIV_A"), ("LIV_A", "LIV_B")]
# (from node, to node) -> the door he has to open to walk that way
WOLF_GATES = {("PRE", "IN"): "Front door", ("IN", "PRE"): "Front door",
              ("HE", "BD_IN"): "Bathroom door", ("BD_IN", "HE"): "Bathroom door"}


def _wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class WolfAnimator:
    """Idle / Walk / Run / Attack clips of werewolf.glb with a short blend between them."""
    ONCE = ("attack", "die", "roar")        # clips that play once and hold their last frame

    def __init__(self, glb):
        self.glb = glb
        self.clips = {c.name.lower(): c for c in glb.clips}
        for need in ("idle", "walk", "run", "attack", "die"):
            if need not in self.clips:
                raise RuntimeError(f"The werewolf GLB has no '{need}' animation. Found: {[c.name for c in glb.clips]}")
        print("Werewolf animations:", [(c.name, round(c.duration, 2)) for c in glb.clips])
        self.cur, self.t, self.rate = "idle", 0.0, 1.0
        self.prev, self.prev_t, self.blend = None, 0.0, 1.0

    def play(self, name, rate=1.0):
        self.rate = rate
        if name == self.cur:
            return
        self.prev, self.prev_t, self.blend = self.cur, self.t, 0.0
        self.cur, self.t = name, 0.0

    def restart(self, name, rate=1.0):
        """Play a clip from its start again, even when it is already the current one (a second attack)."""
        self.rate = rate
        self.prev, self.prev_t, self.blend = self.cur, self.t, 0.0
        self.cur, self.t = name, 0.0

    def update(self, dt):
        self.t += dt * self.rate
        self.prev_t += dt * self.rate
        self.blend = min(1.0, self.blend + dt / BLEND_TIME)

    def start_now(self, name, rate=1.0, t=0.0):
        """Jump straight into a clip (no blend from the previous one, so no standing / idle frame first)."""
        self.cur, self.t, self.rate = name, t, rate
        self.prev, self.prev_t, self.blend = None, 0.0, 1.0

    def hold(self, name, t):
        """Freeze on one moment of a clip (e.g. the end of Die = lying on the ground)."""
        self.start_now(name, 0.0, t)

    def _sample(self, name, t):
        c = self.clips[name]
        if name in self.ONCE:
            t = min(t, c.duration - 1e-3)
        return self.glb.sample(c, t)

    def pose(self):
        cur = self._sample(self.cur, self.t)
        if self.blend >= 1.0 or self.prev is None:
            return cur
        return blend_poses(self._sample(self.prev, self.prev_t), cur, self.blend)


class Wolf:
    """state: 'patrol' (creeps around, listens, looks) -> 'hunt' (runs at you) -> 'attack' -> caught = True"""

    def __init__(self, col, doors, house_model, glb):
        self.col = col
        self.anim = WolfAnimator(glb)
        by_name = {d.name: d for d in doors}
        self.nodes = {n: (house_model @ np.array([x, y, z, 1.0], np.float32))[:3].astype(np.float64)
                      for n, (x, y, z) in WOLF_NODES.items()}
        self.adj = {n: [] for n in self.nodes}
        for a, b in WOLF_EDGES:
            length = self._hdist_vec(self.nodes[a] - self.nodes[b])
            self.adj[a].append((b, length))
            self.adj[b].append((a, length))
        self.gates = {k: by_name[v] for k, v in WOLF_GATES.items() if v in by_name}
        self.doors = list(doors)
        self.armed = False                    # set by the game once you have talked to ChatGPT: next time he sees you, the chase starts
        self.outside = False                  # set by the game every frame: Courage is out in front of / around the house
        self.reset()

    def reset(self):
        self.active = False
        self.state = "patrol"
        self.caught = False
        self.went_down = False                # True once he has gone back downstairs (it is safe to go up)
        self.dead_t = 0.0                     # seconds since he died (he vanishes a little after his death animation)
        self.pos = self.nodes["SPAWN"].copy()
        self.yaw = math.pi                    # facing -z = toward the front of the house
        self.last = "SPAWN"                   # the waypoint he reached last
        self.route = []                       # waypoints he is walking to
        self.goal = None
        self.gate_wait = 0.0
        self.timer = 0.0
        self.age = 0.0
        self.heard = 0.0
        self.direct = False
        self.replan_t = 0.0
        self.attack_t = 0.0
        self.trail = []                       # where Courage has been (the chase follows it, so he never runs through walls)
        self.trail_t = 0.0
        self.chase_t = 0.0                    # seconds of chase spent outside
        self.exited = False
        self.gy = float(self.pos[1])
        self.blocked_t = 0.0
        # his script after he appears: the front door, the stairs, the hallway, then back down to wait
        self.tasks = [
            ("goto", "PRE"), ("goto", "IN"), ("say", "Werewolf: he is inside the house"),
            ("goto", "ST"), ("goto", "HE"), ("say", "Werewolf: upstairs, in front of the bathroom door"),
            ("look", (0.0, -1.0), WOLF_LOOK_SEC),                  # looks at the bathroom door
            ("goto", "HW"), ("look", (-1.0, 0.0), WOLF_LOOK_SEC),  # walks the hallway
            ("goto", "IN"), ("say", "Werewolf: went back downstairs - he is waiting in the house", "went_down"),
            ("goto", "LIV_A"),
            ("look", (0.0, -1.0), 2.5),                            # then walks up and down the room, waiting
            ("goto", "LIV_B"), ("look", (0.0, 1.0), 2.5),
            ("goto", "LIV_A"), ("look", (0.0, -1.0), 2.5),
            ("loop", 13),
        ]
        self.task_i = 0
        self.anim.cur, self.anim.t, self.anim.prev, self.anim.blend = "idle", 0.0, None, 1.0

    def activate(self):
        """Night has fallen: he appears outside."""
        self.active = True
        self.age = 0.0
        print("Werewolf: appears outside")

    def light_kill(self):
        """the house lights came on: the werewolf dies (night 1)"""
        if self.active and self.state not in ("dead", "attack") and not self.caught:
            self.state, self.dead_t = "dead", 0.0
            print("Werewolf: the house lights killed him")
            return True
        return False

    # ---- small helpers ----
    @staticmethod
    def _hdist_vec(v):
        return math.hypot(float(v[0]), float(v[2]))

    def _hdist(self, p):
        return self._hdist_vec(np.asarray(p, np.float64) - self.pos)

    def _face(self, vec, dt, rate):
        if math.hypot(float(vec[0]), float(vec[2])) < 1e-4:
            return
        diff = _wrap_angle(math.atan2(float(vec[0]), float(vec[2])) - self.yaw)
        self.yaw = _wrap_angle(self.yaw + max(-rate * dt, min(rate * dt, diff)))

    # ---- the waypoint network ----
    def _path(self, a, b):
        dist, prev, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            d, n = heapq.heappop(pq)
            if n == b:
                break
            if d > dist[n]:
                continue
            for m, length in self.adj[n]:
                if d + length < dist.get(m, 1e18):
                    dist[m] = d + length
                    prev[m] = n
                    heapq.heappush(pq, (d + length, m))
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        path.reverse()
        return dist[b], path

    def _plan(self, goal):
        """Route to a waypoint from wherever he is (he may continue forward or turn back along his current edge)."""
        starts = []
        if self.route:
            starts.append(self.route[0])
        if self.last not in starts:
            starts.append(self.last)
        best = None
        for n in starts:
            cost, path = self._path(n, goal)
            cost += self._hdist(self.nodes[n])
            if best is None or cost < best[0]:
                best = (cost, path)
        self.route = best[1]

    def _nearest_node(self, p):
        p = np.asarray(p, np.float64)
        best, best_d = None, 1e18
        for floor_only in (True, False):
            for n, q in self.nodes.items():
                if floor_only and abs(float(q[1]) - float(p[1])) > 1.0:
                    continue
                d = math.hypot(float(q[0] - p[0]), float(q[2] - p[2]))
                if d < best_d:
                    best, best_d = n, d
            if best is not None:
                break
        return best

    def _follow(self, dt, speed):
        """Walk along self.route; opens a door when he stands in front of one. Returns True while he moves."""
        if not self.route:
            return False
        nxt = self.route[0]
        tgt = self.nodes[nxt]
        d = tgt - self.pos
        dh = self._hdist_vec(d)
        door = self.gates.get((self.last, nxt))
        if (door is not None and self._hdist(self.nodes[self.last]) < 0.1
                and door.angle < math.radians(DOOR_OPEN_DEG) * 0.8 and self.gate_wait < 3.0):
            door.press_open()                 # a closed door is in his way: he opens it and waits for it
            self.gate_wait += dt
            self._face(d, dt, WOLF_TURN_WALK)
            return False
        self.gate_wait = 0.0
        step = speed * dt
        if dh <= step:
            self.pos = tgt.copy()
            self.last = self.route.pop(0)
        else:
            self.pos = self.pos + d * (step / dh)     # y follows along, so he climbs the stairs smoothly
        self._face(d, dt, WOLF_TURN_RUN if speed > WOLF_WALK_SPEED * 1.5 else WOLF_TURN_WALK)
        return True

    # ---- senses ----
    def _los(self, cpos):
        a = self.pos + np.array([0.0, 0.8 * WOLF_HEIGHT, 0.0])
        b = np.asarray(cpos, np.float64) + np.array([0.0, 0.22, 0.0])
        v = b - a
        n = max(2, int(np.linalg.norm(v) / 0.06))
        for i in range(1, n):
            q = a + v * (i / n)
            if self.col.solid(float(q[0]), float(q[1]), float(q[2])):
                return False
        return True

    def can_see(self, cpos):
        d = np.asarray(cpos, np.float64) - self.pos
        dh = self._hdist_vec(d)
        if dh > WOLF_SIGHT_RANGE or abs(float(d[1])) > 2.5:
            return False
        if dh > WOLF_SENSE_RADIUS:
            cos_a = (float(d[0]) * math.sin(self.yaw) + float(d[2]) * math.cos(self.yaw)) / dh
            if cos_a < math.cos(math.radians(WOLF_FOV_DEG / 2)):
                return False
        return self._los(cpos)

    # ---- the final chase ----
    def _start_chase(self, reason):
        print(f"Werewolf: {reason} - the chase begins!")
        self.state = "chase"
        self.goal, self.route = None, []
        self.trail, self.trail_t, self.chase_t, self.blocked_t = [], 0.0, 0.0, 0.0
        self.exited = False
        g = self.col.snap(float(self.pos[0]), float(self.pos[2]), float(self.pos[1]) + 0.3)
        self.gy = g if g is not None else float(self.pos[1])

    def _clear(self, a, b):
        """Is the straight line between two points (knee height) free of walls?"""
        a = np.asarray(a, np.float64) + np.array([0.0, 0.3, 0.0])
        b = np.asarray(b, np.float64) + np.array([0.0, 0.3, 0.0])
        v = b - a
        n = max(2, int(np.linalg.norm(v) / 0.06))
        for i in range(1, n):
            q = a + v * (i / n)
            if self.col.solid(float(q[0]), float(q[1]), float(q[2])):
                return False
        return True

    def _chase(self, dt, cpos):
        """Run after Courage along his own footsteps (or straight at him when he is in view). True while moving."""
        c = np.asarray(cpos, np.float64)
        d = c - self.pos
        dh = self._hdist_vec(d)
        if dh < WOLF_ATTACK_RANGE and abs(float(d[1])) < 0.9:
            self.state, self.attack_t = "attack", 0.0
            print("Werewolf: attack!")
            return False
        if self.outside:
            self.exited = True
        if self.exited:
            self.chase_t += dt
            if WOLF_DIES_BY_SUN and self.chase_t >= CHASE_SEC:
                self.state = "dead"
                print("Werewolf: the sun rises - he dies")
                return False
        # leave breadcrumbs
        self.trail_t -= dt
        if self.trail_t <= 0.0:
            self.trail_t = 0.12
            if not self.trail or math.hypot(float(c[0]) - self.trail[-1][0], float(c[2]) - self.trail[-1][2]) > 0.05:
                self.trail.append((float(c[0]), float(c[1]), float(c[2])))
                if len(self.trail) > 600:
                    self.trail.pop(0)
        # where to run to
        if dh < WOLF_SIGHT_RANGE and abs(float(d[1])) < 1.5 and self._clear(self.pos, c):
            tgt = (float(c[0]), float(c[1]), float(c[2]))
        else:
            while self.trail and math.hypot(self.trail[0][0] - float(self.pos[0]), self.trail[0][2] - float(self.pos[2])) < 0.12:
                self.trail.pop(0)
            if self.trail:
                tgt = self.trail[0]
                for k in range(min(len(self.trail) - 1, 8), 0, -1):       # cut corners: the furthest footstep he can see
                    if self._clear(self.pos, self.trail[k]):
                        tgt = self.trail[k]
                        del self.trail[:k]
                        break
            else:
                tgt = (float(c[0]), float(c[1]), float(c[2]))
        vx, vz = tgt[0] - float(self.pos[0]), tgt[2] - float(self.pos[2])
        dist = math.hypot(vx, vz)
        self._face(np.array([vx, 0.0, vz]), dt, WOLF_TURN_RUN)
        if dist < 1e-4:
            return False
        move = min(WOLF_CHASE_SPEED * dt, dist)
        sx, sz = vx / dist * move, vz / dist * move
        hit = self.col.step(self.gy, float(self.pos[0]), float(self.pos[2]), sx, sz)
        if hit is None:                           # something is in his way (a closed door?): open it
            self.blocked_t += dt
            for dr in self.doors:
                if dr.distance(self.pos) < 1.2:
                    dr.press_open()
            if self.blocked_t > 2.0:              # really stuck: just step through
                self.pos[0] += sx
                self.pos[2] += sz
            self.pos[1] += (self.gy - self.pos[1]) * min(1.0, 14.0 * dt)
            return self.blocked_t > 2.0
        self.blocked_t = 0.0
        self.pos[0], self.gy, self.pos[2] = hit
        self.pos[1] += (self.gy - self.pos[1]) * min(1.0, 14.0 * dt)
        return True

    # ---- behaviour ----
    def _start_hunt(self, reason):
        print(f"Werewolf: {reason} - he is running at you!")
        self.state = "hunt"
        self.goal = None
        self.direct = False
        self.replan_t = 0.0

    def _patrol(self, dt):
        """Follow the script. Returns True while he is walking."""
        if self.task_i >= len(self.tasks):
            return False
        t = self.tasks[self.task_i]
        kind = t[0]
        if kind == "goto":
            if self.goal != t[1]:
                self._plan(t[1])
                self.goal = t[1]
            moving = self._follow(dt, WOLF_WALK_SPEED)
            if not self.route and self.last == t[1]:
                self.task_i += 1
                self.goal = None
            return moving
        if kind == "look":
            self.timer += dt
            self._face(np.array([t[1][0], 0.0, t[1][1]]), dt, WOLF_TURN_WALK)
            if self.timer >= t[2]:
                self.timer = 0.0
                self.task_i += 1
            return False
        if kind == "say":
            print(t[1])
            if len(t) > 2:
                setattr(self, t[2], True)
            self.task_i += 1
        elif kind == "loop":
            self.task_i = t[1]
        return False

    def _hunt(self, dt, cpos):
        """Run to Courage: along the waypoints, then straight at him once he is in sight. Returns True while moving."""
        c = np.asarray(cpos, np.float64)
        d = c - self.pos
        dh = self._hdist_vec(d)
        if dh < WOLF_ATTACK_RANGE and abs(float(d[1])) < 0.9:
            self.state, self.attack_t = "attack", 0.0
            print("Werewolf: attack!")
            return False
        if not self.direct and dh < WOLF_SIGHT_RANGE and self._los(cpos):
            self.direct = True
        if self.direct:
            self._face(d, dt, WOLF_TURN_RUN)
            move = min(WOLF_RUN_SPEED * dt, dh)
            if dh > 1e-6:
                self.pos[0] += float(d[0]) / dh * move
                self.pos[2] += float(d[2]) / dh * move
            self.pos[1] += (float(c[1]) - self.pos[1]) * min(1.0, 8.0 * dt)
            return True
        self.replan_t -= dt
        if self.replan_t <= 0.0:
            node = self._nearest_node(c)
            if node != self.goal:
                self._plan(node)
                self.goal = node
            self.replan_t = 0.5
        moving = self._follow(dt, WOLF_RUN_SPEED)
        if not self.route and self.last == self.goal:
            self.direct = True                          # reached the waypoint nearest to Courage: now straight at him
        return moving

    def update(self, dt, cpos, mic_level):
        """cpos = Courage's position (feet), mic_level = the sound bar (0..1)."""
        if not self.active:
            return
        self.age += dt
        moving = False
        if self.state == "patrol":
            if self.age > WOLF_GRACE_SEC:
                reason = "he saw you" if self.can_see(cpos) else None
                self.heard = self.heard + dt if mic_level >= WOLF_HEAR_LEVEL else 0.0
                if reason is None and self.heard >= WOLF_HEAR_TIME:
                    reason = "he heard you"
                if reason and self.armed:
                    self._start_chase(reason)
                elif reason:
                    self._start_hunt(reason)
            if self.state == "patrol":
                moving = self._patrol(dt)
        if self.armed and self.outside and self.state in ("patrol", "hunt"):
            self._start_chase("you went outside")           # you talked to ChatGPT and ran out: the chase
        if self.state == "hunt":
            moving = self._hunt(dt, cpos)
        elif self.state == "chase":
            moving = self._chase(dt, cpos)
        elif self.state == "attack":
            self.attack_t += dt
            self._face(np.asarray(cpos, np.float64) - self.pos, dt, WOLF_TURN_RUN)
            if self.attack_t >= WOLF_CATCH_SEC and not self.caught:
                self.caught = True
                print("Werewolf: YOU LOST")
        if self.state == "dead":
            self.dead_t += dt
            self.anim.play("die", 1.0)
        elif self.state == "attack":
            self.anim.play("attack", 1.0)
        elif moving and self.state == "chase":
            self.anim.play("run", WOLF_CHASE_ANIM_RATE)
        elif moving and self.state == "hunt":
            self.anim.play("run", WOLF_RUN_SPEED / WOLF_RUN_ANIM_REF)
        elif moving:
            self.anim.play("walk", WOLF_WALK_SPEED / WOLF_WALK_ANIM_REF)
        else:
            self.anim.play("idle", 1.0)
        self.anim.update(dt)


# --------------------------------------------------------------------------
#  the computer: a real ChatGPT conversation (OpenAI API), done in a background thread so the game never freezes
# --------------------------------------------------------------------------
def _ease(u):
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a, b, u):
    return a + (b - a) * u


def _angle_lerp(a, b, u):
    d = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + d * u


def _rot_between(u, v):
    """3x3 rotation that turns direction u onto direction v"""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.dot(u, v))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        a = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(u, [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        return 2.0 * np.outer(a, a) - np.eye(3)
    k = np.cross(u, v)
    s = float(np.linalg.norm(k))
    k /= s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    ang = math.atan2(s, c)
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _rot_x3(ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _turn_node(glb, pose, G, i, Rg):
    """turn bone i (and everything below it) by the model-space rotation Rg, around the bone's own joint"""
    T, R, S = pose
    p = glb.parent[i]
    cur = np.asarray(G[i][:3, :3], np.float64)
    cur = cur / np.maximum(np.linalg.norm(cur, axis=0), 1e-9)[None, :]
    if p < 0:
        Pr = np.eye(3)
    else:
        Pr = np.asarray(G[p][:3, :3], np.float64)
        Pr = Pr / np.maximum(np.linalg.norm(Pr, axis=0), 1e-9)[None, :]
    loc = Pr.T @ (Rg @ cur)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = loc
    R[i] = mat_to_trs(m)[1]


def _ik2(glb, pose, a, b, c, target, pole):
    """two-bone IK (shoulder a -> elbow b -> hand c, or hip -> knee -> foot): bends the chain so c lands on target
    (as near as the bones reach); the elbow / knee bends toward `pole`."""
    G = glb.global_mats(*pose)
    pa, pb, pc = (np.asarray(G[k][:3, 3], np.float64) for k in (a, b, c))
    l1, l2 = float(np.linalg.norm(pb - pa)), float(np.linalg.norm(pc - pb))
    tv = np.asarray(target, np.float64) - pa
    d0 = float(np.linalg.norm(tv))
    if d0 < 1e-6:
        return
    dirt = tv / d0
    d = max(abs(l1 - l2) + 1e-3, min(d0, (l1 + l2) * 0.999))
    x = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = math.sqrt(max(l1 * l1 - x * x, 0.0))
    pv = np.asarray(pole, np.float64)
    pv = pv - dirt * float(np.dot(pv, dirt))
    nn = float(np.linalg.norm(pv))
    pv = pv / nn if nn > 1e-6 else np.array([0.0, 0.0, 1.0])
    pb2 = pa + dirt * x + pv * h
    pc2 = pa + dirt * d
    _turn_node(glb, pose, G, a, _rot_between(pb - pa, pb2 - pa))
    G = glb.global_mats(*pose)
    pb_c, pc_c = np.asarray(G[b][:3, 3], np.float64), np.asarray(G[c][:3, 3], np.float64)
    _turn_node(glb, pose, G, b, _rot_between(pc_c - pb_c, pc2 - pb_c))


# --------------------------------------------------------------------------
#  THE DEEP LURKER (night 2): sprints in from the yard, then he is FRIENDLY: fetches the cup, sits, drinks (loop)
# --------------------------------------------------------------------------
class Lurker:
    """states: off -> delay (a split second after O) -> sprint (straight line, no collisions) -> wait (a breath in the kitchen)
    -> to_table (walks to the table) -> reach (leans over, grabs the cup of water) -> to_chair (walks to the left chair, cup in hand)
    -> sit_down (turns round and sits) -> sit (loops forever:  cup on the table -> lifts it -> drinks -> puts it back -> ...)"""

    def __init__(self, house_model, glb):
        self.glb = glb
        self.anim = WolfAnimator(glb)
        self.hm = house_model
        self.nid = {nd.get("name"): i for i, nd in enumerate(glb.nodes)}
        # the route of the sprint: from right in front of the main door, through the doorway, then straight on to the kitchen
        pts = [LURKER_START_HOUSE, WOLF_NODES["IN"], LURKER_KITCHEN_HOUSE]
        self.pts = [self._hw(q) for q in pts]
        self.seg = [math.hypot(float(b[0] - a[0]), float(b[2] - a[2])) for a, b in zip(self.pts, self.pts[1:])]
        self.length = sum(self.seg)
        self.speed = self.length / LURKER_RUN_SEC
        self.start, self.stop = self.pts[0], self.pts[-1]
        self.yaw_run = self._yaw_at(0.0)
        fy = float(self.stop[1])                                   # floor height (world) of the kitchen
        self.table_spot = self._hw((LURKER_TABLE_SPOT_HOUSE[0], 0.0, LURKER_TABLE_SPOT_HOUSE[1])); self.table_spot[1] = fy
        self.side_spot = self._hw((LURKER_CHAIR_SIDE_HOUSE[0], 0.0, LURKER_CHAIR_SIDE_HOUSE[1])); self.side_spot[1] = fy
        self.sit_xz = self._hw((LURKER_SIT_HOUSE[0], 0.0, LURKER_SIT_HOUSE[1]))
        self.seat_world_y = float(self._hw((0.0, LURKER_SEAT_Y_HOUSE, 0.0))[1])
        self.floor_y = fy
        self.cup_table_w = self._hw((CUP_HOUSE_POS[0], CUP_HOUSE_POS[1], CUP_HOUSE_POS[2]))        # bottom of the cup on the table
        self.cup_rest_w = self._hw((LURKER_REST_CUP_HOUSE[0], CUP_HOUSE_POS[1], LURKER_REST_CUP_HOUSE[1]))
        self.cup_h_w = CUP_HEIGHT * HOUSE_SCALE                                                     # cup height in world units
        self.yaw_north = math.atan2(0.0, -1.0)                                                      # facing the table from the south
        self.yaw_sit = math.atan2(LURKER_SEAT_FACE[0], LURKER_SEAT_FACE[1])
        self.lscale, self.lcenter = 1.0, np.zeros(3, np.float32)
        self._idle = [c for c in glb.clips if c.name.lower() == "idle"][0]
        self._G0 = glb.global_mats(*glb.sample(self._idle, 0.0))
        self.set_model(1.0, np.zeros(3, np.float32))
        self.reset()

    # ---- helpers ----
    def _hw(self, q):
        return (self.hm @ np.array([q[0], q[1], q[2], 1.0], np.float32))[:3].astype(np.float64)

    def set_model(self, lscale, lcenter):
        """called once the model has been measured: how big he is drawn and where his bounding box centre is"""
        self.lscale, self.lcenter = float(lscale), np.asarray(lcenter, np.float64)
        self.seat_raw = (self.seat_world_y - self.floor_y) / self.lscale        # height of the seat in his own model units
        self.table_raw = (self.cup_table_w[1] - self.floor_y) / self.lscale     # height of the table top in his model units
        self.cup_raw_h = self.cup_h_w / self.lscale
        # his pelvis when seated -> where his body origin has to stand so that the pelvis sits on the seat
        sp = self._build_sit(self.glb.sample(self._idle, 0.0))
        n = self.nid
        self._sit_T = sp[0][n["Hips"]].copy()                                  # cached: the sitting pose is worked out only once
        self._sit_R = {k: sp[1][n[k]].copy() for k in ("Spine", "Thigh_L", "Shin_L", "Foot_L", "Thigh_R", "Shin_R", "Foot_R",
                                                         "Arm_L", "Forearm_L")}
        G = self.glb.global_mats(*sp)
        hp = np.asarray(G[self.nid["Hips"]][:3, 3], np.float64)
        off = np.array([hp[0] - self.lcenter[0], 0.0, hp[2] - self.lcenter[2]]) * self.lscale
        c, s = math.cos(self.yaw_sit + math.radians(LURKER_MODEL_YAW_DEG)), math.sin(self.yaw_sit + math.radians(LURKER_MODEL_YAW_DEG))
        rot = np.array([c * off[0] + s * off[2], 0.0, -s * off[0] + c * off[2]])      # m_roty
        self.seat_pos = np.array([self.sit_xz[0] - rot[0], self.floor_y, self.sit_xz[2] - rot[2]], np.float64)

    def _l2w(self, p, pos=None, yaw=None):
        pos = self.pos if pos is None else pos
        yaw = (self.yaw if yaw is None else yaw) + math.radians(LURKER_MODEL_YAW_DEG)
        q = (np.asarray(p, np.float64) - self.lcenter) * self.lscale
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([pos[0] + c * q[0] + s * q[2], pos[1] + q[1], pos[2] - s * q[0] + c * q[2]])

    def _w2l(self, w, pos=None, yaw=None):
        pos = self.pos if pos is None else pos
        yaw = (self.yaw if yaw is None else yaw) + math.radians(LURKER_MODEL_YAW_DEG)
        d = np.asarray(w, np.float64) - np.asarray(pos, np.float64)
        c, s = math.cos(yaw), math.sin(yaw)
        q = np.array([c * d[0] - s * d[2], d[1], s * d[0] + c * d[2]])
        return q / self.lscale + self.lcenter

    def _at(self, dist):
        """position and heading after running `dist` along the route"""
        for a, b, sl in zip(self.pts, self.pts[1:], self.seg):
            if dist <= sl or b is self.pts[-1]:
                u = min(1.0, dist / max(sl, 1e-6))
                d = b - a
                return a + d * u, math.atan2(float(d[0]), float(d[2]))
            dist -= sl
        return self.stop.copy(), self.yaw_run

    def _yaw_at(self, dist):
        return self._at(dist)[1]

    def reset(self):
        self.active = False
        self.state = "off"
        self.t = 0.0
        self.pos = self.start.copy()
        self.yaw = self.yaw_run
        self.shake = 0.0
        self.flash = 0.0
        self.passed = False
        self.anim.cur, self.anim.t, self.anim.prev, self.anim.blend = "idle", 0.0, None, 1.0
        self.has_cup = False            # True from the moment he lifts the cup off the table (so the game stops drawing it there)
        self.cup_local = None           # the cup in his own model space (4x4), only while he holds it
        self.cup_blend = 0.0
        self.w_sit = 0.0                # 0 = standing ... 1 = sitting
        self.lean = 0.0
        self.arm_target = None          # where his right hand has to be (model space) or None = just the animation
        self.tilt = 0.0                 # how far the cup / his head are tipped back while drinking (0..1)
        self.sit_t = 0.0                # seconds since he sat down
        self.drinks = 0
        self.song_end = None            # when the song that was playing as he sat down ends (= when the morning comes)
        self.vanish = 0.0               # 0 = there ... 1 = gone (he shrinks away when the sun rises)
        self.vanishing = False
        self._from = self.pos.copy()
        self._from_yaw = self.yaw
        self._cyc_prev = 0.0
        self._clock = 0.0

    def trigger(self):
        if self.active:
            return False
        self.active = True
        self.state = "delay"
        self.t = 0.0
        self.pos = self.start.copy()
        self.yaw = self.yaw_run
        self.passed = False
        self.shake = 1.0
        print("Deep Lurker: JUMPSCARE - he sprints to the kitchen!")
        return True

    def force_sit(self):
        """he is already sitting at the table, drinking in the loop (night 3 starts with him like this, and he stays to the end)"""
        self.active = True
        self.state, self.t, self.sit_t = "sit", 0.0, 0.0
        self.pos = self.seat_pos.copy()
        self.yaw = self.yaw_sit
        self.w_sit, self.has_cup, self.cup_blend = 1.0, True, 1.0
        self.vanishing, self.vanish = False, 0.0
        self._cyc_prev = 0

    def start_vanish(self):
        """the sun rises: he shrinks away (and the cup is back on the table)"""
        if self.active and not self.vanishing:
            self.vanishing = True

    # ---- per-frame behaviour ----
    def _go(self, state):
        self.state, self.t = state, 0.0
        self._from, self._from_yaw = self.pos.copy(), self.yaw

    def _walk_to(self, target, dt, face=None, carrying=False):
        """walk toward target (world x, z); returns True when he is there"""
        d = np.array([target[0] - self.pos[0], target[2] - self.pos[2]])
        dist = float(np.hypot(d[0], d[1]))
        step = LURKER_WALK_SPEED * dt
        if dist <= max(step, 0.01):
            self.pos[0], self.pos[2] = target[0], target[2]
            self.anim.play("idle", 1.0)
            return True
        self.pos[0] += d[0] / dist * step
        self.pos[2] += d[1] / dist * step
        want = math.atan2(d[0], d[1])
        self.yaw = _angle_lerp(self.yaw, want, min(1.0, dt * 9.0))
        self.anim.play("walk", max(0.7, min(1.8, LURKER_WALK_SPEED / LURKER_WALK_ANIM_REF)))
        return False

    def _face(self, yaw, dt, k=7.0):
        self.yaw = _angle_lerp(self.yaw, yaw, min(1.0, dt * k))

    def update(self, dt, player):
        self.shake = max(0.0, self.shake - dt * 1.2)
        self.flash = max(0.0, self.flash - dt * 2.2)
        if not self.active:
            return
        self.anim.update(dt)
        self.t += dt
        self._clock += dt
        if self.vanishing:
            self.vanish = min(1.0, self.vanish + dt / LURKER_VANISH_SEC)
            if self.vanish >= 1.0:
                self.reset()
                return
        st = self.state
        if st == "delay":
            self.anim.play("idle", 1.0)             # he stands right at the door while it swings open
            if self.t >= LURKER_DELAY_SEC:
                self.state, self.t = "sprint", 0.0
        elif st == "sprint":
            u = min(1.0, self.t / LURKER_RUN_SEC)
            self.pos, self.yaw = self._at(u * self.length)             # in through the main entrance, then through walls, furniture, you
            self.anim.play("run", max(0.8, min(2.4, self.speed / LURKER_RUN_ANIM_REF)))
            dist = math.hypot(float(player[0] - self.pos[0]), float(player[2] - self.pos[2]))
            if abs(float(player[1]) - float(self.pos[1])) < 2.0:
                self.shake = max(self.shake, 0.35 + 0.65 * max(0.0, 1.0 - dist / 5.0))
                if dist < 1.0 and not self.passed:
                    self.passed = True                                  # he goes right through you
                    if LURKER_FLASH:
                        self.flash = 1.0
            else:
                self.shake = max(self.shake, 0.35)
            if u >= 1.0:
                self.pos = self.stop.copy()
                self.anim.play("idle", 1.0)
                self._go("wait")
                print("Deep Lurker: arrived in the kitchen - he is friendly")
        elif st == "wait":                                              # a breath, looking at the table
            self.anim.play("idle", 1.0)
            self._face(self.yaw_north, dt, 4.0)
            if self.t >= LURKER_PAUSE_SEC:
                self._go("to_table")
        elif st == "to_table":
            if self._walk_to(self.table_spot, dt):
                self._go("reach")
        elif st == "reach":
            self.anim.play("idle", 1.0)
            self._face(self.yaw_north, dt, 8.0)
            a, b, c = LURKER_REACH_SEC, LURKER_GRAB_SEC, LURKER_PULL_SEC
            if self.t >= a + b + c:
                self._go("to_chair")
        elif st == "to_chair":
            if self._walk_to(self.side_spot, dt, carrying=True):
                self._go("sit_down")
        elif st == "sit_down":
            self.anim.play("idle", 1.0)
            if self.t >= LURKER_SIT_SEC:
                self._go("sit")
                self.sit_t = 0.0
                print("Deep Lurker: sitting - drinking water")
        elif st == "sit":
            self.anim.play("idle", 1.0)
            self.sit_t += dt
            cyc = LURKER_HOLD_SEC + LURKER_LIFT_SEC + LURKER_DRINK_SEC + LURKER_LOWER_SEC
            n = int(self.sit_t // cyc)
            if n != self._cyc_prev:
                self._cyc_prev = n
                self.drinks = n
                print(f"Deep Lurker: sip number {n}")
        self._drive(dt)

    def _drive(self, dt):
        """work out the sitting weight, the lean, where the right hand has to be and where the cup is (all from the state + time)"""
        st, t = self.state, self.t
        nat = None
        self.arm_target = None
        self.tilt = 0.0
        if st in ("off", "delay", "sprint", "wait", "to_table"):
            self.w_sit, self.lean = 0.0, 0.0
            return
        cup_tab = self._w2l(self.cup_table_w + np.array([0.0, 0.5 * self.cup_h_w, 0.0]))      # cup centre on the table (model space)
        carry = np.array(LURKER_CARRY_LOCAL, np.float64)
        if st == "reach":
            a, b, c = LURKER_REACH_SEC, LURKER_GRAB_SEC, LURKER_PULL_SEC
            self.w_sit = 0.0
            if t < a:
                self.lean = LURKER_LEAN * _ease(t / a)
                self.arm_target = ("from_nat", cup_tab, _ease(t / a))
            elif t < a + b:
                self.lean = LURKER_LEAN
                self.arm_target = ("pos", cup_tab)
                self.has_cup = True
                self.cup_blend = _ease((t - a) / b)
            else:
                u = _ease((t - a - b) / c)
                self.lean = LURKER_LEAN * (1.0 - u)
                self.has_cup = True
                self.cup_blend = 1.0
                self.arm_target = ("pos", _lerp(cup_tab, carry, u))
        elif st == "to_chair":
            self.w_sit, self.lean = 0.0, 0.0
            self.has_cup, self.cup_blend = True, 1.0
            self.arm_target = ("pos", carry)
        elif st in ("sit_down", "sit"):
            self.has_cup, self.cup_blend, self.lean = True, 1.0, 0.0
            if st == "sit_down":
                u = min(1.0, t / LURKER_SIT_SEC)
                e = _ease(u)
                self.w_sit = e
                self.pos = _lerp(self._from, self.seat_pos, e)
                self.yaw = _angle_lerp(self._from_yaw, self.yaw_sit, _ease(min(1.0, u * 1.6)))
                rest = self._rest_local()
                self.arm_target = ("pos", _lerp(carry, rest, _ease((u - 0.35) / 0.65)))
            else:
                self.w_sit = 1.0
                self.pos = self.seat_pos.copy()
                self.yaw = self.yaw_sit
                rest = self._rest_local()
                mouth = np.array(LURKER_MOUTH_LOCAL, np.float64)
                H, L, D, W = LURKER_HOLD_SEC, LURKER_LIFT_SEC, LURKER_DRINK_SEC, LURKER_LOWER_SEC
                tc = self.sit_t % (H + L + D + W)
                if tc < H:
                    tgt, tilt = rest, 0.0
                elif tc < H + L:
                    u = (tc - H) / L
                    tgt = _lerp(rest, mouth, _ease(u)) + np.array([0.0, 0.10 * math.sin(math.pi * u), 0.0])
                    tilt = _ease((u - 0.35) / 0.65)
                elif tc < H + L + D:
                    u = (tc - H - L) / D
                    tgt = mouth + np.array([0.0, 0.015 * math.sin(u * 14.0), 0.0])
                    tilt = 1.0
                else:
                    u = (tc - H - L - D) / W
                    tgt = _lerp(mouth, rest, _ease(u)) + np.array([0.0, 0.10 * math.sin(math.pi * u), 0.0])
                    tilt = 1.0 - _ease(u / 0.6)
                self.tilt = tilt
                self.arm_target = ("pos", tgt)

    def _rest_local(self):
        """the cup standing on the table in front of the chair, as his hand would hold it (model space)"""
        return self._w2l(self.cup_rest_w + np.array([0.0, 0.5 * self.cup_h_w, 0.0]), self.seat_pos, self.yaw_sit)

    def _build_sit(self, pose):
        """(done once) the sitting pose worked out from `pose`: pelvis down onto the seat, thighs forward, feet hanging,
        left hand on the lap.  Returns it as (T, R, S)."""
        glb, n = self.glb, self.nid
        T0, R0, S0 = (x.copy() for x in pose)
        sp = (T0, R0, S0)
        G = glb.global_mats(*sp)
        hips = n["Hips"]
        hp = np.asarray(G[hips][:3, 3], np.float64)
        want = np.array([hp[0], self.seat_raw + LURKER_SIT_HIP_LIFT, hp[2]])
        par = glb.parent[hips]
        Pr = np.asarray(G[par][:3, :3], np.float64) if par >= 0 else np.eye(3)
        T0[hips] = T0[hips] + (Pr.T @ (want - hp)).astype(np.float32)
        G = glb.global_mats(*sp)
        if LURKER_SIT_RECLINE:
            _turn_node(glb, sp, G, n["Spine"], _rot_x3(-math.radians(LURKER_SIT_RECLINE)))
            G = glb.global_mats(*sp)
        hz = float(G[hips][:3, 3][2])
        for side, sx in (("L", 1.0), ("R", -1.0)):
            th, sh, ft = n["Thigh_" + side], n["Shin_" + side], n["Foot_" + side]
            hj = np.asarray(G[th][:3, 3], np.float64)
            foot = np.array([hj[0] + sx * LURKER_SIT_FOOT_SPREAD, LURKER_SIT_FOOT_Y, hj[2] + LURKER_SIT_FOOT_FWD])
            _ik2(glb, sp, th, sh, ft, foot, (sx * 0.15, 1.0, 0.5))
            # keep the feet flat (the IK turned them with the shin)
            G = glb.global_mats(*sp)
            G0 = self._G0
            for k in (ft,):
                cur = np.asarray(G[k][:3, :3], np.float64)
                tgt = np.asarray(G0[k][:3, :3], np.float64)
                _turn_node(glb, sp, G, k, tgt @ np.linalg.inv(cur))
                G = glb.global_mats(*sp)
        # left hand rests on the left thigh
        ua, fa, ha = n["Arm_L"], n["Forearm_L"], n["Hand_L"]
        tj = np.asarray(G[n["Thigh_L"]][:3, 3], np.float64)
        _ik2(glb, sp, ua, fa, ha, tj + np.array(LURKER_SIT_LHAND_OFF), (0.8, -0.3, -0.6))
        return sp

    def _sit_pose(self, pose, w):
        """blend the (cached) sitting pose into `pose` with weight w (0 = standing, 1 = sitting)"""
        if w <= 0.0:
            return
        n = self.nid
        sp = tuple(x.copy() for x in pose)
        sp[0][n["Hips"]] = self._sit_T
        for k, q in self._sit_R.items():
            sp[1][n[k]] = q
        bp = blend_poses(pose, sp, w) if w < 1.0 else sp
        for dst, srcarr in zip(pose, bp):
            dst[...] = srcarr

    def pose(self):
        """the pose to draw this frame: the animation, plus (from the moment he goes for the cup) the sitting / arm / head work"""
        T, R, S = self.anim.pose()
        pose = (T.copy(), R.copy(), S.copy())
        n = self.nid
        glb = self.glb
        self.cup_local = None
        if self.state not in ("reach", "to_chair", "sit_down", "sit"):
            return pose
        if self.w_sit > 0.0:
            self._sit_pose(pose, self.w_sit)
        G = glb.global_mats(*pose)
        if self.lean > 0.0:
            _turn_node(glb, pose, G, n["Spine"], _rot_x3(math.radians(LURKER_LEAN_DEG) * self.lean))
            G = glb.global_mats(*pose)
            _turn_node(glb, pose, G, n["Chest"], _rot_x3(math.radians(LURKER_LEAN_DEG * 0.6) * self.lean))
            G = glb.global_mats(*pose)
        if self.tilt > 0.0:
            for nm, k in (("Neck", 0.4), ("Head", 0.6)):
                _turn_node(glb, pose, G, n[nm], _rot_x3(-math.radians(LURKER_HEAD_TILT_DEG) * self.tilt * k))
                G = glb.global_mats(*pose)
        hand = None
        if self.arm_target is not None:
            kind = self.arm_target[0]
            ua, fa, ha = n["Arm_R"], n["Forearm_R"], n["Hand_R"]
            nat = np.asarray(G[ha][:3, 3], np.float64)
            tgt = np.asarray(self.arm_target[1], np.float64)
            if kind == "from_nat":
                tgt = _lerp(nat, tgt, self.arm_target[2])
            _ik2(glb, pose, ua, fa, ha, tgt, (-1.0, -0.45, -0.5))
            G = glb.global_mats(*pose)
            hand = np.asarray(G[ha][:3, 3], np.float64)
        if self.has_cup:
            centre = hand if hand is not None else self._w2l(self.cup_table_w)
            if self.cup_blend < 1.0:
                tab = self._w2l(self.cup_table_w + np.array([0.0, 0.5 * self.cup_h_w, 0.0]))
                centre = _lerp(tab, centre, self.cup_blend)
            m = np.eye(4, dtype=np.float32)
            m[:3, :3] = _rot_x3(-math.radians(LURKER_CUP_TILT_DEG) * self.tilt)
            m[:3, 3] = centre + np.array(LURKER_CUP_IN_HAND)
            self.cup_local = m
        return pose


class Blind:
    """NIGHT 3 BOSS.  roar (he screams) -> chase (he runs after you) -> attack (claw) ...
    After you have run for BLIND_TIRE_RUN_SEC seconds he is TIRED: he stops, then creeps. A shot at a tired Blind takes one heart
    (he reels for a moment, then runs again). No hearts left = dead.  He follows your footsteps, so he can chase you through the
    whole house, down the stairs, through the basement and out of the cellar door, and he opens the doors that are in his way."""

    def __init__(self, glb, start_world, col, doors):
        self.anim = WolfAnimator(glb)            # his GLB has Idle / Walk / Run / Attack / Roar / Die
        self.col = col
        self.doors = list(doors)                 # doors + the outside cellar hatch
        self.loop = []                           # the way he walks around the house when the door is shut (world x, z points; set by the game)
        self.start = np.array(start_world, np.float32)
        self.has_roar = "roar" in self.anim.clips
        self.roar_len = float(self.anim.clips["roar"].duration) if self.has_roar else 2.0
        self.reset()

    def reset(self):
        self.active = False
        self.state = "off"                       # off / roar / chase / attack / tired / stagger / dead
        self.pos = self.start.copy()
        self.yaw = math.pi
        self.gy = float(self.start[1])
        self.hp = BLIND_HEARTS
        self.caught = False                      # he took your last heart
        self.t = 0.0                             # seconds in the current state
        self.run_t = 0.0                         # how long you have been running (0 .. BLIND_TIRE_RUN_SEC)
        self.lit_t = 0.0                         # how long your flashlight has been on his face (0 .. BLIND_LIGHT_HOLD_SEC): then he is in pain
        self.pain_event = False                  # True for one moment when the light starts to hurt him (the game plays his scream)
        self.stuck_t = 0.0                       # how long he has been standing stuck / too far away (he is never lost)
        self.loop_i, self.prowl_stuck = 0, 0.0   # which point of the way around the house he walks to / how long he has been stuck on the way
        self.far_t = 0.0
        self.gap_t = 0.0                         # how long he has been on another floor than you
        self.claw_done = False
        self.trail, self.trail_t, self.blocked_t = [], 0.0, 0.0
        self.anim.cur, self.anim.t, self.anim.prev, self.anim.blend = "idle", 0.0, None, 1.0

    @property
    def can_be_shot(self):
        if not self.active or self.caught:
            return False
        if BLIND_HIT_ONLY_WHEN_TIRED:
            return self.state == "tired"
        return self.state in ("chase", "attack", "tired")

    def appear(self):
        """The front door opened with the gun in your hands: he is outside and screams."""
        if self.active:
            return
        self.active = True
        self.state, self.t = "roar", 0.0
        self.pos = self.start.copy()
        self.yaw = math.pi                       # facing the house
        g = self.col.snap(float(self.pos[0]), float(self.pos[2]), float(self.pos[1]) + 0.3)
        self.gy = g if g is not None else float(self.pos[1])
        self.pos[1] = self.gy
        self.trail, self.trail_t, self.blocked_t, self.run_t = [], 0.0, 0.0, 0.0
        self.anim.start_now("roar" if self.has_roar else "idle", 1.0)
        print("The Blind: screams - the fight begins!")

    def hurt(self):
        """One shot hit him. Returns 'dead' / 'hit' / 'miss'."""
        if not self.can_be_shot:
            return "miss"
        self.hp -= 1
        self.run_t = 0.0
        self.lit_t = 0.0
        if self.hp <= 0:
            self.hp, self.state, self.t = 0, "dead", 0.0
            self.anim.play("die", 1.0)
            print("The Blind is dead")
            return "dead"
        self.state, self.t = "stagger", 0.0
        self.anim.play("idle", 1.0)
        print(f"The Blind lost a heart ({self.hp} left)")
        return "hit"

    def lit_by(self, tp, td):
        """Is the flashlight (at tp, pointing along td) shining on his face? Close enough, pointing at him, his face turned toward you, nothing in between."""
        head = np.asarray(self.pos, np.float64) + np.array([0.0, BLIND_LIGHT_HEAD * BLIND_HEIGHT, 0.0])
        a = np.asarray(tp, np.float64)
        v = head - a
        dist = float(np.linalg.norm(v))
        if dist < 0.05 or dist > BLIND_LIGHT_RANGE:
            return False
        if float(np.dot(v / dist, np.asarray(td, np.float64))) < math.cos(math.radians(BLIND_LIGHT_CONE_DEG)):
            return False
        fwd = np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)])          # where his face looks
        to_light = np.array([-v[0], 0.0, -v[2]])
        hn = float(np.linalg.norm(to_light))
        if hn > 1e-6 and float(np.dot(fwd, to_light / hn)) < 0.3:               # his back is turned: no light on his face
            return False
        n = max(2, int(dist / 0.06))
        for i in range(1, n):
            q = a + v * (i / n)
            if self.col.solid(float(q[0]), float(q[1]), float(q[2])):
                return False
        return True

    def visible_from(self, player):
        """Is there a clear line between your eyes and his chest (walls and closed doors block it)?"""
        a = np.asarray(player, np.float64) + np.array([0.0, 0.3, 0.0])
        b = np.asarray(self.pos, np.float64) + np.array([0.0, 0.5 * BLIND_HEIGHT, 0.0])
        v = b - a
        n = max(2, int(np.linalg.norm(v) / 0.06))
        for i in range(1, n):
            q = a + v * (i / n)
            if self.col.solid(float(q[0]), float(q[1]), float(q[2])):
                return False
        return True

    # ---- helpers ----
    def _face(self, vec, dt, rate):
        if math.hypot(float(vec[0]), float(vec[2])) < 1e-4:
            return
        diff = _wrap_angle(math.atan2(float(vec[0]), float(vec[2])) - self.yaw)
        self.yaw = _wrap_angle(self.yaw + max(-rate * dt, min(rate * dt, diff)))

    def _clear(self, a, b):
        a = np.asarray(a, np.float64) + np.array([0.0, 0.3, 0.0])
        b = np.asarray(b, np.float64) + np.array([0.0, 0.3, 0.0])
        v = b - a
        n = max(2, int(np.linalg.norm(v) / 0.06))
        for i in range(1, n):
            q = a + v * (i / n)
            if self.col.solid(float(q[0]), float(q[1]), float(q[2])):
                return False
        return True

    def _crumbs(self, dt, c):
        """Remember where you have been: he follows your footsteps, so he never runs through walls."""
        self.trail_t -= dt
        if self.trail_t <= 0.0:
            self.trail_t = 0.12
            if not self.trail or math.hypot(float(c[0]) - self.trail[-1][0], float(c[2]) - self.trail[-1][2]) > 0.05:
                self.trail.append((float(c[0]), float(c[1]), float(c[2])))
                if len(self.trail) > 1500:
                    self.trail.pop(0)

    def _come_back(self, c, gap=None, same_floor=False):
        """He got lost (stuck, far away, or not following you to another floor): he shows up on YOUR footsteps a few steps behind you and chases again."""
        gap = BLIND_LOST_RETURN_DIST if gap is None else gap
        self.stuck_t = self.far_t = 0.0
        for k in range(len(self.trail) - 1, -1, -1):
            q = self.trail[k]
            if same_floor and abs(q[1] - float(c[1])) > 0.5:
                continue
            if math.hypot(q[0] - float(c[0]), q[2] - float(c[2])) >= gap:
                self.pos = np.array([q[0], q[1], q[2]], np.float32)
                self.gy = float(q[1])
                del self.trail[:k + 1]
                print("The Blind found his way back to you")
                return
        if same_floor:
            return
        if self.trail:                           # no footstep that far behind you: the oldest one he still has (closer to you than he is)
            q = self.trail[0]
            if math.hypot(q[0] - float(c[0]), q[2] - float(c[2])) < math.hypot(float(self.pos[0]) - float(c[0]), float(self.pos[2]) - float(c[2])):
                self.pos = np.array([q[0], q[1], q[2]], np.float32)
                self.gy = float(q[1])
                del self.trail[:1]
                print("The Blind found his way back to you")

    def _run_after(self, dt, c, speed):
        """Move toward you at `speed`: straight at you when he can see you, otherwise along your footsteps. True while he moves."""
        d = c - self.pos
        dh = math.hypot(float(d[0]), float(d[2]))
        if dh < BLIND_SIGHT_RANGE and abs(float(d[1])) < 1.5 and self._clear(self.pos, c):
            tgt = (float(c[0]), float(c[1]), float(c[2]))
        else:
            while self.trail and math.hypot(self.trail[0][0] - float(self.pos[0]), self.trail[0][2] - float(self.pos[2])) < 0.12:
                self.trail.pop(0)
            if self.trail:
                tgt = self.trail[0]
                for k in range(min(len(self.trail) - 1, 8), 0, -1):       # cut corners: the furthest footstep he can see
                    if self._clear(self.pos, self.trail[k]):
                        tgt = self.trail[k]
                        del self.trail[:k]
                        break
            else:
                tgt = (float(c[0]), float(c[1]), float(c[2]))
        vx, vz = tgt[0] - float(self.pos[0]), tgt[2] - float(self.pos[2])
        dist = math.hypot(vx, vz)
        self._face(np.array([vx, 0.0, vz]), dt, WOLF_TURN_RUN)
        if dist < 1e-4:
            return False
        move = min(speed * dt, dist)
        sx, sz = vx / dist * move, vz / dist * move
        hit = self.col.step(self.gy, float(self.pos[0]), float(self.pos[2]), sx, sz)
        if hit is None:                          # something is in his way (a closed door / the cellar door?): open it
            self.blocked_t += dt
            for dr in self.doors:
                try:
                    if dr.distance(self.pos) < 1.2:
                        dr.press_open()
                except Exception:
                    pass
            if self.blocked_t > 0.7:             # really stuck: just step through
                self.pos[0] += sx
                self.pos[2] += sz
                g = self.col.snap(float(self.pos[0]), float(self.pos[2]), self.gy + 0.3)
                if g is not None:
                    self.gy = g
            self.pos[1] += (self.gy - self.pos[1]) * min(1.0, 14.0 * dt)
            return self.blocked_t > 0.7
        self.blocked_t = 0.0
        self.pos[0], self.gy, self.pos[2] = hit
        self.pos[1] += (self.gy - self.pos[1]) * min(1.0, 14.0 * dt)
        return True

    def _prowl(self, dt):
        """The door is shut and you are inside: he walks around the house (never through walls, never opens a door)."""
        tx, tz = self.loop[self.loop_i]
        vx, vz = tx - float(self.pos[0]), tz - float(self.pos[2])
        dist = math.hypot(vx, vz)
        if dist < 0.4:
            self.loop_i, self.prowl_stuck = (self.loop_i + 1) % len(self.loop), 0.0
            return
        self._face(np.array([vx, 0.0, vz]), dt, WOLF_TURN_WALK)
        move = min(BLIND_PROWL_SPEED * dt, dist)
        hit = self.col.step(self.gy, float(self.pos[0]), float(self.pos[2]), vx / dist * move, vz / dist * move)
        if hit is None or math.hypot(hit[0] - float(self.pos[0]), hit[2] - float(self.pos[2])) < move * 0.3:
            self.prowl_stuck += dt
            self.anim.play("idle", 1.0)
            if self.prowl_stuck > 0.8:           # something is in the way: go on to the next point
                self.loop_i, self.prowl_stuck = (self.loop_i + 1) % len(self.loop), 0.0
        else:
            self.pos[0], self.gy, self.pos[2] = hit
            self.pos[1] += (self.gy - self.pos[1]) * min(1.0, 14.0 * dt)
            self.prowl_stuck = 0.0
            self.anim.play("run", max(0.3, BLIND_PROWL_SPEED / BLIND_RUN_ANIM_REF))

    def update(self, dt, player, p_running=False, torch=None, sheltered=False):
        """player = Courage's feet; p_running = he is running right now. Returns "claw" the moment the Blind's claw lands on you."""
        self.anim.update(dt)
        if not self.active or self.state == "dead":
            return None
        self.t += dt
        c = np.asarray(player, np.float64)
        d = c - self.pos
        dh = math.hypot(float(d[0]), float(d[2]))
        self._crumbs(dt, c)
        if BLIND_DEBUG and time.perf_counter() - getattr(self, "_dbg", 0.0) > 1.0:
            self._dbg = time.perf_counter()
            print(f"BLIND {self.state} pos={self.pos.round(2)} dy={float(d[1]):.2f} dh={dh:.2f} trail={len(self.trail)} stuck={self.stuck_t:.1f} gap={self.gap_t:.1f} sheltered={sheltered}")
        ev = None
        if self.caught:                          # you are down: he stands over you
            self._face(d, dt, WOLF_TURN_RUN)
            self.anim.play("idle", 1.0)
            return None
        # THE FLASHLIGHT: torch = (position, direction) of the lit flashlight, or None. On his face = pain: he stops and you can shoot him
        lit = torch is not None and self.state in ("chase", "attack", "tired") and self.lit_by(torch[0], torch[1])
        self.lit_t = min(BLIND_LIGHT_HOLD_SEC + 0.2, self.lit_t + dt) if lit else max(0.0, self.lit_t - 2.0 * dt)
        if self.state in ("chase", "attack") and self.lit_t >= BLIND_LIGHT_HOLD_SEC:
            self.state, self.t = "tired", 0.0
            self.anim.restart("roar" if self.has_roar else "idle", 1.0)        # he screams in pain
            self.pain_event = True
            print("The flashlight is on his face - he is in PAIN: shoot him!")
        elif self.state == "tired" and lit:
            self.t = 0.0                         # while the light stays on his face he cannot move
        # THE DOOR IS SHUT AND YOU ARE INSIDE: he cannot get in, so he walks around the house
        if BLIND_PROWL_ENABLED and self.loop:
            if sheltered and self.state == "chase":
                self.state, self.t, self.prowl_stuck = "prowl", 0.0, 0.0
                self.loop_i = min(range(len(self.loop)), key=lambda i: math.hypot(self.loop[i][0] - float(self.pos[0]), self.loop[i][1] - float(self.pos[2])))
                print("The door is shut - the Blind walks around the house")
            elif not sheltered and self.state == "prowl":
                self.state, self.t = "chase", 0.0
                print("The Blind found a way in / saw you again")
        if self.state == "prowl":
            self._prowl(dt)
            return None
        if self.state == "roar":
            self._face(d, dt, WOLF_TURN_WALK)
            self.anim.play("roar" if self.has_roar else "idle", 1.0)
            if self.t >= self.roar_len:
                self.state, self.t = "chase", 0.0
            return None
        if self.state == "stagger":
            self._face(d, dt, WOLF_TURN_WALK)
            self.anim.play("idle", 1.0)
            if self.t >= BLIND_STAGGER_SEC:
                self.state, self.t, self.run_t = "chase", 0.0, 0.0
            return None
        if self.state == "attack":
            self._face(d, dt, WOLF_TURN_RUN)
            if not self.claw_done and self.t >= BLIND_CLAW_T:
                self.claw_done = True
                if dh < BLIND_CLAW_REACH and abs(float(d[1])) < 1.0:
                    ev = "claw"
            if self.t >= BLIND_ATTACK_SEC:
                self.state, self.t = "chase", 0.0
            return ev
        # chase / tired
        tired = self.state == "tired"
        if not tired:
            if BLIND_TIRE_BY_RUNNING:
                self.run_t = (self.run_t + dt) if p_running else max(0.0, self.run_t - dt * BLIND_TIRE_DECAY)
                if self.run_t >= BLIND_TIRE_RUN_SEC:
                    self.state, self.t, tired = "tired", 0.0, True
                    print("The Blind is TIRED - shoot him!")
        elif self.t >= BLIND_TIRED_SEC:
            self.state, self.t, self.run_t, tired = "chase", 0.0, 0.0, False
            print("The Blind caught his breath")
        if dh < BLIND_ATTACK_RANGE and abs(float(d[1])) < 0.9 and not tired:
            self.state, self.t, self.claw_done = "attack", 0.0, False
            self.anim.restart("attack", 1.0)
            return None
        if tired:
            if self.t < BLIND_TIRED_STOP_SEC:
                self._face(d, dt, WOLF_TURN_WALK)
                self.anim.play("roar" if self.has_roar else "idle", 1.0)       # stopped and screaming in pain
            elif self._run_after(dt, c, BLIND_TIRED_SPEED):
                self.anim.play("walk", max(0.3, BLIND_TIRED_SPEED / BLIND_WALK_ANIM_REF))
            else:
                self.anim.play("idle", 1.0)
        else:
            if self._run_after(dt, c, BLIND_RUN_SPEED):
                self.anim.play("run", BLIND_RUN_SPEED / BLIND_RUN_ANIM_REF)
                self.stuck_t = 0.0
            else:
                self.anim.play("idle", 1.0)
                self.stuck_t += dt
            self.far_t = (self.far_t + dt) if dh > BLIND_LOST_DIST else 0.0
            if self.stuck_t > BLIND_LOST_SEC or self.far_t > BLIND_LOST_SEC:
                self._come_back(c)
            # on another floor than you (you went down to the basement / up the stairs) for a while: he shows up on your footsteps, same floor
            self.gap_t = (self.gap_t + dt) if (abs(float(d[1])) > BLIND_FLOOR_GAP and (dh < BLIND_LOST_DIST)) else 0.0
            if self.gap_t > BLIND_FLOOR_SEC:
                self.gap_t = 0.0
                self._come_back(c, gap=BLIND_FLOOR_RETURN, same_floor=True)
        return None


def make_scare_sound():
    """A loud jumpscare sting made out of noise + a low boom + a screech (no sound file needed)."""
    try:
        info = pygame.mixer.get_init()
        if not info:
            return None
        fr, _fmt, ch = info
        n = int(fr * 1.6)
        t = np.arange(n, dtype=np.float64) / fr
        rng = np.random.default_rng(7)
        boom = np.sin(2 * np.pi * (90.0 * np.exp(-t * 2.2) + 28.0) * t) * np.exp(-t * 2.6)
        noise = rng.uniform(-1.0, 1.0, n) * np.exp(-t * 5.0)
        screech = (np.sin(2 * np.pi * (880.0 + 60.0 * np.sin(t * 38.0)) * t)
                   + np.sin(2 * np.pi * (932.0 + 75.0 * np.sin(t * 45.0)) * t)
                   + 0.6 * np.sin(2 * np.pi * (1318.0 + 50.0 * np.sin(t * 52.0)) * t)) * np.exp(-t * 2.4)
        w = 0.9 * boom + 0.7 * noise + 0.28 * screech
        w[:int(fr * 0.004)] *= np.linspace(0.0, 1.0, int(fr * 0.004))
        w = np.tanh(w * 1.8)
        w = (w / max(1e-6, float(np.abs(w).max())) * 32000).astype(np.int16)
        arr = np.ascontiguousarray(np.stack([w] * ch, axis=1)) if ch > 1 else w
        snd = pygame.sndarray.make_sound(arr)
        snd.set_volume(LURKER_SCARE_VOLUME)
        return snd
    except Exception as e:
        print(f"(couldn't make the jumpscare sound: {e})")
        return None


def make_hit_sound():
    """A short low thud for when the Blind's claw lands on you (no sound file needed)."""
    try:
        info = pygame.mixer.get_init()
        if not info:
            return None
        fr, _fmt, ch = info
        n = int(fr * 0.45)
        t = np.arange(n, dtype=np.float64) / fr
        rng = np.random.default_rng(3)
        w = np.sin(2 * np.pi * (140.0 * np.exp(-t * 9.0) + 45.0) * t) * np.exp(-t * 7.0) + 0.45 * rng.uniform(-1.0, 1.0, n) * np.exp(-t * 30.0)
        w[:int(fr * 0.003)] *= np.linspace(0.0, 1.0, int(fr * 0.003))
        w = np.tanh(w * 1.6)
        w = (w / max(1e-6, float(np.abs(w).max())) * 30000).astype(np.int16)
        arr = np.ascontiguousarray(np.stack([w] * ch, axis=1)) if ch > 1 else w
        snd = pygame.sndarray.make_sound(arr)
        snd.set_volume(1.0)
        return snd
    except Exception as e:
        print(f"(couldn't make the hit sound: {e})")
        return None


class ChatClient:
    def __init__(self):
        self.msgs = []             # [(role, text)]  role = "user" | "assistant" | "error"
        self.input = ""            # what you are typing
        self.busy = False          # waiting for ChatGPT's answer
        self.version = 0           # goes up whenever the message list changes
        self.warned = False
        self.model_override = None
        self.lights_signal = False  # ChatGPT answered with the hidden [LIGHTS_ON] tag: the game turns the house lights on
        self.has_flashlight = False  # set by the game: Courage already holds the flashlight
        self.game_state = ""       # set by the game every frame: where Courage is, the night, the flashlight (the AI gets it with each question)
        self.searching = False     # the computer is "searching" (a question about the Blind): scripted lines, no API call
        self._pending = []         # [(time, role, text)] lines the computer will say a little later
        self._lock = threading.Lock()
        self._done = []
        self.key = self._load_key()

    @staticmethod
    def _load_key():
        key = ""
        try:                                   # the key file wins ...
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), CHAT_KEY_FILE), encoding="utf-8-sig") as fh:
                key = fh.read().strip().strip('"').strip("'")
        except OSError:
            pass
        if not key:                            # ... then the environment variable
            key = os.environ.get("OPENAI_API_KEY", "").strip()
        return key

    def _target(self):
        """(url, model). A Groq key (gsk_...) automatically goes to Groq even if the URL above was left on OpenAI."""
        url, model = CHAT_API_URL, CHAT_MODEL
        if self.key.startswith("gsk_") and "api.openai.com" in url:
            url = "https://api.groq.com/openai/v1/chat/completions"
            if model.startswith("gpt-"):
                model = "llama-3.1-8b-instant"
        return url, model

    NO_KEY = ("No API key found. Create a file called openai_key.txt next to courage_game.py with your OpenAI API key "
              "inside (or set the OPENAI_API_KEY environment variable) and restart the game.")

    def _add(self, role, text):
        self.msgs.append((role, text))
        self.version += 1

    def on_open(self):
        if not self.key and not self.warned:
            self.warned = True
            self._add("error", self.NO_KEY)

    def send(self, text):
        """Returns True if the message was accepted (False = empty, or still waiting for the last answer)."""
        text = text.strip()
        if not text or self.busy:
            return False
        self._add("user", text)
        low = text.lower()
        if not self.key:
            self._add("error", self.NO_KEY)
            return True
        self.busy = True
        history = [{"role": r, "content": t} for r, t in self.msgs if r in ("user", "assistant")][-CHAT_HISTORY:]
        threading.Thread(target=self._worker, args=(history, self.game_state), daemon=True).start()
        return True

    def _post_once(self, url, model, messages):
        body = json.dumps({"model": model, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers())
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
        return (data["choices"][0]["message"].get("content") or "").strip()

    def _post(self, url, model, messages):
        text = self._post_once(url, model, messages)
        if not text:             # the AI said nothing (it happens on "thanks!!": nothing to answer): ask once more, telling it to reply
            nudge = {"role": "system", "content": "Your last answer was empty. Always reply with one short, friendly sentence in character, even to thanks or small talk."}
            text = self._post_once(url, model, messages + [nudge])
        return text or EMPTY_ANSWER_FALLBACK        # still nothing: a short friendly line (never an empty message, never an error)

    def _headers(self):
        return {"Content-Type": "application/json", "Authorization": "Bearer " + self.key,
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (CourageGame)"}     # some servers (Groq / Cloudflare) refuse Python's default User-Agent

    def _usable_models(self, url):
        """Ask the server which models this key may use (GET .../models) and keep the chat ones, best first."""
        req = urllib.request.Request(url.split("/chat/completions")[0] + "/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            ids = [m["id"] for m in json.loads(r.read().decode("utf-8"))["data"]]
        bad = ("whisper", "guard", "tts", "orpheus", "embed", "moderation", "safeguard", "dall", "image", "transcribe", "audio")
        ids = [i for i in ids if not any(b in i.lower() for b in bad)]
        prefer = ("llama-3.3-70b", "llama-3.1-8b", "gpt-oss-20b", "gpt-oss-120b", "llama-4", "qwen", "kimi", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4o")
        ids.sort(key=lambda i: next((k for k, p in enumerate(prefer) if p in i.lower()), len(prefer)))
        return ids

    def _worker(self, history, state=""):
        _sys = CHAT_SYSTEM_PROMPT
        messages = ([{"role": "system", "content": _sys}] if _sys else []) + history
        url, model = self._target()
        model = self.model_override or model
        host = url.split("/")[2] if "//" in url else url
        try:
            try:
                out = ("assistant", self._post(url, model, messages))
            except urllib.error.HTTPError as e:
                if e.code not in (400, 403, 404):
                    raise
                # the model name is not allowed for this key: look up the ones that are, and use the first
                raw = e.read().decode("utf-8", "replace")
                e.body_text = raw
                if "model" not in raw.lower():
                    raise
                models = [m for m in self._usable_models(url) if m != model]
                if not models:
                    raise
                last = None
                for m in models[:4]:
                    try:
                        out = ("assistant", self._post(url, m, messages))
                        self.model_override = m
                        print(f"Chat: model '{model}' is not available for this key - using '{m}' instead")
                        break
                    except urllib.error.HTTPError as e2:
                        last = e2
                else:
                    raise last
        except urllib.error.HTTPError as e:
            raw = getattr(e, "body_text", "")
            try:
                raw = raw or e.read().decode("utf-8", "replace")
                why = json.loads(raw)["error"]["message"]
            except Exception:
                why = (raw.strip()[:200] or str(e.reason))
            out = ("error", f"API error {e.code} from {host} (model {model}): {why}")
        except Exception as e:
            out = ("error", f"Could not reach {host}: {e}")
        with self._lock:
            self._done.append(out)

    def poll(self):
        """Call every frame: moves finished answers into the conversation."""
        if self._pending:
            now = time.perf_counter()
            while self._pending and self._pending[0][0] <= now:
                _, role, text = self._pending.pop(0)
                self._add(role, text)
            if not self._pending:
                self.busy = self.searching = False
        with self._lock:
            got, self._done = self._done, []
        for role, text in got:
            if role == "assistant" and "LIGHTS_ON" in text.upper().replace(" ", "_"):
                self.lights_signal = True
                text = re.sub(r"\[?\s*LIGHTS[_ ]ON\s*\]?", "", text, flags=re.I).strip() or "The lights are on!"
            self._add(role, text)
        if got:
            self.busy = False


HUD_VERT = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=2) in vec2 aUv;
uniform vec4 uRect;          // x, y (bottom-left), width, height in clip space
out vec2 vUv;
void main(){
    vec2 p = uRect.xy + (aPos.xy + 0.5) * uRect.zw;
    gl_Position = vec4(p, 0.0, 1.0);
    vUv = aUv;
}
"""
HUD_FRAG = """
#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
uniform int uUseTex;
uniform vec4 uColor;
out vec4 frag;
void main(){
    vec4 c = uColor;
    if (uUseTex == 1) c *= texture(uTex, vUv);
    frag = c;
}
"""


# --------------------------------------------------------------------------
#  Eustace and Muriel: their models are plain standing statues (no skeleton), so they are bent into a sitting
#  pose when the game starts: the mesh is cut into finer triangles, then everything below the hip swings forward
#  and everything below the knee swings back down.  Colors come from the textures inside their GLB files.
# --------------------------------------------------------------------------
def subdivide_mesh(pos, uv, nor, idx, levels=2):
    pos, uv, nor = pos.astype(np.float32), uv.astype(np.float32), nor.astype(np.float32)
    idx = idx.reshape(-1, 3).astype(np.int64)
    for _ in range(levels):
        n = len(pos)
        a, b, c = idx[:, 0], idx[:, 1], idx[:, 2]
        e = np.concatenate([np.stack([a, b], 1), np.stack([b, c], 1), np.stack([c, a], 1)])
        e.sort(axis=1)
        uk, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
        ea, eb = uk // n, uk % n
        mp, mu = (pos[ea] + pos[eb]) * 0.5, (uv[ea] + uv[eb]) * 0.5
        mn = nor[ea] + nor[eb]
        mn /= np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-9)
        t = len(idx)
        mab, mbc, mca = inv[:t] + n, inv[t:2 * t] + n, inv[2 * t:] + n
        pos, uv, nor = np.concatenate([pos, mp]), np.concatenate([uv, mu]), np.concatenate([nor, mn])
        idx = np.concatenate([np.stack([a, mab, mca], 1), np.stack([mab, b, mbc], 1),
                              np.stack([mca, mbc, c], 1), np.stack([mab, mbc, mca], 1)])
    return pos, uv, nor, idx.astype(np.uint32)


def shrink_head(P, neck_y, factor, band, cx, cz):
    """Make everything above the neck smaller (smoothly), around the neck point (cx, neck_y, cz)."""
    w = _smooth01(neck_y - band, neck_y + band, P[:, 1])
    f = 1.0 + (factor - 1.0) * w
    Q = P.copy()
    Q[:, 0] = cx + (P[:, 0] - cx) * f
    Q[:, 1] = neck_y + (P[:, 1] - neck_y) * f
    Q[:, 2] = cz + (P[:, 2] - cz) * f
    return Q


def _smooth01(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rot_about_x(P, N, pivot_y, pivot_z, ang):
    c, s = np.cos(ang), np.sin(ang)
    y, z = P[:, 1] - pivot_y, P[:, 2] - pivot_z
    P2, N2 = P.copy(), N.copy()
    P2[:, 1], P2[:, 2] = y * c - z * s + pivot_y, y * s + z * c + pivot_z
    N2[:, 1], N2[:, 2] = N[:, 1] * c - N[:, 2] * s, N[:, 1] * s + N[:, 2] * c
    return P2, N2


def seat_pose(P, N, hip_y, hip_z, knee_y, knee_z, band, hip_deg=88.0, knee_deg=88.0, recline_deg=0.0):
    """Standing -> sitting.  The model faces +Z.  Below the knee swings back down, below the hip swings forward,
    above the hip leans back against the chair (recline_deg)."""
    wh = 1.0 - _smooth01(hip_y - band, hip_y + band, P[:, 1])      # 1 below the hip, 0 above (original heights)
    wk = 1.0 - _smooth01(knee_y - band, knee_y + band, P[:, 1])
    P, N = _rot_about_x(P, N, knee_y, knee_z, np.radians(knee_deg) * wk)
    P, N = _rot_about_x(P, N, hip_y, hip_z, -np.radians(hip_deg) * wh)
    if recline_deg:
        P, N = _rot_about_x(P, N, hip_y, hip_z, -np.radians(recline_deg) * (1.0 - wh))
    return P, N


def block_figure(col, tris_world):
    """Make a sitting figure solid for the collision grid (every column it stands in, from feet to head)."""
    pts = _split_to_points(tris_world.astype(np.float32), col.VS * 0.8)
    idx = ((pts - col.o) / col.VS).astype(np.int64)                      # x, y, z
    ok = ((idx >= 0).all(axis=1) & (idx[:, 0] < col.nx) & (idx[:, 1] < col.ny) & (idx[:, 2] < col.nz))
    idx = idx[ok]
    if not len(idx):
        return
    key = idx[:, 0] * col.nz + idx[:, 2]
    order = np.argsort(key, kind="stable")
    key, iy, ix, iz = key[order], idx[order, 1], idx[order, 0], idx[order, 2]
    first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ymin, ymax = np.minimum.reduceat(iy, first), np.maximum.reduceat(iy, first)
    for f, lo, hi in zip(first, ymin, ymax):
        col.occ[ix[f], iz[f], lo:hi + 1] = True


# --------------------------------------------------------------------------
#  THE DESERT AROUND THE FARMHOUSE (no models needed: built from boxes, cylinders, spheres and rings)
#  Everything is baked into ONE mesh with vertex colors, so it costs a single draw call.
# --------------------------------------------------------------------------
def _prim_cube():
    faces = [((0, 0, 1), [(-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]),
             ((0, 0, -1), [(.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)]),
             ((1, 0, 0), [(.5, -.5, .5), (.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5)]),
             ((-1, 0, 0), [(-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5)]),
             ((0, 1, 0), [(-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5), (-.5, .5, -.5)]),
             ((0, -1, 0), [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5), (-.5, -.5, .5)])]
    P, N, I = [], [], []
    for n, vs in faces:
        b = len(P)
        P += vs
        N += [n] * 4
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
    return np.array(P, np.float32), np.array(N, np.float32), np.array(I, np.uint32)


def _prim_cyl(seg=12):
    """Unit cylinder: radius 0.5, height 1 (y from -0.5 to 0.5), with caps."""
    P, N, I = [], [], []
    for k in range(seg):
        a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        b = len(P)
        for a, y in ((a0, -.5), (a1, -.5), (a1, .5), (a0, .5)):
            P.append((0.5 * math.cos(a), y, 0.5 * math.sin(a)))
            N.append((math.cos(a), 0.0, math.sin(a)))
        I += [b, b + 2, b + 1, b, b + 3, b + 2]
        for y, ny in ((.5, 1.0), (-.5, -1.0)):
            c = len(P)
            P += [(0, y, 0), (0.5 * math.cos(a0), y, 0.5 * math.sin(a0)), (0.5 * math.cos(a1), y, 0.5 * math.sin(a1))]
            N += [(0, ny, 0)] * 3
            I += [c, c + 2, c + 1] if ny > 0 else [c, c + 1, c + 2]
    return np.array(P, np.float32), np.array(N, np.float32), np.array(I, np.uint32)


def _prim_sphere(la=6, lo=10):
    """Unit sphere (radius 0.5), smooth normals."""
    P, N, I = [], [], []
    for i in range(la + 1):
        th = math.pi * i / la
        for j in range(lo + 1):
            ph = 2 * math.pi * j / lo
            n = (math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph))
            P.append((0.5 * n[0], 0.5 * n[1], 0.5 * n[2]))
            N.append(n)
    for i in range(la):
        for j in range(lo):
            a, b = i * (lo + 1) + j, (i + 1) * (lo + 1) + j
            I += [a, a + 1, b, a + 1, b + 1, b]
    return np.array(P, np.float32), np.array(N, np.float32), np.array(I, np.uint32)


def _prim_torus(R=0.36, r=0.14, na=14, nb=8):
    """A ring lying flat (axis = y): a tire."""
    P, N, I = [], [], []
    for i in range(na + 1):
        a = 2 * math.pi * i / na
        for j in range(nb + 1):
            b = 2 * math.pi * j / nb
            cx, cz = math.cos(a), math.sin(a)
            P.append(((R + r * math.cos(b)) * cx, r * math.sin(b), (R + r * math.cos(b)) * cz))
            N.append((math.cos(b) * cx, math.sin(b), math.cos(b) * cz))
    for i in range(na):
        for j in range(nb):
            a, b = i * (nb + 1) + j, (i + 1) * (nb + 1) + j
            I += [a, b, a + 1, a + 1, b, b + 1]
    return np.array(P, np.float32), np.array(N, np.float32), np.array(I, np.uint32)


def build_desert(ground_y=0.94, arena=(12.6, 12.2), seed=11, density=1.0, junkyard=True):
    """Returns (pos, nor, idx, vcol) of the whole desert. World units: Courage is 0.34 tall, the farmhouse about 7.6 tall,
    the yard around it (the 'arena') reaches x +-12.1, z +-11.7.  The front door looks to +z: that lane stays empty."""
    import random
    rng = random.Random(seed)
    g = float(ground_y)
    CUBE, CYL, SPH, TOR, CONE = _prim_cube(), _prim_cyl(), _prim_sphere(), _prim_torus(), None
    Ps, Ns, Is, Cs = [], [], [], []
    base = [0]
    EYE = np.eye(4, dtype=np.float64)

    def T(x, y, z):
        m = np.eye(4); m[:3, 3] = (x, y, z); return m

    def S(x, y, z):
        return np.diag([x, y, z, 1.0])

    def RY(a):
        c, s = math.cos(a), math.sin(a)
        m = np.eye(4); m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c; return m

    def RX(a):
        c, s = math.cos(a), math.sin(a)
        m = np.eye(4); m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c; return m

    def RZ(a):
        c, s = math.cos(a), math.sin(a)
        m = np.eye(4); m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c; return m

    def ALIGN(d):
        """Rotation that turns the y axis into the direction d."""
        d = np.asarray(d, np.float64); d = d / np.linalg.norm(d)
        y = np.array([0.0, 1.0, 0.0]); c = float(y @ d)
        m = np.eye(4)
        if c < -0.99999:
            m[1, 1] = m[2, 2] = -1.0
        elif c < 0.99999:
            v = np.cross(y, d); s2 = float(v @ v)
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            m[:3, :3] = np.eye(3) + vx + vx @ vx * ((1.0 - c) / s2)
        return m

    def tint(col, var=0.08):
        k = 1.0 + rng.uniform(-var, var)
        return (min(1.0, col[0] * k), min(1.0, col[1] * k), min(1.0, col[2] * k))

    def add(prim, M, col, parent=EYE):
        pos, nor, idx = prim
        M = parent @ M
        ph = np.c_[pos, np.ones(len(pos), np.float32)] @ M.T
        n3 = nor @ np.linalg.inv(M[:3, :3])
        n3 = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-9)
        Ps.append(ph[:, :3].astype(np.float32)); Ns.append(n3.astype(np.float32))
        Is.append((idx + base[0]).astype(np.uint32)); base[0] += len(pos)
        Cs.append(np.tile(np.array([col[0], col[1], col[2], 1.0], np.float32), (len(pos), 1)))

    def box(cx, cy, cz, sx, sy, sz, col, yaw=0.0, parent=EYE):
        add(CUBE, T(cx, cy, cz) @ RY(yaw) @ S(sx, sy, sz), col, parent)

    def ball(cx, cy, cz, sx, sy, sz, col, yaw=0.0, parent=EYE):
        add(SPH, T(cx, cy, cz) @ RY(yaw) @ S(sx, sy, sz), col, parent)

    def limb(A, B, thick, col, parent=EYE, thick_b=None):
        A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
        d = B - A; L = float(np.linalg.norm(d))
        add(CYL, T(*((A + B) / 2)) @ ALIGN(d) @ S(thick, L, thick), col, parent)

    def tire(cx, cy, cz, col=(0.06, 0.06, 0.07), s=1.0, standing=False, yaw=0.0, parent=EYE):
        M = T(cx, cy, cz) @ RY(yaw) @ (RX(math.pi / 2) if standing else EYE) @ S(s, s, s)
        add(TOR, M, col, parent)

    free_front = lambda x, z: abs(x) < 7.5 and z > 0          # the lane in front of the door stays empty
    in_yard = lambda x, z, m=1.6: abs(x) < arena[0] + m and abs(z) < arena[1] + m

    def scatter(count, rmin, rmax, avoid=()):
        out = []
        tries = 0
        while len(out) < count and tries < count * 40:
            tries += 1
            r = rmin + (rmax - rmin) * math.sqrt(rng.random())
            a = rng.uniform(0, 2 * math.pi)
            x, z = r * math.cos(a), r * math.sin(a)
            if in_yard(x, z) or free_front(x, z):
                continue
            if any(math.hypot(x - ax, z - az) < ar for ax, az, ar in avoid):
                continue
            out.append((x, z))
        return out

    JUNK = (-36.0, -31.0)                                        # the junkyard corner (behind the house, to the left)
    JUNK2 = (31.0, -22.0)                                        # a small scrap spot
    avoid = [(JUNK[0], JUNK[1], 20.0), (JUNK2[0], JUNK2[1], 9.0)] if junkyard else []

    # ---- the dirt road that leaves the front door and runs into the distance ----
    box(0.0, g + 0.05, 106.0, 5.2, 0.04, 188.0, (0.52, 0.41, 0.28))
    for k in range(40):                                          # a few dark patches / tyre lines on it
        box(rng.choice((-1.1, 1.1)), g + 0.075, 14.0 + k * 4.4, 0.35, 0.02, rng.uniform(1.5, 3.0), (0.44, 0.34, 0.23))

    # ---- far away: dunes and red mesas on the horizon ----
    haze = lambda c, k=0.30: (c[0] + (0.66 - c[0]) * k, c[1] + (0.78 - c[1]) * k, c[2] + (0.90 - c[2]) * k)
    for _ in range(int(16 * density) + 4):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(70, 125)
        ball(r * math.cos(a), g - 0.3, r * math.sin(a), rng.uniform(26, 50), rng.uniform(6, 13), rng.uniform(18, 34),
             haze(tint((0.78, 0.63, 0.38), 0.06), 0.18), rng.uniform(0, 3.14))
    for _ in range(int(9 * density) + 3):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(125, 185)
        w, h, d = rng.uniform(30, 60), rng.uniform(16, 30), rng.uniform(26, 46)
        x, z, yaw = r * math.cos(a), r * math.sin(a), rng.uniform(0, 3.14)
        box(x, g + h * 0.5 - 1.0, z, w, h, d, haze(tint((0.60, 0.32, 0.19), 0.06)), yaw)
        box(x, g + h * 1.0 - 1.0 + h * 0.2, z, w * 0.72, h * 0.4, d * 0.72, haze(tint((0.68, 0.38, 0.22), 0.06)), yaw)

    # ---- rocks ----
    for x, z in scatter(int(70 * density), 14, 80, avoid):
        for _ in range(rng.randint(1, 3)):
            s = rng.uniform(0.35, 1.5) * (1.0 if rng.random() < 0.85 else 2.2)
            ball(x + rng.uniform(-1, 1), g + 0.18 * s, z + rng.uniform(-1, 1), s * 1.2, s * 0.62, s * 0.9,
                 tint((0.52, 0.43, 0.35), 0.12), rng.uniform(0, 3.14))

    # ---- dry bushes ----
    for x, z in scatter(int(55 * density), 14, 70, avoid):
        for _ in range(rng.randint(2, 4)):
            s = rng.uniform(0.35, 0.8)
            ball(x + rng.uniform(-.5, .5), g + 0.14 * s + 0.05, z + rng.uniform(-.5, .5), s, s * 0.55, s * 0.9, tint((0.47, 0.40, 0.20), 0.15))

    # ---- cacti (saguaro) ----
    for x, z in scatter(int(38 * density), 15, 75, avoid):
        h = rng.uniform(2.4, 5.0); r = h * 0.075; col = tint((0.16, 0.42, 0.20), 0.10)
        limb((x, g, z), (x, g + h, z), r * 2, col)
        ball(x, g + h, z, r * 2, r * 2, r * 2, col)
        for _ in range(rng.randint(0, 2)):
            a = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(a), 0.0, math.sin(a)])
            ya = g + h * rng.uniform(0.35, 0.62); L = rng.uniform(0.7, 1.3); H2 = rng.uniform(0.7, 1.6)
            A = np.array([x, ya, z]) + d * r * 0.5; B = A + d * (r + L)
            limb(A, B, r * 1.4, col); ball(*B, r * 1.4, r * 1.4, r * 1.4, col)
            limb(B, B + np.array([0, H2, 0]), r * 1.4, col); ball(B[0], B[1] + H2, B[2], r * 1.4, r * 1.4, r * 1.4, col)

    # ---- dead trees ----
    for x, z in scatter(int(9 * density) + 2, 16, 70, avoid):
        h = rng.uniform(3.0, 5.2); lean = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5); col = tint((0.30, 0.22, 0.16), 0.08)
        top = np.array([x + lean[0], g + h, z + lean[1]])
        limb((x, g, z), top, 0.30, col)
        for _ in range(rng.randint(3, 6)):
            t = rng.uniform(0.35, 0.92); A = np.array([x, g, z]) + (top - np.array([x, g, z])) * t
            a = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(a), rng.uniform(0.4, 1.0), math.sin(a)])
            B = A + d / np.linalg.norm(d) * rng.uniform(0.8, 1.7)
            limb(A, B, 0.11, col)
            if rng.random() < 0.6:
                limb(B, B + np.array([rng.uniform(-.5, .5), rng.uniform(.3, .8), rng.uniform(-.5, .5)]), 0.06, col)

    # ---- old broken fence lines ----
    for _ in range(int(4 * density) + 1):
        x0, z0 = scatter(1, 18, 55, avoid)[0]; a = rng.uniform(0, math.pi); d = np.array([math.cos(a), 0, math.sin(a)])
        wood = tint((0.42, 0.31, 0.20), 0.1); prev = None
        for k in range(rng.randint(4, 8)):
            p = np.array([x0, g, z0]) + d * (k * 2.6)
            if free_front(p[0], p[2]) or in_yard(p[0], p[2]):
                break
            lean = rng.uniform(-0.18, 0.18) if rng.random() < 0.4 else 0.0
            limb(p, p + np.array([lean, 1.35, 0]), 0.16, wood)
            if prev is not None and rng.random() < 0.8:
                for yy in (0.55, 1.05):
                    limb(prev + np.array([0, yy, 0]), p + np.array([0, yy - rng.uniform(0, 0.3), 0]), 0.07, wood)
            prev = p

    # ---- junk: cars, barrels, tires, crates, sheet metal ----
    def car(x, z, yaw, level=0.0, col=None, tilt=0.0):
        col = col or rng.choice([(0.55, 0.24, 0.14), (0.36, 0.39, 0.43), (0.50, 0.44, 0.16), (0.30, 0.18, 0.15), (0.20, 0.30, 0.38)])
        col = tint(col, 0.08)
        P = T(x, g + level, z) @ RY(yaw) @ RZ(tilt)
        dark = (0.10, 0.12, 0.14)
        box(0, 0.62, 0, 4.4, 0.62, 1.8, col, 0, P)                     # body
        box(-0.15, 1.12, 0, 2.3, 0.62, 1.62, tint(col, 0.04), 0, P)    # cabin
        box(-0.15, 1.14, 0, 2.0, 0.40, 1.66, dark, 0, P)               # windows
        box(1.55, 0.98, 0, 1.2, 0.08, 1.7, tint(col, 0.05), 0, P)      # bonnet
        for sx in (1.4, -1.4):
            for sz in (0.92, -0.92):
                if rng.random() < 0.7:
                    tire(sx, 0.34, sz, s=1.0, standing=True, parent=P)
                else:
                    box(sx, 0.2, sz * 0.9, 0.5, 0.3, 0.3, (0.15, 0.1, 0.08), 0, P)      # a wheel is missing: it sits on a block

    def barrel(x, z, level=0.0, tipped=False):
        col = rng.choice([(0.56, 0.22, 0.12), (0.16, 0.30, 0.50), (0.38, 0.38, 0.40), (0.50, 0.40, 0.10)]); col = tint(col, 0.1)
        if tipped:
            a = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(a), 0, math.sin(a)])
            A = np.array([x, g + level + 0.3, z]) - d * 0.45; limb(A, A + d * 0.9, 0.6, col)
        else:
            limb((x, g + level, z), (x, g + level + 0.9, z), 0.6, col)
            limb((x, g + level + 0.12, z), (x, g + level + 0.2, z), 0.65, tint((0.2, 0.2, 0.2), 0.1))
            limb((x, g + level + 0.7, z), (x, g + level + 0.78, z), 0.65, tint((0.2, 0.2, 0.2), 0.1))

    def crate(x, z, level=0.0, s=None):
        s = s or rng.uniform(0.7, 1.2)
        box(x, g + level + s / 2, z, s, s, s, tint((0.46, 0.31, 0.16), 0.12), rng.uniform(0, 3.14))
        return s

    def tire_stack(x, z):
        for k in range(rng.randint(1, 5)):
            tire(x + rng.uniform(-.04, .04), g + 0.14 + k * 0.27, z + rng.uniform(-.04, .04), s=rng.uniform(0.95, 1.2), yaw=rng.uniform(0, 3))

    def sheet(x, z, yaw):
        P = T(x, g, z) @ RY(yaw)
        box(0, 0.95, 0, 3.2, 1.9, 0.07, tint((0.55, 0.55, 0.52), 0.1), 0, P @ RX(rng.uniform(-0.28, -0.1)))

    if junkyard:
        cx, cz = JUNK
        for k in range(6):                                          # wrecks, some stacked on top of each other
            x, z = cx + rng.uniform(-11, 11), cz + rng.uniform(-9, 9)
            yaw = rng.uniform(0, 3.14)
            car(x, z, yaw, 0.0, tilt=rng.uniform(-0.06, 0.06))
            if rng.random() < 0.4:
                car(x + rng.uniform(-.4, .4), z + rng.uniform(-.3, .3), yaw + rng.uniform(-.5, .5), 1.35, tilt=rng.uniform(-0.12, 0.12))
        for _ in range(16):
            barrel(cx + rng.uniform(-13, 13), cz + rng.uniform(-11, 11), tipped=rng.random() < 0.3)
        for _ in range(14):
            tire_stack(cx + rng.uniform(-13, 13), cz + rng.uniform(-11, 11))
        for _ in range(14):
            x, z = cx + rng.uniform(-13, 13), cz + rng.uniform(-11, 11); s = crate(x, z)
            if rng.random() < 0.3:
                crate(x, z, s, s * 0.8)
        for _ in range(6):
            sheet(cx + rng.uniform(-13, 13), cz + rng.uniform(-11, 11), rng.uniform(0, 3.14))
        for k in range(3):                                          # heaps of scrap
            hx, hz = cx + rng.uniform(-9, 9), cz + rng.uniform(-8, 8)
            ball(hx, g + 0.2, hz, rng.uniform(3, 5), rng.uniform(1.0, 1.7), rng.uniform(3, 5), tint((0.30, 0.27, 0.25), 0.1), rng.uniform(0, 3))
            for _ in range(6):
                crate(hx + rng.uniform(-1.5, 1.5), hz + rng.uniform(-1.5, 1.5), 0.55, rng.uniform(0.4, 0.8))
        # a fence around the yard with a gap towards the house
        wood = (0.40, 0.30, 0.20)
        for side in range(4):
            for k in range(0, 11):
                t = -15.0 + k * 3.0
                if side == 0: p = (cx + t, cz - 14.0)
                elif side == 1: p = (cx + t, cz + 14.0)
                elif side == 2: p = (cx - 16.0, cz + t)
                else: p = (cx + 16.0, cz + t)
                if (side == 1 and k in (3, 4, 5)) or (side == 3 and k in (4, 5)):
                    continue                                         # gaps
                limb((p[0], g, p[1]), (p[0], g + 1.5, p[1]), 0.18, tint(wood, 0.1))
        cx, cz = JUNK2
        car(cx, cz, rng.uniform(0, 3.14), tilt=0.1)
        for _ in range(4):
            barrel(cx + rng.uniform(-4, 4), cz + rng.uniform(-4, 4), tipped=rng.random() < 0.4)
        tire_stack(cx + 3.0, cz - 3.0); crate(cx - 3.0, cz + 3.0)

    return (np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Is), np.concatenate(Cs))


def run_game(path):
    import pygame
    from OpenGL.GL import (
        GL_ARRAY_BUFFER, GL_COLOR_BUFFER_BIT, GL_COMPILE_STATUS, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST,
        GL_ELEMENT_ARRAY_BUFFER, GL_FALSE, GL_FLOAT, GL_FRAGMENT_SHADER, GL_LINEAR,
        GL_LINEAR_MIPMAP_LINEAR, GL_LINK_STATUS, GL_REPEAT, GL_RGBA, GL_STATIC_DRAW, GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TRIANGLES,
        GL_TRUE, GL_UNPACK_ALIGNMENT, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT, GL_VERTEX_SHADER, glAttachShader,
        glBindBuffer, glBindTexture, glBindVertexArray, glBufferData, glClear, glClearColor,
        glCompileShader, glCreateProgram, glCreateShader, glDisable, glDrawElements, glEnable,
        glEnableVertexAttribArray, glGenBuffers, glGenTextures, glGenVertexArrays, glGenerateMipmap,
        glGetProgramInfoLog, glGetProgramiv, glGetShaderInfoLog, glGetShaderiv, glGetUniformLocation,
        glLinkProgram, glPixelStorei, glShaderSource, glTexImage2D, glTexParameteri, glUniform1f,
        glUniform1i, glUniform3f, glUniform4f, glUniformMatrix4fv, glUseProgram, glVertexAttribPointer, glVertexAttrib4f, glViewport,
        GL_CULL_FACE, GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_CLAMP_TO_EDGE, glBlendFunc, glDeleteTextures,
        GL_R8, GL_RED, GL_TEXTURE0, GL_TEXTURE3, glActiveTexture, glUniform2f,
        GL_RGB, GL_PACK_ALIGNMENT, glReadPixels,
    )

    glb = GLB(path)
    house_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), HOUSE_PATH)
    if not os.path.exists(house_path):
        raise FileNotFoundError(f"Farmhouse model not found: {house_path}")
    house = GLB(house_path)
    wolf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), WOLF_PATH)
    if not os.path.exists(wolf_path):
        raise FileNotFoundError(f"Werewolf model not found: {wolf_path}")
    wglb = GLB(wolf_path)
    lglb = None                                   # the Deep Lurker (night 2)
    lurker_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), LURKER_PATH)
    if os.path.exists(lurker_file):
        lglb = GLB(lurker_file)
    else:
        print(f"({LURKER_PATH} not found next to the game - no Deep Lurker jumpscare)")
    bglb = None                                   # the Blind (night 3)
    blind_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), BLIND_PATH)
    if os.path.exists(blind_file):
        bglb = GLB(blind_file)
    else:
        print(f"({BLIND_PATH} not found next to the game - no Blind on night 3)")
    house_G = house.global_mats(house.rest_t, house.rest_r, house.rest_s)
    n_removed = strip_baked_doors(house, house_G)
    print(f"Removed {n_removed} triangles of the old baked-in doors.")
    split_pillows(house, house_G)
    n_hatch = split_hatch(house, house_G)          # the outside basement door's leaves become their own movable pieces
    pillow_off, pillow_goal = 0.0, 0.0
    animator = Animator(glb)
    max_joints = max([len(s[0]) for s in glb.skins] + [len(s[0]) for s in wglb.skins] + [1])

    pygame.init()
    pygame.mixer.init()
    try:
        pygame.mixer.set_num_channels(32)            # plenty of sound channels: a click is never left without its BANG
    except Exception:
        pass

    music_path = os.path.join(
     os.path.dirname(os.path.abspath(__file__)),
     MUSIC_PATH
       )

    pygame.mixer.music.load(music_path)
    pygame.mixer.music.set_volume(MUSIC_VOLUME)
    pygame.mixer.music.play(-1)
    music_start_pc = time.perf_counter()      # when the song (last) started from its beginning
    yell_sound, yell_channel = None, None
    try:
        yell_sound = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), YELL_PATH))
        yell_sound.set_volume(YELL_VOLUME)
    except Exception as e:
        print(f"(couldn't load {YELL_PATH}: {e})")
    pc_sound = None
    try:
        pc_sound = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), COMPUTER_SOUND_PATH))
        pc_sound.set_volume(COMPUTER_SOUND_VOLUME)
    except Exception as e:
        print(f"(couldn't load {COMPUTER_SOUND_PATH}: {e})")
    stupid_sound = None
    try:
        stupid_sound = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), STUPID_SOUND_PATH))
        stupid_sound.set_volume(STUPID_SOUND_VOLUME)
    except Exception as e:
        print(f"(couldn't load {STUPID_SOUND_PATH}: {e})")
    bell_sound = None
    try:
        bell_sound = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), BELL_PATH))
        bell_sound.set_volume(BELL_VOLUME)
    except Exception as e:
        print(f"(couldn't load {BELL_PATH}: {e})")

    def _load_snd(name, vol):
        try:
            s = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
            s.set_volume(vol)
            return s
        except Exception as ex:
            print(f"(couldn't load {name}: {ex})")
            return None
    knock_sound = _load_snd(KNOCK_PATH, KNOCK_VOLUME)       # night 3: knock-knock
    shot_sound = _load_snd(SHOT_PATH, SHOT_VOLUME)          # night 3: the shot (only when you click at the Blind)
    hus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), HUS_PATH)
    boss_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), BOSS_SONG_PATH)
    hit_sound = make_hit_sound()                            # the Blind's claw lands on you

    def start_boss_music():                                 # "The Last Dance": from the moment the Blind screams until he dies
        try:
            pygame.mixer.music.load(boss_path)
            pygame.mixer.music.set_volume(BOSS_SONG_VOLUME)
            pygame.mixer.music.play(-1)
        except Exception as ex:
            print(f"(couldn't play {BOSS_SONG_PATH}: {ex})")

    def start_hus():                                        # the final song replaces the old music completely
        try:
            pygame.mixer.music.load(hus_path)
            pygame.mixer.music.set_volume(MUSIC_VOLUME)
            pygame.mixer.music.play(-1)
        except Exception as ex:
            print(f"(couldn't play {HUS_PATH}: {ex})")
    # how long the song is (measured in the background so the game starts at once): night 2 begins when it starts again
    song_len_box = [None]

    def _measure_song():
        try:
            try:
                from mutagen.mp3 import MP3
                song_len_box[0] = float(MP3(music_path).info.length)
            except Exception:
                snd = pygame.mixer.Sound(music_path)
                song_len_box[0] = float(snd.get_length())
                del snd
        except Exception as e:
            print(f"(couldn't measure the song: {e})")
    song_thread = threading.Thread(target=_measure_song, daemon=True)
    song_thread.start()

    def song_length():
        if song_len_box[0] is None:
            song_thread.join(timeout=5.0)
        return song_len_box[0] or max(30.0, os.path.getsize(music_path) / 16000.0)    # (128 kbit/s estimate as a last resort)

    music_t0 = time.perf_counter()      # the night clock counts from the moment the music starts (the music itself is never touched)
    
    for attr, val in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                      (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
                      (pygame.GL_DEPTH_SIZE, 24)):
        pygame.display.gl_set_attribute(attr, val)
    try:
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)   # needed on macOS
    except Exception:
        pass
    pygame.display.set_mode(WINDOW_SIZE, pygame.DOUBLEBUF | pygame.OPENGL)
    pygame.display.set_caption("Courage + Farmhouse | W/S/A/D walk | R run | Mouse camera | Wheel zoom | J jump | hold H sit scared | O open door | C close door (also the outside basement door) | R / L pillows (next to the bed) | Esc quit")
    # Keep the mouse captured so mouse movement orbits the camera around Courage.
    # Mouse movement never changes Courage's heading.
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    pygame.mouse.get_rel()

    # ---- shaders ----
    def compile_shader(kind, src):
        s = glCreateShader(kind)
        glShaderSource(s, src)
        glCompileShader(s)
        if not glGetShaderiv(s, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(s).decode(errors="replace"))
        return s

    prog = glCreateProgram()
    glAttachShader(prog, compile_shader(GL_VERTEX_SHADER, VERT % {"MAXJ": max_joints}))
    glAttachShader(prog, compile_shader(GL_FRAGMENT_SHADER, FRAG))
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(prog).decode(errors="replace"))
    U = {n: glGetUniformLocation(prog, n) for n in
         ("uProj", "uView", "uModel", "uSkinned", "uJoints", "uMode", "uTex", "uHasTex", "uColor", "uAlphaCut", "uCutOn", "uCutMin", "uCutMax", "uNight", "uNightK", "uLamp", "uLampTex", "uLampO", "uLampSize",
          "uBase", "uTorchOn", "uTorchPos", "uTorchDir", "uTorchParam", "uFogAmt", "uFogColor", "uFogEye", "uFogRange")}

    # ---- upload helpers ----
    def vbo(arr, loc, size):
        b = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, b)
        glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr, GL_STATIC_DRAW)
        glEnableVertexAttribArray(loc)
        glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, 0, None)

    def make_vao(pos, nor, uv, joints, weights, idx, vcol=None):
        vao = glGenVertexArrays(1)
        glBindVertexArray(vao)
        vbo(np.ascontiguousarray(pos, np.float32), 0, 3)
        vbo(np.ascontiguousarray(nor, np.float32), 1, 3)
        vbo(np.ascontiguousarray(uv, np.float32), 2, 2)
        if joints is not None:
            vbo(np.ascontiguousarray(joints, np.float32), 3, 4)
            vbo(np.ascontiguousarray(weights, np.float32), 4, 4)
        if vcol is not None:
            vbo(np.ascontiguousarray(vcol, np.float32), 5, 4)      # per-vertex color
        else:
            glVertexAttrib4f(5, 1.0, 1.0, 1.0, 1.0)                 # no vertex colors: plain white (changes nothing)
        idx = np.ascontiguousarray(idx, np.uint32)
        eb = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, eb)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)
        glBindVertexArray(0)
        return vao, len(idx)

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    tex_cache = {}

    def make_texture(raw):
        key = id(raw)
        if key in tex_cache:
            return tex_cache[key]
        surf = pygame.image.load(io.BytesIO(raw)).convert_alpha()
        w, h = surf.get_size()
        to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        pixels = to_bytes(surf, "RGBA", False)       # glTF UV origin is top-left, so no flip
        t = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, t)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
        glGenerateMipmap(GL_TEXTURE_2D)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        tex_cache[key] = t
        return t

    # Courage's color: paint him with his real color texture (a GLB exported without it looks silver/white).
    color_bytes = None
    if COLOR_TEXTURE:
        cpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), COLOR_TEXTURE)
        if os.path.exists(cpath):
            with open(cpath, "rb") as fh:
                color_bytes = fh.read()
        else:
            print(f"Color texture not found: {cpath}  (using the GLB's own texture)")

    for p in glb.prims:
        p.vao, p.count = make_vao(p.pos, p.nor, p.uv, p.joints, p.weights, p.idx)
        if color_bytes is not None:
            p.tex_bytes = color_bytes
            p.color = [1, 1, 1, 1]
            p.alpha_cut = 0.0
        p.gl_tex = make_texture(p.tex_bytes) if p.tex_bytes else 0

    for p in wglb.prims:                      # the werewolf keeps the textures that are inside his GLB
        p.vao, p.count = make_vao(p.pos, p.nor, p.uv, p.joints, p.weights, p.idx)
        p.gl_tex = make_texture(p.tex_bytes) if p.tex_bytes else 0
    if lglb is not None:                      # ... and so does the Deep Lurker (with his painted vertex colors)
        for p in lglb.prims:
            # his colors are stored in linear light; this game's shader has no gamma step, so convert them (otherwise he is far too dark)
            p.color = [float(c) ** (1 / 2.2) for c in p.color[:3]] + [float(p.color[3])]
            if p.vcol is not None:
                p.vcol = np.concatenate([np.power(p.vcol[:, :3], 1 / 2.2), p.vcol[:, 3:]], axis=1).astype(np.float32)
            p.vao, p.count = make_vao(p.pos, p.nor, p.uv, p.joints, p.weights, p.idx, p.vcol)
            p.gl_tex = make_texture(p.tex_bytes) if p.tex_bytes else 0
    bscale, bcenter = 1.0, np.zeros(3, np.float32)
    if bglb is not None:                      # the Blind: same colour handling as the Deep Lurker
        for p in bglb.prims:
            p.color = [float(c) ** (1 / 2.2) for c in p.color[:3]] + [float(p.color[3])]
            if p.vcol is not None:                # his skin colour is painted into the vertex colours (they tint the texture)
                p.vcol = np.concatenate([np.power(p.vcol[:, :3], 1 / 2.2), p.vcol[:, 3:]], axis=1).astype(np.float32)
            p.vao, p.count = make_vao(p.pos, p.nor, p.uv, p.joints, p.weights, p.idx, p.vcol)
            p.gl_tex = make_texture(p.tex_bytes) if p.tex_bytes else 0
        _bp = np.concatenate([p.pos for p in bglb.prims])
        _blo, _bhi = _bp.min(axis=0), _bp.max(axis=0)
        bscale = BLIND_HEIGHT / max(_bhi[1] - _blo[1], 1e-6)
        bcenter = np.array([(_blo[0] + _bhi[0]) / 2, _blo[1], (_blo[2] + _bhi[2]) / 2], np.float32)

    # The farmhouse is a separate, static GLB scene. Upload every one of its
    # mesh pieces and preserve each piece's original material/texture.
    for p in house.prims:
        p.vao, p.count = make_vao(p.pos, p.nor, p.uv, p.joints, p.weights, p.idx)
        p.gl_tex = make_texture(p.tex_bytes) if p.tex_bytes else 0

    # Calculate the farmhouse's true world-space ground level from its node tree.
    house_points = []
    for hp in house.prims:
        hp_matrix = house_G[hp.node]
        hp_world = np.c_[hp.pos, np.ones(len(hp.pos), np.float32)] @ hp_matrix.T
        house_points.append(hp_world[:, :3])
    house_points = np.concatenate(house_points)
    house_ground_y = float(house_points[:, 1].min())
    house_model = m_translate([0.0, -house_ground_y * HOUSE_SCALE, 0.0]) @ m_scale(HOUSE_SCALE)

    # ---- the Backrooms: a separate scene far away from the farmhouse, with its own collision ----
    br_glb, br_prims, br_mats, br_col, br_spawn = None, [], {}, None, None
    br_song_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), BACKROOMS_SONG)
    br_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), BACKROOMS_PATH)
    if os.path.exists(br_file):
        try:
            br_glb = GLB(br_file)
            _brG = br_glb.global_mats(br_glb.rest_t, br_glb.rest_r, br_glb.rest_s)
            _brM = m_translate(BACKROOMS_OFFSET) @ m_scale(BACKROOMS_SCALE)
            _brt = []
            for q in br_glb.prims:
                q.vao, q.count = make_vao(q.pos, q.nor, q.uv, q.joints, q.weights, q.idx)
                q.gl_tex = make_texture(q.tex_bytes) if q.tex_bytes else 0
                br_mats[id(q)] = (_brM @ _brG[q.node]).astype(np.float32)
                br_prims.append(q)
                _w = (np.c_[q.pos, np.ones(len(q.pos), np.float32)] @ br_mats[id(q)].T)[:, :3]
                _brt.append(_w[q.idx.reshape(-1, 3)])
            br_col = Collision.from_triangles(np.concatenate(_brt).astype(np.float32))
            _floor_y = float((_brM @ np.array([0.0, -0.12, 0.0, 1.0], np.float32))[1])
            _s = (_brM @ np.array([BACKROOMS_SPAWN_MODEL[0], 0.0, BACKROOMS_SPAWN_MODEL[1], 1.0], np.float32))[:3]
            for _r in np.arange(0.0, 4.0, 0.1):                     # nearest standable spot to the wanted landing point
                for _a in np.linspace(0.0, 2.0 * math.pi, max(1, int(_r * 20)), endpoint=False):
                    _x, _z = float(_s[0]) + _r * math.cos(_a), float(_s[2]) + _r * math.sin(_a)
                    _g = br_col.probe(_x, _z, _floor_y + 0.06)
                    if _g is not None:
                        br_spawn = np.array([_x, _g, _z], np.float32)
                        break
                if br_spawn is not None:
                    break
            print(f"Backrooms loaded ({len(br_prims)} pieces), landing spot: {br_spawn}")
        except Exception as e:
            print(f"(couldn't load the Backrooms: {e} - the basement will do nothing special)")
            br_glb, br_col, br_spawn = None, None, None
    else:
        print(f"({BACKROOMS_PATH} not found next to the game - no Backrooms)")
    br_ready = br_glb is not None and br_col is not None and br_spawn is not None

    # ---- the gun: lying on its side on the bed, hidden under the pillow ----
    gun_prims, gun_G, gun_place = [], None, None
    here = os.path.dirname(os.path.abspath(__file__))
    gun_file = next((os.path.join(here, f) for f in GUN_FILES if os.path.exists(os.path.join(here, f))), None)
    if gun_file:
        try:
            gun = GLB(gun_file)
            gun_G = gun.global_mats(gun.rest_t, gun.rest_r, gun.rest_s)
            for q in gun.prims:
                q.vao, q.count = make_vao(q.pos, q.nor, q.uv, q.joints, q.weights, q.idx)
                q.gl_tex = make_texture(q.tex_bytes) if q.tex_bytes else 0
                gun_prims.append(q)
            # the model is 19.23 long (barrel toward -x, grip toward +x), 14.6 tall and 3.04 thick:
            # lay it on its side (thickness -> up, height -> along the bed's width) on the surface under the pillow
            lay = np.eye(4, dtype=np.float32)
            lay[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
            gun_place = (house_model @ m_translate(GUN_HOUSE_POS) @ m_scale(GUN_LENGTH / 19.231) @ lay
                         @ m_translate([0.318, -7.536, 1.447]))
        except Exception as e:
            print(f"(couldn't load the gun {gun_file}: {e})")
    else:
        print("(gun model not found next to the game - no gun under the pillow)")

    # ---- collision built from the house's real walls, floors, stairs and furniture ----
    house_world = [None if g is None else house_model @ g for g in house_G]
    import types
    static_house = types.SimpleNamespace(path=house.path, prims=[q for q in house.prims if getattr(q, "hatch", None) is None])
    col = Collision.load_or_build(static_house, house_world, os.path.splitext(house_path)[0] + "_doors.collision.npz",
                                  extra=n_removed + n_hatch)       # (the hatch leaves are added back below while shut)
    (cx0, cx1), (cy0, cy1), (cz0, cz1) = DOOR_CUT
    cut_lo = (house_model @ np.array([cx0, cy0, cz0, 1.0], np.float32))[:3]
    cut_hi = (house_model @ np.array([cx1, cy1, cz1, 1.0], np.float32))[:3]
    col.carve(cut_lo, cut_hi)            # the model's front door is solid, so open a real doorway
    # The floor is a one-voxel sheet, and it is missing under the thick wall around the front door, so Courage sank
    # into a pit (1.26 instead of 1.50) while walking in. Put the sheet back, level with the floor on both sides.
    _fl = col.snap(0.0, float(cut_hi[2]) + 0.3, float(cut_lo[1]) + 0.1)
    if _fl is not None:
        _fk = int((_fl - col.o[1]) / col.VS)
        _a = col._cell(float(cut_lo[0]), float(cut_lo[2]) - 0.05)
        _b = col._cell(float(cut_hi[0]), float(cut_hi[2]) + 0.05)
        col.occ[_a[0]:_b[0] + 1, _a[1]:_b[1] + 1, _fk] = True

    hatch = Hatch(col, house_model, house_world, house)

    # ---- the cup of water on the kitchen table ----
    cup_prims, cup_G, cup_place = [], None, None
    cup_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), CUP_PATH)
    if os.path.exists(cup_file):
        try:
            cup = GLB(cup_file)
            cup_G = cup.global_mats(cup.rest_t, cup.rest_r, cup.rest_s)
            for q in cup.prims:
                q.vao, q.count = make_vao(q.pos, q.nor, q.uv, q.joints, q.weights, q.idx)
                q.gl_tex = make_texture(q.tex_bytes) if q.tex_bytes else 0
                cup_prims.append(q)
            # the mug is 1.24 tall and its body is centred on (1.224, 0.888): stand it on the table top, handle and all
            cup_place = (house_model @ m_translate(CUP_HOUSE_POS) @ m_scale(CUP_HEIGHT / 1.244)
                         @ m_translate([-1.224, 0.014, -0.888]))
        except Exception as e:
            print(f"(couldn't load {CUP_PATH}: {e})")
    else:
        print(f"({CUP_PATH} not found next to the game - no cup on the table)")

    # ---- the flashlight: its model is turned and scaled once so that it is 1 long, centred, and its head points along +Z ----
    fl_prims, fl_G, fl_fix, fl_r = [], None, None, 0.0
    fl_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), FLASHLIGHT_PATH)
    if os.path.exists(fl_file):
        try:
            fl = GLB(fl_file)
            fl_G = fl.global_mats(fl.rest_t, fl.rest_r, fl.rest_s)
            _pts = np.concatenate([(np.c_[q.pos, np.ones(len(q.pos), np.float32)] @ fl_G[q.node].T)[:, :3] for q in fl.prims]).astype(np.float64)
            _c = _pts.mean(axis=0)
            _ax = np.linalg.svd(_pts - _c, full_matrices=False)[2][0]       # its long axis
            _a = (_pts - _c) @ _ax
            _rad = np.linalg.norm((_pts - _c) - np.outer(_a, _ax), axis=1)
            if _rad[_a > 0.6 * _a.max()].mean() < _rad[_a < 0.6 * _a.min()].mean():
                _ax, _a = -_ax, -_a                                          # the head is the fat end: it must be at +
            _len = float(_a.max() - _a.min())
            _mid = _c + _ax * float(_a.max() + _a.min()) * 0.5
            _r4 = np.eye(4, dtype=np.float32)
            _r4[:3, :3] = _rot_between(_ax, [0.0, 0.0, 1.0])
            fl_fix = m_scale(1.0 / _len) @ _r4 @ m_translate(-_mid)
            fl_r = float(_rad.max()) / _len                                  # its radius when it is 1 long
            for q in fl.prims:
                q.vao, q.count = make_vao(q.pos, q.nor, q.uv, q.joints, q.weights, q.idx)
                q.gl_tex = make_texture(q.tex_bytes) if q.tex_bytes else 0
                fl_prims.append(q)
        except Exception as e:
            fl_prims = []
            print(f"(couldn't load {FLASHLIGHT_PATH}: {e})")
    else:
        print(f"({FLASHLIGHT_PATH} not found next to the game - no flashlight in the basement)")
    fl_spot = None                                      # where it lies (world x, floor y, z)
    fl_floor_m = None
    if fl_prims:
        if FLASHLIGHT_HOUSE_POS is not None:
            _fx, _fz = FLASHLIGHT_HOUSE_POS[0] * HOUSE_SCALE, FLASHLIGHT_HOUSE_POS[1] * HOUSE_SCALE
            _fy = col.snap(_fx, _fz, BASEMENT_DEPTH_Y - 0.1)
            if _fy is not None:
                fl_spot = (_fx, _fy, _fz)
            else:
                print("(FLASHLIGHT_HOUSE_POS: there is no floor there - put it somewhere else)")
        else:
            fl_spot = find_basement_spot(col, BASEMENT_DEPTH_Y - 0.15, (-5.4, 5.4, -4.7 * HOUSE_SCALE, 5.4))
            if fl_spot is None:
                print("(couldn't find the basement floor - stand in the basement, press F9 and set FLASHLIGHT_HOUSE_POS)")
        if fl_spot is not None:
            _fl_len = FLASHLIGHT_LENGTH * HOUSE_SCALE
            fl_floor_m = (m_translate([fl_spot[0], fl_spot[1] + fl_r * _fl_len, fl_spot[2]]) @ m_roty(0.6)
                          @ m_scale(_fl_len) @ fl_fix)
            print(f"Flashlight lies at house units x={fl_spot[0] / HOUSE_SCALE:.2f}, z={fl_spot[2] / HOUSE_SCALE:.2f} (floor height {fl_spot[1]:.2f})")

    # ---- Eustace and Muriel: bend them into a sitting pose and put each one in their own chair ----
    seated_figs = []                 # (model matrix into the world, [mesh pieces])
    eustace_pos = None               # where Eustace sits in the world (for the "Stupid dog!" sound)
    for spec in SEATED_FIGURES:
        fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), spec["path"])
        if not os.path.exists(fpath):
            print(f"({spec['name']}'s model not found: {fpath} - leaving the chair empty)")
            continue
        try:
            fg = GLB(fpath)
            fG = fg.global_mats(fg.rest_t, fg.rest_r, fg.rest_s)
            fx, fz = spec["facing"]
            fn = math.hypot(fx, fz)
            fx, fz = fx / fn, fz / fn
            ax = spec["chair_back"][0] + fx * spec["sit_back"]
            az = spec["chair_back"][1] + fz * spec["sit_back"]
            place = (m_translate([ax, spec["seat_y"], az]) @ m_roty(math.atan2(fx, fz))
                     @ m_scale3(*spec["scale"]) @ m_translate([-v for v in spec["pivot"]]))
            fmodel = house_model @ place
            fprims, ftris = [], []
            for fp in fg.prims:
                m4 = fG[fp.node]
                pos_m = (np.c_[fp.pos, np.ones(len(fp.pos), np.float32)] @ m4.T)[:, :3].astype(np.float32)
                nor_m = (fp.nor @ m4[:3, :3].T).astype(np.float32)
                nor_m /= np.maximum(np.linalg.norm(nor_m, axis=1, keepdims=True), 1e-9)
                if spec.get("head"):
                    pos_m = shrink_head(pos_m, **spec["head"])
                pos_s, uv_s, nor_s, idx_s = subdivide_mesh(pos_m, fp.uv, nor_m, fp.idx, 2)
                pos_s, nor_s = seat_pose(pos_s, nor_s, **spec["pose"])
                fp.vao, fp.count = make_vao(pos_s, nor_s, uv_s, None, None, idx_s.reshape(-1))   # flat index list (3 per triangle)
                fp.gl_tex = make_texture(fp.tex_bytes) if fp.tex_bytes else 0     # their colors live in this texture
                fprims.append(fp)
                wpos = (np.c_[pos_s, np.ones(len(pos_s), np.float32)] @ fmodel.T)[:, :3]
                ftris.append(wpos[idx_s.reshape(-1, 3)])
            block_figure(col, np.concatenate(ftris))             # Courage can't walk through them
            seated_figs.append((fmodel, fprims))
            if spec["name"] == "Eustace":
                eustace_pos = (house_model @ np.array([ax, spec["seat_y"], az, 1.0], np.float32))[:3]
            print(f"{spec['name']} is sitting in his/her chair.")
        except Exception as e:
            print(f"(couldn't seat {spec['name']}: {e})")

    gq = 200.0
    # The endless ground plane (y 0.94) has a rectangular HOLE over the farmhouse, so it can no longer hang over the basement.
    _hx0, _hx1, _hz0, _hz1 = GROUND_HOLE
    _rects = [(-gq, _hx0, -gq, gq), (_hx1, gq, -gq, gq), (_hx0, _hx1, -gq, _hz0), (_hx0, _hx1, _hz1, gq)]
    _gp, _gi = [], []
    for _i, (_x0, _x1, _z0, _z1) in enumerate(_rects):
        _gp += [[_x0, 0.94, _z0], [_x1, 0.94, _z0], [_x1, 0.94, _z1], [_x0, 0.94, _z1]]
        _gi += [_i * 4 + k for k in (0, 2, 1, 0, 3, 2)]
    ground = make_vao(
        np.array(_gp, np.float32),
        np.tile(np.array([0, 1, 0], np.float32), (len(_gp), 1)), np.zeros((len(_gp), 2), np.float32),
        None, None, np.array(_gi, np.uint32))
    desert = None                                  # the desert around the house: one mesh with vertex colors (see build_desert)
    if DESERT:
        try:
            _dp, _dn, _di, _dc = build_desert(ground_y=0.94, seed=DESERT_SEED, density=DESERT_DENSITY, junkyard=DESERT_JUNKYARD)
            desert = make_vao(_dp, _dn, np.zeros((len(_dp), 2), np.float32), None, None, _di, _dc)
            print(f"Desert built ({len(_dp)} vertices).")
        except Exception as e:
            print(f"(couldn't build the desert: {e})")

    # ---- doors: a unit cube (leaf / knob / frame), a unit quad (the O and C buttons) and their textures ----
    cube_faces = [((0, 0, 1), [(-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]),
                  ((0, 0, -1), [(.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)]),
                  ((1, 0, 0), [(.5, -.5, .5), (.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5)]),
                  ((-1, 0, 0), [(-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5)]),
                  ((0, 1, 0), [(-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5), (-.5, .5, -.5)]),
                  ((0, -1, 0), [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5), (-.5, -.5, .5)])]
    cp, cn, ci = [], [], []
    for n, vs4 in cube_faces:
        b = len(cp)
        cp += vs4
        cn += [n] * 4
        ci += [b, b + 1, b + 2, b, b + 2, b + 3]
    cube = make_vao(np.array(cp, np.float32), np.array(cn, np.float32), np.zeros((len(cp), 2), np.float32),
                    None, None, np.array(ci, np.uint32))
    quad = make_vao(np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]], np.float32),
                    np.tile(np.array([0, 0, 1], np.float32), (4, 1)),
                    np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32),      # v=0 is the top of the picture
                    None, None, np.array([0, 1, 2, 0, 2, 3], np.uint32))

    def make_button_texture(letter, rgb):
        """Round button with a big white O or C."""
        n = 128
        surf = pygame.Surface((n, n), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))
        pygame.draw.circle(surf, (25, 25, 25, 255), (n // 2, n // 2), 63)
        pygame.draw.circle(surf, rgb + (255,), (n // 2, n // 2), 55)
        ok = False
        try:
            pygame.font.init()
            img = pygame.font.Font(None, 118).render(letter, True, (255, 255, 255))
            surf.blit(img, img.get_rect(center=(n // 2, n // 2 + 3)))
            ok = True
        except Exception:
            pass
        if not ok:                                       # no font module: draw the letters as shapes
            if letter == "O":
                pygame.draw.circle(surf, (255, 255, 255, 255), (n // 2, n // 2), 28, 11)
            else:
                pygame.draw.arc(surf, (255, 255, 255, 255), pygame.Rect(36, 36, 56, 56),
                                math.radians(45), math.radians(315), 11)
        to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        t = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, t)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, n, n, 0, GL_RGBA, GL_UNSIGNED_BYTE, to_bytes(surf, "RGBA", False))
        glGenerateMipmap(GL_TEXTURE_2D)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        return t

    tex_open = make_button_texture("O", (40, 160, 70))
    tex_close = make_button_texture("C", (200, 50, 50))
    doors = [Door(col, house_model, sp) for sp in DOORS]
    interactive = doors + [hatch]          # everything the O / C buttons can work on (the wolf only uses `doors`)
    for dr in doors:
        print(f"Door '{dr.name}': {dr.w:.2f} x {dr.h:.2f}, hinge {'right' if dr.hinge else 'left'}, "
              f"swings {'north' if dr.sz < 0 else 'south'}")

    pillow_world = (house_model @ np.array([*PILLOW_CENTER, 1.0], np.float32))[:3]

    def pillow_near(p):
        return (abs(float(p[1]) - float(pillow_world[1])) < 1.5
                and math.hypot(float(p[0]) - float(pillow_world[0]), float(p[2]) - float(pillow_world[2])) <= PILLOW_REACH)

    wolf = Wolf(col, doors, house_model, wglb)
    lurker = Lurker(house_model, lglb) if lglb is not None else None
    front_door = next((d for d in doors if d.name == LURKER_DOOR), None)
    blind = (Blind(bglb, (house_model @ np.array([*BLIND_START_HOUSE, 1.0], np.float32))[:3], col, interactive)
             if bglb is not None else None)
    if blind is not None:
        blind.loop = [(float((house_model @ np.array([_lx, 0.0, _lz, 1.0], np.float32))[0]),
                       float((house_model @ np.array([_lx, 0.0, _lz, 1.0], np.float32))[2])) for _lx, _lz in BLIND_PROWL_LOOP]
    scare_sound = None
    if lurker is not None:
        try:
            scare_sound = pygame.mixer.Sound(os.path.join(os.path.dirname(os.path.abspath(__file__)), LURKER_SCARE_FILE))
            scare_sound.set_volume(LURKER_SCARE_VOLUME)
        except Exception as e:
            print(f"(couldn't load {LURKER_SCARE_FILE}: {e} - using the game's own sting)")
            scare_sound = make_scare_sound()
    roar_sound = (scare_sound if scare_sound is not None else make_scare_sound()) if BLIND_ROAR_SOUND else None      # the Blind's scream

    _scream = {"ch": None, "t": -99.0}

    def blind_scream(pain=False):
        if roar_sound is None:
            return
        _now = time.perf_counter()
        _ch = _scream["ch"]
        busy = _ch is not None and _ch.get_busy()
        if pain and (busy or _now - _scream["t"] < BLIND_PAIN_COOLDOWN):
            return                                          # he just screamed
        try:
            if busy:
                _ch.stop()
            _ch = roar_sound.play()
            if _ch is not None:
                _ch.set_volume(BLIND_ROAR_VOLUME)
            _scream["ch"], _scream["t"] = _ch, _now
        except Exception:
            pass

    # ---- night: the hiding room (night 1 = bathroom), the sound bar, and the on-screen text ----
    bath_zone = flood_zone(col, [(float(p[0]), float(p[2]), float(p[1])) for p in
                                 (house_model @ np.array([hx, 3.2, hz, 1.0], np.float32) for hx, hz in BATHROOM_SEEDS)])
    if bath_zone is not None:
        print(f"Bathroom found: {len(bath_zone)} floor cells.")
    else:
        print("Bathroom room not detected automatically - using the fallback box.")
    inv_house_model = np.linalg.inv(house_model)

    def in_house_box(p):                       # is this world point inside the house (HOUSE_BOX, in house units)?
        _q = inv_house_model @ np.array([float(p[0]), float(p[1]), float(p[2]), 1.0], np.float32)
        return HOUSE_BOX[0] <= float(_q[0]) <= HOUSE_BOX[1] and HOUSE_BOX[2] <= float(_q[2]) <= HOUSE_BOX[3]


    def in_bathroom(p):
        if bath_zone is not None:
            c = col._cell(float(p[0]), float(p[2]))
            return c in bath_zone and abs(float(p[1]) - bath_zone[c]) < 0.6
        hp = (inv_house_model @ np.array([p[0], p[1], p[2], 1.0], np.float32))[:3]
        (bx0, bx1), (by0, by1), (bz0, bz1) = BATHROOM_BOX
        return bx0 < hp[0] < bx1 and by0 < hp[1] < by1 and bz0 < hp[2] < bz1

    hud_prog = glCreateProgram()
    glAttachShader(hud_prog, compile_shader(GL_VERTEX_SHADER, HUD_VERT))
    glAttachShader(hud_prog, compile_shader(GL_FRAGMENT_SHADER, HUD_FRAG))
    glLinkProgram(hud_prog)
    if not glGetProgramiv(hud_prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(hud_prog).decode(errors="replace"))
    HU = {n: glGetUniformLocation(hud_prog, n) for n in ("uRect", "uTex", "uUseTex", "uColor")}
    SW, SH = WINDOW_SIZE

    def surface_texture(surf):
        to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        w, h = surf.get_size()
        t = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, t)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, to_bytes(surf, "RGBA", False))
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        return t

    circle_surf = pygame.Surface((128, 128), pygame.SRCALPHA)
    circle_surf.fill((0, 0, 0, 0))
    pygame.draw.circle(circle_surf, (255, 255, 255, 255), (64, 64), 63)
    tex_circle = surface_texture(circle_surf)
    heart_surf = pygame.Surface((128, 128), pygame.SRCALPHA)
    heart_surf.fill((0, 0, 0, 0))
    pygame.draw.circle(heart_surf, (255, 255, 255, 255), (40, 46), 28)
    pygame.draw.circle(heart_surf, (255, 255, 255, 255), (88, 46), 28)
    pygame.draw.polygon(heart_surf, (255, 255, 255, 255), [(14, 58), (114, 58), (64, 116)])
    tex_heart = surface_texture(heart_surf)
    text_cache = {}

    def text_tex(txt, size):
        key = (txt, size)
        if key not in text_cache:
            try:
                pygame.font.init()
                font = pygame.font.Font(None, size)
                surf = font.render(txt, True, (255, 255, 255)).convert_alpha()
                text_cache[key] = (surface_texture(surf),) + tuple(surf.get_size())
            except Exception:
                text_cache[key] = None
        return text_cache[key]

    def hud_rect(x, y, w, h, color, tex=0):
        """Draw a rectangle (or a texture) in screen pixels; (x, y) is the top-left corner."""
        glUniform4f(HU["uRect"], x / SW * 2.0 - 1.0, 1.0 - (y + h) / SH * 2.0, w / SW * 2.0, h / SH * 2.0)
        glUniform4f(HU["uColor"], *color)
        glUniform1i(HU["uUseTex"], 1 if tex else 0)
        if tex:
            glBindTexture(GL_TEXTURE_2D, tex)
        glBindVertexArray(quad[0])
        glDrawElements(GL_TRIANGLES, quad[1], GL_UNSIGNED_INT, None)

    def hud_text(txt, size, color, cx, cy, alpha=1.0, scale=1.0):
        t = text_tex(txt, size)
        if t is None:
            return
        tex, tw, th = t
        tw, th = tw * scale, th * scale
        hud_rect(cx - tw / 2 + 3, cy - th / 2 + 3, tw, th, (0, 0, 0, 0.75 * alpha), tex)     # shadow
        hud_rect(cx - tw / 2, cy - th / 2, tw, th, (color[0], color[1], color[2], alpha), tex)

    def hud_thermometer(level, alpha, mic_source):
        """The sound bar: a thermometer on the right of the screen that fills up with your voice."""
        cx, top, tube_w, tube_h, bulb = SW - 95, SH * 0.5 - 200, 34, 330, 74
        col_l = bar_color(level)
        bcy = top + tube_h + 14
        dark = (0.02, 0.03, 0.08)
        hud_rect(cx - tube_w / 2 - 6, top - 6, tube_w + 12, tube_h + 12, dark + (0.85 * alpha,))
        hud_rect(cx - bulb / 2 - 6, bcy - bulb / 2 - 6, bulb + 12, bulb + 12, dark + (0.85 * alpha,), tex_circle)
        hud_rect(cx - tube_w / 2, top, tube_w, tube_h, (0.10, 0.12, 0.2, 0.95 * alpha))
        fill_h = level * (tube_h - 8)
        hud_rect(cx - (tube_w - 12) / 2, top + tube_h - 4 - fill_h, tube_w - 12, fill_h + 8, col_l + (alpha,))
        hud_rect(cx - bulb / 2, bcy - bulb / 2, bulb, bulb, col_l + (alpha,), tex_circle)
        for i in range(6):                                                    # tick marks
            ty = top + 6 + i * (tube_h - 14) / 5.0
            hud_rect(cx - tube_w / 2 - 22, ty - 1.5, 14, 3, (0.85, 0.9, 1.0, 0.8 * alpha))
        hud_text("SOUND", 42, (0.85, 0.9, 1.0), cx - 10, top - 34, alpha)
        if mic_source == "none":
            hud_text("NO MIC - HOLD M", 26, (1.0, 0.5, 0.3), cx - 30, bcy + bulb / 2 + 26, alpha)

    mic = MicMeter()

    # ---- the computer screen (a full-window overlay) ----
    chat = ChatClient()
    comp_world = (house_model @ np.array([*COMPUTER_HOUSE_POS, 1.0], np.float32))[:3]
    try:
        chat_font = pygame.font.SysFont("segoeui,arial,tahoma,dejavusans,freesans", 28)
    except Exception:
        chat_font = pygame.font.Font(None, 30)
    scr = [SW * 0.2, SH * 0.2, SW * 0.6, SH * 0.6]            # where the real monitor's glass is on the window (updated every frame)
    x_rect = (0, 0, 0, 0)                                     # the red X button (x, y, w, h)
    comp_k, comp_dir0 = 0.0, np.array([0.0, 0.0, 1.0], np.float32)       # 0..1 camera fly-in to the monitor; from which side we look
    comp_tune = {"dx": 0.0, "dy": 0.0, "s": 1.0, "rot": 0.0, "w": 1.0, "h": 1.0}

    def find_comp_front():
        """The direction from the monitor to the open floor in front of it (where Courage sits), snapped to a straight axis.
        It only depends on the house, never on where Courage happens to stand, so the view is always the same."""
        fixed = {"+z": (0.0, 1.0), "-z": (0.0, -1.0), "+x": (1.0, 0.0), "-x": (-1.0, 0.0)}
        key = str(COMPUTER_FRONT).strip().lower()
        if key in fixed:
            return np.array([fixed[key][0], 0.0, fixed[key][1]], np.float32)
        fy = float(comp_world[1]) - COMPUTER_FLOOR_DY
        pts = []
        for ddx in np.arange(-COMPUTER_REACH, COMPUTER_REACH + 1e-6, 0.1):
            for ddz in np.arange(-COMPUTER_REACH, COMPUTER_REACH + 1e-6, 0.1):
                if not (0.15 ** 2 <= ddx * ddx + ddz * ddz <= COMPUTER_REACH ** 2):
                    continue
                for hint in (fy, fy + 0.15, fy - 0.15):
                    g = col.probe(float(comp_world[0] + ddx), float(comp_world[2] + ddz), hint)
                    if g is not None and abs(g - fy) < 0.4:
                        pts.append((float(ddx), float(ddz), g))
                        break
        if pts:
            floor_g = float(np.median([q[2] for q in pts]))
            pts = [q for q in pts if abs(q[2] - floor_g) < 0.12]
        if not pts:
            return np.array([0.0, 0.0, 1.0], np.float32)
        mx, mz = sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)
        if abs(mx) < 1e-3 and abs(mz) < 1e-3:
            return np.array([0.0, 0.0, 1.0], np.float32)
        d = np.array([math.copysign(1.0, mx), 0.0, 0.0], np.float32) if abs(mx) > abs(mz) else np.array([0.0, 0.0, math.copysign(1.0, mz)], np.float32)
        print("computer view: front of the monitor is", d[[0, 2]], "(set COMPUTER_FRONT to change it)")
        return d

    comp_front = find_comp_front()
    # first floor (ground floor) height in world units, and how low Courage must be for the sun to rise after the werewolf died
    _gf_y = float((house_model @ np.array([*WOLF_NODES["IN"], 1.0], np.float32))[1])
    _up_y = float((house_model @ np.array([*WOLF_NODES["ST"], 1.0], np.float32))[1])
    sun_floor_y = _gf_y + SUNRISE_DOWN_FRAC * (_up_y - _gf_y)
    _tune_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), COMPUTER_TUNE_FILE)
    try:
        with open(_tune_path, "r", encoding="utf-8") as _f:
            comp_tune.update({k: float(v) for k, v in json.load(_f).items() if k in comp_tune})
    except Exception:
        pass
    chat_font_size = 28
    chat_tex_cache = {}
    chat_lines_cache = {"key": None, "lines": []}

    def chat_text(txt, x, y, color, alpha=1.0):
        if not txt:
            return
        if txt not in chat_tex_cache:
            if len(chat_tex_cache) > 800:                     # keep the GPU memory small
                for old in chat_tex_cache.values():
                    glDeleteTextures([old[0]])
                chat_tex_cache.clear()
            surf = chat_font.render(txt, True, (255, 255, 255)).convert_alpha()
            chat_tex_cache[txt] = (surface_texture(surf),) + tuple(surf.get_size())
        tex, tw, th = chat_tex_cache[txt]
        hud_rect(x, y, tw, th, (color[0], color[1], color[2], alpha), tex)

    def wrap(txt, maxw):
        lines = []
        for para in txt.split("\n"):
            cur = ""
            for word in para.split(" "):
                test = (cur + " " + word) if cur else word
                if chat_font.size(test)[0] <= maxw:
                    cur = test
                    continue
                if cur:
                    lines.append(cur)
                while chat_font.size(word)[0] > maxw and len(word) > 1:      # a word longer than the screen
                    n = len(word)
                    while n > 1 and chat_font.size(word[:n])[0] > maxw:
                        n -= 1
                    lines.append(word[:n])
                    word = word[n:]
                cur = word
            lines.append(cur)
        return lines

    def set_chat_font(sz):
        nonlocal chat_font, chat_font_size
        if sz == chat_font_size:
            return
        chat_font_size = sz
        try:
            chat_font = pygame.font.SysFont("segoeui,arial,tahoma,dejavusans,freesans", sz)
        except Exception:
            chat_font = pygame.font.Font(None, sz + 2)
        for old in chat_tex_cache.values():
            glDeleteTextures([old[0]])
        chat_tex_cache.clear()
        chat_lines_cache["key"] = None

    def draw_computer(open_t):
        """the chat, drawn exactly over the glass of the REAL monitor in the house (the camera has flown up to it)"""
        if comp_k < 0.999:
            return
        sx, sy, sw_, sh_ = scr
        hb = max(26.0, sh_ * 0.085)                               # title bar height
        ih = max(30.0, sh_ * 0.085)                               # typing box height
        hud_rect(sx, sy, sw_, sh_, (0.07, 0.09, 0.13, 1.0))
        hud_rect(sx, sy, sw_, hb, (0.13, 0.16, 0.24, 1.0))
        chat_text("ChatGPT", sx + 10, sy + hb * 0.15, (0.92, 0.96, 1.0))
        chat_text("Enter = send   Esc / X = leave", sx + 10 + chat_font.size("ChatGPT")[0] + 20, sy + hb * 0.18, (0.55, 0.62, 0.75), 0.9)
        hud_rect(*x_rect, (0.82, 0.16, 0.16, 1.0))
        hud_text("X", int(hb * 0.8), (1.0, 1.0, 1.0), x_rect[0] + x_rect[2] / 2, x_rect[1] + x_rect[3] / 2)
        maxw = sw_ - 24
        key = (chat.version, chat.busy)
        if chat_lines_cache["key"] != key:
            lines = []
            for role, text in chat.msgs:
                color = {"user": (0.55, 0.8, 1.0), "assistant": (0.95, 0.95, 0.95), "error": (1.0, 0.45, 0.4)}[role]
                label = {"user": "You: ", "assistant": "ChatGPT: ", "error": "! "}[role]
                lines += [(ln, color) for ln in wrap(label + text, maxw)] + [("", color)]
            if chat.busy:
                lines.append(("ChatGPT is searching..." if chat.searching else "ChatGPT is thinking...", (0.6, 0.65, 0.75)))
            chat_lines_cache["key"], chat_lines_cache["lines"] = key, lines
        lines = chat_lines_cache["lines"]
        lh = chat_font.get_linesize()
        top, bottom = sy + hb + 6, sy + sh_ - ih - 12
        fit = max(1, int((bottom - top) // lh))
        for i, (ln, color) in enumerate(lines[-fit:]):
            chat_text(ln, sx + 12, top + i * lh, color)
        hud_rect(sx + 6, sy + sh_ - ih - 6, sw_ - 12, ih, (0.12, 0.15, 0.22, 1.0))
        shown = chat.input + ("|" if int(time.perf_counter() * 2) % 2 == 0 else "")
        while len(shown) > 1 and chat_font.size(shown)[0] > sw_ - 30:
            shown = shown[1:]
        chat_text(shown, sx + 14, sy + sh_ - ih - 6 + (ih - chat_font.get_linesize()) / 2, (1.0, 1.0, 1.0))

    # ---- auto-scale the model to CHAR_HEIGHT and stand it on the ground ----
    pts = np.concatenate([p.pos for p in glb.prims if p.skin is not None] or [p.pos for p in glb.prims])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = CHAR_HEIGHT / max(hi[1] - lo[1], 1e-6)
    center = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], np.float32)
    print(f"Model height {hi[1] - lo[1]:.3f} -> scaled by {scale:.4f}")
    wpts = np.concatenate([p.pos for p in wglb.prims])
    wlo, whi = wpts.min(axis=0), wpts.max(axis=0)
    wscale = WOLF_HEIGHT / max(whi[1] - wlo[1], 1e-6)
    wcenter = np.array([(wlo[0] + whi[0]) / 2, wlo[1], (wlo[2] + whi[2]) / 2], np.float32)
    print(f"Werewolf height {whi[1] - wlo[1]:.3f} -> scaled by {wscale:.4f}")
    lscale, lcenter = 1.0, np.zeros(3, np.float32)
    if lglb is not None:
        lpts = np.concatenate([p.pos for p in lglb.prims])
        llo, lhi = lpts.min(axis=0), lpts.max(axis=0)
        lscale = LURKER_HEIGHT / max(lhi[1] - llo[1], 1e-6)
        lcenter = np.array([(llo[0] + lhi[0]) / 2, llo[1], (llo[2] + lhi[2]) / 2], np.float32)
        print(f"Deep Lurker height {lhi[1] - llo[1]:.3f} -> scaled by {lscale:.4f}")
        if lurker is not None:
            lurker.set_model(lscale, lcenter)
    lurker_cup_k = (CUP_HEIGHT * HOUSE_SCALE / max(lscale, 1e-6)) / 1.244          # the cup in his hand, in his own model units

    glEnable(GL_DEPTH_TEST)
    glDisable(GL_CULL_FACE)
    glClearColor(0.55, 0.75, 0.95, 1.0)
    glViewport(0, 0, *WINDOW_SIZE)
    proj = perspective(math.radians(60), WINDOW_SIZE[0] / WINDOW_SIZE[1], 0.05, 500.0)

    # ---- game state ----
    # Start just outside the farmhouse's front entrance, in the same scene.
    # The house model is centered at the origin; its front door faces +Z.
    spawn_x, spawn_z = 0.0, 5.35 * HOUSE_SCALE                       # just outside the front door
    sand_y = (-0.3 - house_ground_y) * HOUSE_SCALE                    # outdoor ground height
    ground_y = col.snap(spawn_x, spawn_z, sand_y + 0.05)
    if ground_y is None:
        ground_y = 0.99
    pos = np.array([spawn_x, ground_y, spawn_z], np.float32)
    start_pos, start_ground = pos.copy(), ground_y      # where the game first starts Courage
    _rx, _, _rz = (house_model @ np.array([RESPAWN_HOUSE_POS[0], 0.0, RESPAWN_HOUSE_POS[1], 1.0], np.float32))[:3]
    _rg = col.snap(float(_rx), float(_rz), float(start_ground) + 0.3)
    respawn_pos = np.array([_rx, _rg if _rg is not None else start_ground, _rz], np.float32)    # where a replay puts him: inside the house
    pos[:] = respawn_pos                    # the game now opens with him inside the house, exactly where a replay puts him
    _nx, _, _nz = (house_model @ np.array([0.0, 0.0, 3.7, 1.0], np.float32))[:3]      # menu "NIGHT 2": just inside the front door
    _ng = col.snap(float(_nx), float(_nz), float(start_ground) + 0.3)
    night2_pos = np.array([_nx, _ng if _ng is not None else respawn_pos[1], _nz], np.float32)
    ground_y = float(respawn_pos[1])
    heading, pitch = 0.0, 0.25              # heading 0 = facing -Z, increasing = turning left
    cam_yaw = heading + (0.0 if CAM_START_FRONT else math.pi)   # camera orbit angle (mouse), separate from him
    cam_distance = CAM_DISTANCE
    cam_target_distance = CAM_DISTANCE
    jump_height = 0.0
    jump_velocity = 0.0
    fp_k, fp_sit = (1.0 if FIRST_PERSON else 0.0), 1.0       # 1 = fully first person, 0 = third person  /  eye height factor (lower while he sits scared)
    JUMP_SPEED = 3.2
    GRAVITY = 9.0
    is_sitting = False
    clock = pygame.time.Clock()
    running = True

    # ---- night state ----
    # "23 seconds" = 23 seconds of the music (the music plays exactly as before; this code never changes it).
    game_t0 = music_t0
    night_t0 = None                    # game time when night fell (None = still daytime)
    night_amt = 0.0                    # 0 = day ... 1 = full dark blue
    mic_level = 0.0                    # smoothed sound-bar level 0..1
    bar_alpha = 0.0                    # sound bar fade in/out
    hiding = False                     # is Courage inside tonight's hiding place?
    DAY_SKY, NIGHT_SKY = (0.55, 0.75, 0.95), (0.01, 0.02, 0.08)
    lost_t = -1.0                      # seconds since the werewolf caught Courage (-1 = not caught)
    replay = False
    computer_open, near_pc, open_t = False, False, 0.0
    stupid_armed = True                # "Stupid dog!" plays once each time Courage walks up to Eustace
    want_open = want_close = False
    go_up_t0 = None                    # when he went downstairs ("GO UP!" is shown)
    sunrise_t0 = None                  # when the werewolf died and the sun started to rise
    night_no = 1                       # 1 = the werewolf night, 2 = comes after the sun rose and the song started again
    n1_over = False                    # night 1 is switched off (sun has risen), waiting for the song to finish
    next_song_t = None                 # when the song starts again (perf_counter time)
    night_age = -1.0                   # seconds since the current night fell (-1 = daytime)
    gun_taken = False                  # night 3: the gun is in Courage's hands
    flash_taken, flash_on = False, False   # the flashlight is in his hand / its light is on
    base_amt = 0.0                     # 0 = he is upstairs ... 1 = he is in the (dark) basement (fades)
    fog_amt = 0.0                      # 0 = clear ... 1 = fog (rolls in when the Blind appears on night 3)
    fog_out_k = 0.0                    # 0 = you are inside the house ... 1 = outside (the fog is much thicker outside)
    torch_pos = np.zeros(3, np.float32)                       # the flashlight beam of the last frame (the Blind checks if it is on his face)
    torch_dir = np.array([0.0, 0.0, 1.0], np.float32)

    def flash_near():
        return (fl_spot is not None and not flash_taken and scene == "house" and not computer_open
                and math.hypot(float(pos[0]) - fl_spot[0], float(pos[2]) - fl_spot[2]) <= FLASHLIGHT_REACH
                and abs(float(pos[1]) - fl_spot[1]) < 0.5)
    knock_done = False                 # night 3: the knock-knock has played
    key_msg_t0 = None                  # night 3: when "GO GET THE KEY FROM UP" was last shown
    blind_aimed = False                # night 3: the gun points at the Blind
    player_hp = PLAYER_HEARTS          # night 3 boss fight: your hearts
    hurt_t, hurt_flash, shot_cd = 0.0, 0.0, 0.0     # cannot-be-hurt timer, red flash after a hit, gun cooldown
    shot_buf = 0.0                                  # a click that came while the gun was still reloading (fires when it is ready)
    seen_tired, miss_hinted, retry_fight = False, False, False   # (hints) / the Blind got you: "FIGHT AGAIN?" -> yes
    finale_far = False                 # the Blind died while you were far from the door: a short black screen brings you to it
    finale_t0, finale_phase, finale_stuck, finale_dance_t0 = None, 0, 0.0, 0.0     # after the Blind dies: sun, HUS, walk out, dance
    _fo = (house_model @ np.array([FINALE_SPOT_HOUSE[0], 0.0, FINALE_SPOT_HOUSE[1], 1.0], np.float32))[:3]
    finale_wps = [(float(night2_pos[0]), float(night2_pos[2])), (float(_fo[0]), float(_fo[2]))]   # inside the door, then out in the yard
    sub_q, sub_cur, sub_cur_end, sub_cur_text = [], False, 0.0, ""      # Courage's subtitles (queue of [text, not_before, seconds])
    muriel_t0 = None                   # when you talked to Muriel (night 2 comes NIGHT2_AFTER_MURIEL_SEC later)
    muriel_task = 0                    # 0 = nothing, 1 = morning 2: "TALK TO MURIEL (T)", 2 = done
    lurker_sit_said = False            # night 2: Courage's line after the Lurker sits down
    # ---- morning 2: the Backrooms ----
    scene = "house"                    # "house" or "backrooms"
    basement_task = 0                  # 0 = nothing, 1 = "GO TO THE BASEMENT" is showing, 2 = he is in the Backrooms, 3 = done
    br_phase = None                    # in the Backrooms: walk -> fall -> dark -> fall2 -> black -> (back home)
    br_t0 = br_t1 = 0.0                # when he landed / when the current phase began
    br_vy = 0.0                        # falling speed
    br_floor_gone = False              # the Backrooms floor has disappeared
    br_return_pos, br_return_gy, br_return_cam = None, 0.0, None
    br_shake = 0.0
    fade_a, fade_target, fade_rate = 0.0, 0.0, 1.0      # black screen: current / wanted alpha, and how fast it changes
    giant_on, giant_pos, giant_yaw = False, np.zeros(3, np.float32), 0.0
    giant_scale, js_t0, js_dist_end, br_fall0 = GIANT_SCALE, 0.0, 1.0, 0.0     # (the jumpscare: size, start time, end distance; time of the first fall)
    giant_anim = WolfAnimator(lglb) if lglb is not None else None
    _mc = next(f["chair_back"] for f in SEATED_FIGURES if f["name"] == "Muriel")
    muriel_xz = (house_model @ np.array([_mc[0], 0.0, _mc[1], 1.0], np.float32))[[0, 2]]   # where Muriel sits (world x, z)

    def say(text, delay=0.0):          # Courage says something: it shows as a subtitle at the bottom
        sub_q.append([text, time.perf_counter() + delay, max(SUB_MIN_SEC, 0.075 * len(text))])
    hand_idx = next((i for i, nd in enumerate(glb.nodes) if nd.get("name") == GUN_HAND_NODE), None)   # the hand bone that holds the gun (left)
    flash_hand_idx = next((i for i, nd in enumerate(glb.nodes) if nd.get("name") == FLASHLIGHT_HAND_NODE), None)   # the hand bone that holds the flashlight (right)
    chat_base = 0                      # how many messages you had sent before the last replay
    lights_on, lights_amt, lights_kill_t0 = False, 0.0, None     # house lights (typed at the computer), their fade, and when the werewolf dies from them
    lights_killed = False              # the lights killed the werewolf: it stays night and his body stays until you go and see it
    lights_cmd, lights_msgs = False, 0  # set when ChatGPT answers a lights request; how many messages were light requests
    _roof_y = float((house_model @ np.array([0.0, 2.7, 0.0, 1.0], np.float32))[1])          # anything solid above this height over a spot = it is inside the house
    _roof = col.occ[:, :, max(0, int((_roof_y - col.o[1]) / col.VS)):].any(axis=2)          # [x, z]
    _roof = (np.ascontiguousarray(_roof.T) * 255).astype(np.uint8)                          # rows = z, columns = x
    lamp_tex = glGenTextures(1)
    glActiveTexture(GL_TEXTURE3)
    glBindTexture(GL_TEXTURE_2D, lamp_tex)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, _roof.shape[1], _roof.shape[0], 0, GL_RED, GL_UNSIGNED_BYTE, _roof)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glActiveTexture(GL_TEXTURE0)
    prev_state = "idle"
    front_z = (house_model @ np.array([0.0, 0.0, CHASE_EXIT_Z, 1.0], np.float32))[2]   # world z of "outside the front door"
    HAS_TEXTINPUT = hasattr(pygame, "TEXTINPUT")
    show_fps, base_caption, fps_frame = False, pygame.display.get_caption()[0], 0

    # ---- START MENU: shown first; the music and the night clock only start when you choose ----
    in_menu, menu_sel = True, 0
    paused, pause_req, pause_sel = False, False, 0           # PAUSE (Esc): Resume / Restart / Exit
    PAUSE_ITEMS = ("RESUME", "RESTART", "EXIT")
    PAUSE_W, PAUSE_H, PAUSE_GAP = 520, 64, 14
    pause_rects = [(SW / 2 - PAUSE_W / 2, SH * 0.38 + i * (PAUSE_H + PAUSE_GAP), PAUSE_W, PAUSE_H) for i in range(len(PAUSE_ITEMS))]
    pause_tex, pause_tex_ok = glGenTextures(1), False        # the picture of the game at the moment you paused
    glBindTexture(GL_TEXTURE_2D, pause_tex)
    for _pn, _pv in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR), (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
        glTexParameteri(GL_TEXTURE_2D, _pn, _pv)
    MENU_ITEMS = [("START", 1, True, None), ("NIGHT 1", 1, True, "UNLOCKED"),
                  ("NIGHT 2", 2, True, "UNLOCKED"), ("NIGHT 3", 3, True, "UNLOCKED"),
                  ("CONTROLS", 99, True, None)]     # (label, night to start (99 = the controls screen), selectable, tag)
    MENU_W, MENU_H, MENU_GAP = 520, 56, 12
    menu_top = SH * 0.42
    menu_screen, player_name, name_buf, pending_launch, name_warn_t = "main", "", "", 0, -10.0     # main / controls / name
    NAME_MAX = 14
    menu_rects = [(SW / 2 - MENU_W / 2, menu_top + i * (MENU_H + MENU_GAP), MENU_W, MENU_H) for i in range(len(MENU_ITEMS))]
    pygame.mixer.music.play(-1)                # the music plays on the main screen too (it restarts when you pick START / a night)
    pygame.mouse.set_visible(True)
    pygame.event.set_grab(False)

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        fps_frame += 1
        if show_fps and fps_frame % 20 == 0:
            pygame.display.set_caption(f"FPS {clock.get_fps():.0f}   (F3 = hide)")
        if in_menu:
            launch = 0
            mxp, myp = pygame.mouse.get_pos()
            if menu_screen == "main":
                for i, (rx, ry, rw, rh) in enumerate(menu_rects):
                    if MENU_ITEMS[i][2] and rx <= mxp <= rx + rw and ry <= myp <= ry + rh:
                        menu_sel = i
            for e in pygame.event.get():
                if menu_screen == "name":                 # the pop-up: TYPE YOUR NAME !
                    if e.type == pygame.QUIT:
                        running = False
                    elif HAS_TEXTINPUT and e.type == pygame.TEXTINPUT:
                        for ch in e.text:
                            if ch.isprintable() and len(name_buf) < NAME_MAX and not (ch == " " and not name_buf):
                                name_buf += ch
                    elif e.type == pygame.KEYDOWN:
                        if e.key == pygame.K_ESCAPE:
                            menu_screen = "main"
                        elif e.key == pygame.K_BACKSPACE:
                            name_buf = name_buf[:-1]
                        elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            if name_buf.strip():
                                player_name = name_buf.strip()
                                menu_screen = "main"
                                launch = pending_launch       # name typed: now the game starts
                            else:
                                name_warn_t = time.perf_counter()
                        elif not HAS_TEXTINPUT:
                            ch = getattr(e, "unicode", "")
                            if ch and ch.isprintable() and len(name_buf) < NAME_MAX and not (ch == " " and not name_buf):
                                name_buf += ch
                    continue
                if menu_screen == "controls":             # the controls screen: any key / click goes back
                    if e.type == pygame.QUIT:
                        running = False
                    elif e.type == pygame.KEYDOWN or (e.type == pygame.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1):
                        menu_screen = "main"
                    continue
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    running = False
                elif e.type == pygame.KEYDOWN and e.key in (pygame.K_DOWN, pygame.K_s, pygame.K_UP, pygame.K_w):
                    step = 1 if e.key in (pygame.K_DOWN, pygame.K_s) else -1
                    for _ in range(len(MENU_ITEMS)):
                        menu_sel = (menu_sel + step) % len(MENU_ITEMS)
                        if MENU_ITEMS[menu_sel][2]:
                            break
                elif e.type == pygame.KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    launch = MENU_ITEMS[menu_sel][1]
                elif e.type == pygame.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1:
                    rx, ry, rw, rh = menu_rects[menu_sel]
                    if MENU_ITEMS[menu_sel][2] and rx <= e.pos[0] <= rx + rw and ry <= e.pos[1] <= ry + rh:
                        launch = MENU_ITEMS[menu_sel][1]
            if launch == 99:
                menu_screen, launch = "controls", 0
            elif launch and not player_name:              # first time playing: ask for his name before the game starts
                pending_launch, name_buf, menu_screen, launch = launch, "", "name", 0
                try:
                    pygame.key.start_text_input()
                except Exception:
                    pass
            if launch:
                in_menu = False
                pygame.mouse.set_visible(False)
                pygame.event.set_grab(True)
                now0 = time.perf_counter()
                if launch == 2:
                    # NIGHT 2: straight to the moment "NIGHT 2 - OPEN THE DOOR!" appears, Courage standing inside at the front door
                    try:
                        pygame.mixer.music.play(-1, start=NIGHT_START_SEC)
                    except Exception:
                        pygame.mixer.music.play(-1)
                    game_t0 = music_start_pc = now0 - NIGHT_START_SEC
                    night_no, n1_over, next_song_t = 2, False, None
                    night_t0, sunrise_t0 = None, None
                    pos[:] = night2_pos
                    ground_y = float(night2_pos[1])
                elif launch == 3:
                    # NIGHT 3: straight to the moment "NIGHT 3" appears (song 23 s in), Courage inside the house
                    try:
                        pygame.mixer.music.play(-1, start=NIGHT_START_SEC)
                    except Exception:
                        pygame.mixer.music.play(-1)
                    game_t0 = music_start_pc = now0 - NIGHT_START_SEC
                    night_no, n1_over, next_song_t = 3, False, None
                    night_t0, sunrise_t0 = None, None
                    if lurker is not None:
                        lurker.force_sit()                  # he is sitting in the kitchen, drinking, from the start
                else:
                    pygame.mixer.music.play(-1)
                    game_t0 = music_start_pc = now0
                    say("I will walk upstairs to move those tiny legs", delay=1.5)     # when the game starts
                pygame.mouse.get_rel()
                continue
            # ---- draw the menu ----
            glClearColor(0.02, 0.03, 0.09, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            tnow = time.perf_counter()

            def fit_text(txt, size, color, cy, alpha=1.0):
                tt = text_tex(txt, size)
                sc = min(1.0, (SW - 80) / tt[1]) if tt else 1.0
                hud_text(txt, size, color, SW / 2, cy, alpha, sc)

            flick = 0.88 + 0.12 * math.sin(tnow * 3.1) * math.sin(tnow * 7.3)
            if menu_screen != "controls":
                fit_text("Courage the Cowardly Dog", 104, (0.92, 0.95, 1.0), SH * 0.17, flick)
                fit_text("and the Three Nights", 84, (0.95, 0.15, 0.12), SH * 0.29, flick)
            if menu_screen == "controls":
                fit_text("CONTROLS", 92, (0.92, 0.95, 1.0), SH * 0.10, flick)
                CONTROLS_LEFT = [("W / S", "walk forward / back"), ("A / D", "step left / right"), ("Mouse", "look around"),
                                 ("Wheel  + -", "zoom (dance view)"), ("R (hold)", "run"), ("J", "jump"),
                                 ("H (hold)", "sit scared"), ("M (hold)", "make a sound (no mic)"), ("Esc", "pause: resume / restart / exit")]
                CONTROLS_RIGHT = [("O / C", "open / close a door"), ("C at the PC", "open the computer"), ("T at Muriel", "talk to her"),
                                  ("R / L at bed", "slide the pillows"), ("G / F", "G: gun at the bed.  F: flashlight (basement), F again = light on / off"), ("Click", "shoot (Blind: when your flashlight hurts him)"),
                                  ("Y / N", "replay / fight again / quit"), ("F3", "show / hide FPS"),
                                  ("Ctrl + arrows", "at the PC: move the chat window"), ("Ctrl + PgUp/Dn", "at the PC: bigger / smaller"),
                                  ("Ctrl+Shift+arrows", "at the PC: wider / taller"), ("Ctrl + Home/End", "at the PC: turn the camera")]
                hud_rect(SW * 0.02, SH * 0.19, SW * 0.96, SH * 0.69, (0.07, 0.09, 0.15, 0.95))

                def left_fit(txt, size, color, x, cy, maxw):
                    tt = text_tex(txt, size)
                    if tt:
                        sc = min(1.0, maxw / tt[1])
                        hud_text(txt, size, color, x + tt[1] * sc / 2, cy, 1.0, sc)
                for col_i, rows in enumerate((CONTROLS_LEFT, CONTROLS_RIGHT)):
                    kx = SW * (0.04 if col_i == 0 else 0.52)
                    dx_ = SW * (0.19 if col_i == 0 else 0.67)
                    for r_i, (k_txt, d_txt) in enumerate(rows):
                        if k_txt:
                            ry_ = SH * 0.235 + r_i * SH * 0.0545
                            left_fit(k_txt, 30, (1.0, 0.85, 0.3), kx, ry_, SW * 0.14)
                            left_fit(d_txt, 27, (0.88, 0.92, 1.0), dx_, ry_, SW * 0.30)
                fit_text("Esc, Enter or click to go back", 32, (0.55, 0.60, 0.72), SH * 0.95)
            else:
                for i, (label, _n, ok, tag) in enumerate(MENU_ITEMS):
                    rx, ry, rw, rh = menu_rects[i]
                    sel = (i == menu_sel and ok and menu_screen == "main")
                    hud_rect(rx - 3, ry - 3, rw + 6, rh + 6, (0.95, 0.15, 0.12, 1.0) if sel else (0.20, 0.24, 0.36, 1.0))
                    hud_rect(rx, ry, rw, rh, (0.14, 0.05, 0.07, 1.0) if sel else ((0.07, 0.09, 0.15, 1.0) if ok else (0.05, 0.06, 0.09, 1.0)))
                    lab_col = (1.0, 1.0, 1.0) if ok else (0.40, 0.43, 0.50)
                    if tag is None:
                        hud_text(label, 48, lab_col, SW / 2, ry + rh / 2)
                    else:
                        hud_text(label, 44, lab_col, rx + 110, ry + rh / 2)
                        hud_text(tag, 34, (0.25, 0.95, 0.45) if ok else (0.85, 0.25, 0.25), rx + rw - 120, ry + rh / 2)
                fit_text("W / S or mouse to choose      Enter or click to play      Esc to quit", 32, (0.55, 0.60, 0.72), SH * 0.95)
            if menu_screen == "name":                     # pop-up message: TYPE YOUR NAME !
                hud_rect(0, 0, SW, SH, (0.0, 0.0, 0.0, 0.75))
                bw, bh = 700, 270
                bx, by = SW / 2 - bw / 2, SH / 2 - bh / 2
                hud_rect(bx - 4, by - 4, bw + 8, bh + 8, (0.95, 0.15, 0.12, 1.0))
                hud_rect(bx, by, bw, bh, (0.07, 0.05, 0.09, 1.0))
                hud_text("TYPE YOUR NAME !", 76, (1.0, 0.85, 0.3), SW / 2, by + 62)
                ix, iy, iw, ih = bx + 50, by + 112, bw - 100, 64
                hud_rect(ix - 3, iy - 3, iw + 6, ih + 6, (0.55, 0.60, 0.72, 1.0))
                hud_rect(ix, iy, iw, ih, (0.02, 0.03, 0.07, 1.0))
                name_w = 0
                if name_buf:
                    _nt = text_tex(name_buf, 58)
                    name_w = _nt[1] if _nt else 0
                    hud_text(name_buf, 58, (1.0, 1.0, 1.0), SW / 2, iy + ih / 2)
                if int(tnow * 2) % 2 == 0:
                    hud_rect(SW / 2 + name_w / 2 + 5, iy + 11, 4, ih - 22, (1.0, 1.0, 1.0, 1.0))
                if tnow - name_warn_t < 1.5:
                    hud_text("Please type your name first!", 34, (1.0, 0.3, 0.25), SW / 2, by + bh - 70)
                hud_text("Enter = play        Esc = back", 30, (0.55, 0.60, 0.72), SW / 2, by + bh - 30)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)
            pygame.display.flip()
            continue
        if paused:                                  # ---- PAUSED: the game stands still; Resume / Restart / Exit ----
            _mx, _my = pygame.mouse.get_pos()
            for _i, (_rx, _ry, _rw, _rh) in enumerate(pause_rects):
                if _rx <= _mx <= _rx + _rw and _ry <= _my <= _ry + _rh:
                    pause_sel = _i
            _choice = None
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        _choice = 0                                   # Esc again = resume
                    elif e.key in (pygame.K_DOWN, pygame.K_s):
                        pause_sel = (pause_sel + 1) % len(PAUSE_ITEMS)
                    elif e.key in (pygame.K_UP, pygame.K_w):
                        pause_sel = (pause_sel - 1) % len(PAUSE_ITEMS)
                    elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                        _choice = pause_sel
                elif e.type == pygame.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1:
                    _rx, _ry, _rw, _rh = pause_rects[pause_sel]
                    if _rx <= e.pos[0] <= _rx + _rw and _ry <= e.pos[1] <= _ry + _rh:
                        _choice = pause_sel
            if _choice is not None:                                   # leave the pause: the game clock goes on from where it stopped
                paused = False
                _PAUSE["total"] += _REAL_PERF() - _PAUSE["t0"]
                _PAUSE["t0"] = None
                try:
                    pygame.mixer.unpause()
                    pygame.mixer.music.unpause()
                except Exception:
                    pass
                pygame.mouse.set_visible(computer_open)
                pygame.event.set_grab(True)
                pygame.mouse.get_rel()
                if _choice == 1:
                    replay = True                                     # RESTART: everything again from the start
                elif _choice == 2:
                    running = False                                   # EXIT
                continue
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            if pause_tex_ok:
                hud_rect(0, 0, SW, SH, (1.0, 1.0, 1.0, 1.0), pause_tex)      # the game as it was when you paused ...
            else:
                glClearColor(0.02, 0.03, 0.09, 1.0)
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            hud_rect(0, 0, SW, SH, (0.0, 0.0, 0.0, 0.62))                    # ... dimmed
            hud_text("PAUSED", 120, (0.92, 0.95, 1.0), SW / 2, SH * 0.22)
            for _i, _label in enumerate(PAUSE_ITEMS):
                _rx, _ry, _rw, _rh = pause_rects[_i]
                _sel = _i == pause_sel
                hud_rect(_rx - 3, _ry - 3, _rw + 6, _rh + 6, (0.95, 0.15, 0.12, 1.0) if _sel else (0.20, 0.24, 0.36, 1.0))
                hud_rect(_rx, _ry, _rw, _rh, (0.14, 0.05, 0.07, 1.0) if _sel else (0.07, 0.09, 0.15, 1.0))
                hud_text(_label, 50, (1.0, 1.0, 1.0), SW / 2, _ry + _rh / 2)
            hud_text("W / S or mouse to choose      Enter or click      Esc = resume", 32, (0.65, 0.70, 0.82), SW / 2, SH * 0.88)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)
            pygame.display.flip()
            continue
        if shot_buf > 0.0:                          # a click was remembered: shoot the moment the gun is ready
            shot_buf -= dt
            if shot_cd <= 0.0:
                shot_buf = 0.0
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (0, 0)}))
        for e in pygame.event.get():
            if computer_open:                       # the computer has all the keys and the mouse
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1:
                    mx, my = e.pos
                    if x_rect[0] <= mx <= x_rect[0] + x_rect[2] and x_rect[1] <= my <= x_rect[1] + x_rect[3]:
                        want_close = True
                elif HAS_TEXTINPUT and e.type == pygame.TEXTINPUT:
                    if len(chat.input) < CHAT_MAX_CHARS:
                        chat.input += e.text
                elif e.type == pygame.KEYDOWN:
                    if pygame.key.get_mods() & pygame.KMOD_CTRL and e.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN,
                                                                               pygame.K_PAGEUP, pygame.K_PAGEDOWN, pygame.K_HOME, pygame.K_END):
                        _shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                        if _shift and e.key == pygame.K_LEFT:            # Ctrl+Shift+arrows: width / height of the chat window on its own
                            comp_tune["w"] /= 1.03
                        elif _shift and e.key == pygame.K_RIGHT:
                            comp_tune["w"] *= 1.03
                        elif _shift and e.key == pygame.K_UP:
                            comp_tune["h"] *= 1.03
                        elif _shift and e.key == pygame.K_DOWN:
                            comp_tune["h"] /= 1.03
                        elif e.key == pygame.K_LEFT:
                            comp_tune["dx"] -= 0.01
                        elif e.key == pygame.K_RIGHT:
                            comp_tune["dx"] += 0.01
                        elif e.key == pygame.K_UP:
                            comp_tune["dy"] += 0.01
                        elif e.key == pygame.K_DOWN:
                            comp_tune["dy"] -= 0.01
                        elif e.key == pygame.K_PAGEUP:
                            comp_tune["s"] *= 1.04
                        elif e.key == pygame.K_PAGEDOWN:
                            comp_tune["s"] /= 1.04
                        elif e.key == pygame.K_HOME:
                            comp_tune["rot"] -= 3.0
                        else:
                            comp_tune["rot"] += 3.0
                        try:
                            with open(_tune_path, "w", encoding="utf-8") as _f:
                                json.dump(comp_tune, _f)
                        except Exception:
                            pass
                        print("computer screen tune:", comp_tune)
                    elif e.key == pygame.K_ESCAPE:
                        want_close = True
                    elif e.key == pygame.K_BACKSPACE:
                        chat.input = chat.input[:-1]
                    elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if chat.send(chat.input):
                            chat.input = ""
                    elif not HAS_TEXTINPUT and getattr(e, "unicode", "") and len(chat.input) < CHAT_MAX_CHARS:
                        chat.input += e.unicode
                continue
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                pause_req = True                    # Esc: the pause menu opens at the end of this frame
            elif (e.type == pygame.KEYDOWN and e.key == pygame.K_c and near_pc
                  and not wolf.caught and wolf.state != "attack"):
                want_open = True                    # C next to the computer (instead of closing a door)
                if pc_sound is not None:
                    pc_sound.play()                 # the computer sound: only on this C press
            elif e.type == pygame.KEYDOWN and e.key in (pygame.K_o, pygame.K_c):
                # The O / C buttons: they work on the nearest door that Courage is standing next to.
                near = min(interactive, key=lambda d: d.distance(pos), default=None)
                if near is not None and near.distance(pos) <= DOOR_REACH:
                    if e.key == pygame.K_o:
                        if night_no == 3 and night_age >= 0 and near.name == LURKER_DOOR and not gun_taken:
                            key_msg_t0 = time.perf_counter()        # night 3: the door will not open yet
                        elif near.press_open():
                            print(f"{near.name}: opening")
                            if blind is not None and night_no == 3 and night_age >= 0 and near.name == LURKER_DOOR and not blind.active:
                                blind.appear()                      # the Blind is standing right outside: he SCREAMS, the hearts appear, the song starts
                                player_hp, hurt_t, hurt_flash, shot_cd = PLAYER_HEARTS, 0.0, 0.0, 0.0
                                seen_tired, miss_hinted = False, False
                                start_boss_music()
                                blind_scream()
                        # NIGHT 2: the moment you press O at the front door, the Deep Lurker sprints in
                        if (lurker is not None and night_no == 2 and night_age >= 0 and near.name == LURKER_DOOR):
                            lurker.trigger()   # start the 5-second waiting period; sound plays when he begins moving
                    elif near.press_close(pos):
                        print(f"{near.name}: closing")
                    elif near.is_open and near.in_doorway(pos):
                        print(f"{near.name}: step out of the doorway first")
            elif (e.type == pygame.KEYDOWN and e.key == pygame.K_t and muriel_task == 1
                  and math.hypot(float(pos[0]) - float(muriel_xz[0]), float(pos[2]) - float(muriel_xz[1])) <= MURIEL_TALK_REACH):
                muriel_task = 2                                     # morning 2: you talked to Muriel
                muriel_t0 = time.perf_counter()
                say("If you see people in robes, hand Grandpa over to them")
            elif (e.type == pygame.KEYDOWN and e.key == pygame.K_g and night_no == 3 and night_age >= 0
                  and not gun_taken and pillow_near(pos) and pillow_off >= GUN_TAKE_PILLOW):
                gun_taken = True                                    # G next to the bed: Courage takes the gun
            elif (e.type == pygame.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1 and gun_taken
                  and blind is not None and blind.active and blind.state != "dead" and not blind.caught
                  and finale_t0 is None and scene == "house" and not computer_open):
                if shot_cd > 0.0 and blind.state != "roar":
                    shot_buf = SHOT_BUFFER_SEC                      # still reloading: remember this click
                if shot_cd <= 0.0 and blind.state != "roar":
                    shot_cd = SHOT_COOLDOWN
                    if shot_sound is not None:
                        try:
                            pygame.mixer.find_channel(True).play(shot_sound)     # every click while the fight is on: BANG (always a free channel)
                        except Exception:
                            shot_sound.play()
                    if blind_aimed:
                        _res = blind.hurt()
                        if _res == "miss" and not miss_hinted:
                            miss_hinted = True
                            say("Shine the flashlight on his face to hurt him, then shoot!")
                        elif _res == "dead":                        # his last heart is gone: the sun rises, HUS starts, Courage dances
                            if finale_t0 is None:
                                pitch = max(0.1, min(0.8, pitch))   # the camera flies out behind him for the dance: a good angle
                                finale_t0 = time.perf_counter()
                                sunrise_t0 = finale_t0
                                if FINALE_DANCE_IN_PLACE:
                                    finale_phase, finale_far, finale_dance_t0 = 2, False, finale_t0     # he dances where he is: nobody moves him
                                else:
                                    finale_phase = 1 if float(pos[2]) > front_z else 0
                                    finale_far = finale_phase == 0 and (math.hypot(float(pos[0] - night2_pos[0]), float(pos[2] - night2_pos[2])) > 3.0
                                                                        or abs(float(pos[1] - night2_pos[1])) > 1.0)
                                    if finale_far:
                                        fade_target, fade_rate = 1.0, 2.5   # black screen, then he is put at the front door
                                start_hus()
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_f and flash_near():
                flash_taken, flash_on = True, True                  # F next to the flashlight: he takes it and its light comes on
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_f and flash_taken and scene == "house":
                flash_on = not flash_on                             # F again: light off / on
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_F9:
                print(f"FLASHLIGHT_HOUSE_POS = ({float(pos[0]) / HOUSE_SCALE:.2f}, {float(pos[2]) / HOUSE_SCALE:.2f})   # where you stand now (house units)")
            elif e.type == pygame.KEYDOWN and e.key in (pygame.K_r, pygame.K_l) and pillow_near(pos):
                pillow_goal = 1.0 if e.key == pygame.K_r else 0.0      # R = a bit to the right, L = back to the left
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_j and finale_t0 is None:
                if jump_height <= 0.001:
                    jump_velocity = JUMP_SPEED
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_y and lost_t >= LOST_PROMPT_SEC:
                if blind is not None and blind.caught:
                    retry_fight = True                              # the Blind got you: just the fight again
                else:
                    replay = True
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_n and lost_t >= LOST_PROMPT_SEC:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_F3:
                show_fps = not show_fps
                if not show_fps:
                    pygame.display.set_caption(base_caption)
            elif e.type == pygame.MOUSEWHEEL:
                # Responsive zoom target; the camera eases toward it smoothly.
                cam_target_distance = max(CAM_ZOOM_MIN, min(CAM_ZOOM_MAX, cam_target_distance - e.y * CAM_ZOOM_STEP))
            elif e.type == getattr(pygame, "WINDOWFOCUSGAINED", -1):
                pygame.event.set_grab(True)
                pygame.mouse.get_rel()

        if want_open and not computer_open:
            computer_open, open_t = True, 0.0
            # Always look at the monitor from its front, never from wherever Courage happens to stand.
            comp_dir0 = comp_front.copy()
            chat.on_open()
            pygame.mouse.set_visible(True)
            try:
                pygame.key.start_text_input()
            except Exception:
                pass
        if want_close and computer_open:
            computer_open = False
            pygame.mouse.set_visible(False)
            try:
                pygame.key.stop_text_input()
            except Exception:
                pass
            pygame.mouse.get_rel()
        want_open = want_close = False

        if retry_fight:                             # "FIGHT AGAIN?" -> yes: back at the front door, full hearts, the Blind screams again
            retry_fight = False
            blind.reset()
            player_hp, hurt_t, hurt_flash, shot_cd = PLAYER_HEARTS, 0.0, 0.0, 0.0
            seen_tired, miss_hinted = False, False
            pos[:] = night2_pos
            ground_y = float(night2_pos[1])
            heading, cam_yaw, pitch = math.pi, math.pi, 0.1         # looking out of the door
            jump_height, jump_velocity = 0.0, 0.0
            if front_door is not None:
                front_door.press_open()
            blind.appear()
            start_boss_music()
            blind_scream()
            lost_t = -1.0
            pygame.mouse.get_rel()

        if replay:                                  # "REPLAY GAME?" -> yes: start everything again
            replay = False
            pos[:] = respawn_pos
            ground_y = float(respawn_pos[1])
            heading, pitch = 0.0, 0.25
            cam_yaw = heading + (0.0 if CAM_START_FRONT else math.pi)
            cam_distance = cam_target_distance = CAM_DISTANCE
            jump_height, jump_velocity = 0.0, 0.0
            fp_k = 1.0 if FIRST_PERSON else 0.0
            for dr in interactive:
                dr.reset()
            pillow_off, pillow_goal = 0.0, 0.0
            wolf.reset()
            if lurker is not None:
                lurker.reset()
            if blind is not None:
                blind.reset()
            gun_taken, knock_done, key_msg_t0 = False, False, None
            flash_taken, flash_on = False, False
            finale_t0, finale_phase, finale_far = None, 0, False
            player_hp, hurt_t, hurt_flash, shot_cd = PLAYER_HEARTS, 0.0, 0.0, 0.0
            seen_tired, miss_hinted = False, False
            lurker_sit_said = False
            scene, basement_task, br_phase, br_floor_gone, giant_on = "house", 0, None, False, False
            fade_a, fade_target, br_shake = 0.0, 0.0, 0.0
            lost_t = -1.0
            go_up_t0 = None
            sunrise_t0 = None
            chat_base = sum(1 for r, _ in chat.msgs if r == "user")
            lights_msgs = 0
            night_t0, night_amt, mic_level, bar_alpha = None, 0.0, 0.0, 0.0
            night_no, n1_over, next_song_t = 1, False, None
            pygame.mixer.music.load(music_path)     # (the finale had switched to the HUS song)
            pygame.mixer.music.play(-1)             # music starts from the top again, so night falls after 23 s again
            game_t0 = time.perf_counter()
            music_start_pc = game_t0
            animator.set_state("idle")
            pygame.mouse.get_rel()

        dx, dy = pygame.mouse.get_rel()
        dx = max(-MOUSE_MAX_STEP, min(MOUSE_MAX_STEP, dx))
        dy = max(-MOUSE_MAX_STEP, min(MOUSE_MAX_STEP, dy))
        if computer_open or br_phase in ("dark", "fall2"):
            dx = dy = 0                      # the mouse is a cursor on the computer / the camera is locked on the way the Lurker comes from
        cam_yaw -= dx * MOUSE_SENS * (RUN_MOUSE_BOOST if (prev_state == "run" and fp_k < 0.5) else 1.0)   # mouse rotates camera horizontally (faster while running)
        pitch = max(PITCH_MIN, min(PITCH_MAX, pitch + dy * MOUSE_SENS))  # camera vertically

        keys = pygame.key.get_pressed()
        # Keyboard zoom is useful when the mouse wheel is unavailable.
        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            cam_target_distance = max(CAM_ZOOM_MIN, cam_target_distance - 12.0 * dt)
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            cam_target_distance = min(CAM_ZOOM_MAX, cam_target_distance + 12.0 * dt)
        cam_distance += (cam_target_distance - cam_distance) * min(1.0, CAM_ZOOM_SMOOTH * dt)
        is_sitting = keys[pygame.K_h]
        # Page Up / Page Down tilt the camera without changing Courage's heading.
        if keys[pygame.K_PAGEUP]:
            pitch = min(PITCH_MAX, pitch + 1.0 * dt)
        if keys[pygame.K_PAGEDOWN]:
            pitch = max(PITCH_MIN, pitch - 1.0 * dt)
        if fp_k > 0.5:                                         # first person: look up / down, but never flip over
            pitch = max(-FP_PITCH_LIMIT, min(FP_PITCH_LIMIT, pitch))
        # Movement is camera-relative: S forward, W backward, A/D sideways.
        # R runs in the selected direction; R alone runs away from the camera (same as W), so the
        # run direction follows the mouse exactly like walking does.
        forward = np.array([math.sin(cam_yaw), 0.0, math.cos(cam_yaw)], np.float32)
        right = np.array([math.cos(cam_yaw), 0.0, -math.sin(cam_yaw)], np.float32)
        move = np.zeros(3, np.float32)
        if keys[pygame.K_s]:
            move += forward
        if keys[pygame.K_w]:
            move -= forward
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            move += right
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            move -= right
        running_key = keys[pygame.K_r]
        cur_col = br_col if scene == "backrooms" else col          # the Backrooms have their own walls and floor
        if (wolf.state == "attack" or wolf.caught or computer_open or finale_t0 is not None
                or (blind is not None and blind.caught)
                or br_phase not in (None, "walk")):   # caught, at the computer, the finale, or the Backrooms fall / dark: no walking
            move[:] = 0.0
            running_key = False
        if running_key and not np.any(move):
            move -= forward        # R alone = run away from the camera, following the mouse like W
        moving = np.linalg.norm(move) > 1e-6
        state = "run" if running_key and moving else "walk" if moving else "idle"
        if moving:
            move /= np.linalg.norm(move)  # prevent diagonal movement from being faster
            move_heading = math.atan2(-float(move[0]), -float(move[2]))
            heading = move_heading
        speed = RUN_SPEED if running_key else WALK_SPEED
        step = move * speed * dt
        # Walls, floors, stairs and furniture come from the real house geometry.
        # He slides along walls, climbs low steps, and stops if completely blocked.
        if moving:
            hit = cur_col.step(ground_y, float(pos[0]), float(pos[2]), float(step[0]), float(step[2]))
            if hit is None:
                state = "idle"                    # pressed against a wall: stop the walk animation
            else:
                pos[0], ground_y, pos[2] = hit
        if br_phase not in ("fall", "fall2"):
            pos[1] += (ground_y - pos[1]) * min(1.0, 14.0 * dt)     # ease up/down stairs and sills
        if fp_k > 0.5 and finale_t0 is None:
            heading = cam_yaw                                       # first person: he faces where you look (this is also where the gun points)

        # ---- FINALE (after the Blind dies): Courage walks outside by himself, then dances; you cannot control him ----
        dance_yaw, dance_hop, dance_squash = 0.0, 0.0, 1.0
        if finale_t0 is not None:
            is_sitting = False
            state = "idle"
            if finale_far and fade_a >= 0.98:                       # the screen is black: he is put just inside the front door
                pos[:] = night2_pos
                ground_y = float(night2_pos[1])
                jump_height, jump_velocity = 0.0, 0.0
                finale_far, fade_target = False, 0.0
            if time.perf_counter() - finale_t0 >= FINALE_WALK_DELAY and finale_phase < 2 and not finale_far:
                _tx, _tz = finale_wps[finale_phase]
                _vx, _vz = _tx - float(pos[0]), _tz - float(pos[2])
                _dist = math.hypot(_vx, _vz)
                if _dist < 0.12:
                    finale_phase += 1
                    finale_stuck = 0.0
                    if finale_phase == 2:
                        finale_dance_t0 = time.perf_counter()
                else:
                    heading = math.atan2(-_vx, -_vz)
                    _st = min(_dist, WALK_SPEED * dt)
                    _hit = col.step(ground_y, float(pos[0]), float(pos[2]), _vx / _dist * _st, _vz / _dist * _st)
                    state = "walk"
                    if _hit is None or math.hypot(_hit[0] - float(pos[0]), _hit[2] - float(pos[2])) < _st * 0.3:
                        finale_stuck += dt
                        if finale_stuck > 1.2:                      # stuck on something: step straight to the point
                            _gy = col.snap(_tx, _tz, ground_y + 0.3)
                            pos[0], pos[2] = _tx, _tz
                            if _gy is not None:
                                ground_y = _gy
                            finale_stuck = 0.0
                    else:
                        pos[0], ground_y, pos[2] = _hit
                        finale_stuck = 0.0
            elif finale_phase >= 2:                                 # out in the yard: he faces the camera and dances
                _dt = time.perf_counter() - finale_dance_t0
                heading = cam_yaw + math.pi
                _mv, _u = int(_dt // DANCE_MOVE_SEC) % 4, (_dt % DANCE_MOVE_SEC) / DANCE_MOVE_SEC
                state = "walk"                                      # his legs keep stepping to the beat
                if _mv == 0:                                        # spin
                    dance_yaw = 4.0 * math.pi * _u
                elif _mv == 1:                                      # hop
                    dance_hop = 0.09 * abs(math.sin(_dt * 7.0))
                elif _mv == 2:                                      # sway + bounce
                    dance_yaw = 0.5 * math.sin(_dt * 5.0)
                    dance_squash = 1.0 + 0.10 * math.sin(_dt * 10.0)
                else:                                               # twist-hop
                    dance_yaw = 0.9 * math.sin(_dt * 8.0)
                    dance_hop = 0.06 * abs(math.sin(_dt * 8.0))
        if YELL_ON_RUN and state == "run" and prev_state != "run" and yell_sound is not None:      # he starts running: he yells (off by default)
            if yell_channel is None or not yell_channel.get_busy():
                yell_channel = yell_sound.play()
        prev_state = state

        # J jump: visual vertical motion while floor collision stays grounded.
        if jump_height > 0.0 or jump_velocity > 0.0:
            jump_velocity -= GRAVITY * dt
            jump_height += jump_velocity * dt
            if jump_height <= 0.0:
                jump_height, jump_velocity = 0.0, 0.0

        for dr in interactive:
            dr.update(dt, pos)
        pillow_off += max(-PILLOW_SPEED * dt / PILLOW_SHIFT, min(PILLOW_SPEED * dt / PILLOW_SHIFT, pillow_goal - pillow_off))

        # ---- MORNING 2: the Backrooms ----
        _bn = time.perf_counter()
        br_shake = max(0.0, br_shake - dt * 0.8) if not giant_on else 1.0
        fade_a += max(-fade_rate * dt, min(fade_rate * dt, fade_target - fade_a))
        if (scene == "house" and basement_task == 1 and br_ready and finale_t0 is None and not wolf.caught
                and not computer_open and ground_y < BASEMENT_DEPTH_Y):
            # he went down into the basement: teleport into the Backrooms right away
            basement_task = 2
            br_return_pos, br_return_gy = pos.copy(), float(ground_y)
            br_return_cam = (cam_yaw, pitch, cam_target_distance, heading)
            scene, br_phase, br_t0, br_floor_gone = "backrooms", "walk", _bn, False
            pos[:] = br_spawn
            ground_y = float(br_spawn[1])
            heading, pitch, cam_yaw = math.pi / 2, 0.22, math.pi / 2          # he looks west, down the long hall
            cam_distance = cam_target_distance = BACKROOMS_CAM_DISTANCE
            jump_height, jump_velocity = 0.0, 0.0
            fade_a, fade_target = 0.0, 0.0
            giant_on = False
            sub_q.clear()
            sub_cur = False
            try:
                pygame.mixer.music.load(br_song_path)
                pygame.mixer.music.set_volume(BACKROOMS_SONG_VOLUME)
                pygame.mixer.music.play(-1)
            except Exception as e:
                print(f"(couldn't play {BACKROOMS_SONG}: {e})")
            say(BACKROOMS_LINE_1, delay=BACKROOMS_LINE_DELAY)
            say(BACKROOMS_LINE_2, delay=0.4)
            print("Courage went down - the Backrooms!")
        elif scene == "backrooms":
            if br_phase == "walk":
                if _bn - br_t0 >= BACKROOMS_FALL_AFTER:                       # the floor disappears
                    br_phase, br_t1, br_floor_gone, br_vy = "fall", _bn, True, 0.0
                    br_fall0 = _bn
                    fade_target, fade_rate = 0.0, 1.0
                    # (no scream on the first fall - the sound just goes away)
                    print("Backrooms: the floor is gone!")
            elif br_phase in ("fall", "fall2"):
                _ft = _bn - br_t1
                br_vy -= GRAVITY * dt
                pos[1] += br_vy * dt
                if giant_on:                                                  # (he keeps crawling while Courage falls)
                    giant_anim.update(dt)
                if br_phase == "fall":
                    if _ft >= BACKROOMS_FALL_SEC - 1.3:
                        fade_target, fade_rate = 1.0, 1.0
                    if _ft >= BACKROOMS_FALL_SEC:                             # he lands in the dark
                        br_phase, br_t1 = "dark", _bn
                        pos[1] = float(br_spawn[1])
                        ground_y = float(br_spawn[1])
                        heading = cam_yaw                                      # he faces away from the camera, into the dark
                        pitch = 0.0                                            # first person, looking straight ahead (the way the Lurker will come)
                        br_vy = 0.0
                        fade_a, fade_target, fade_rate = 1.0, 0.0, 1.4
                else:
                    if fade_a >= 0.999 and _ft >= 0.9:
                        br_phase, br_t1 = "black", _bn
            elif br_phase == "dark":
                _dk = _bn - br_t1
                state = "idle"
                if not giant_on and _dk >= GIANT_APPEAR_DELAY:
                    if giant_anim is not None:                                # the Lurker is suddenly there, right at your face
                        _crawl = (JUMPSCARE_POSE == "crawl")
                        giant_scale = JUMPSCARE_SCALE_CRAWL if _crawl else JUMPSCARE_SCALE_DIE
                        _front = 0.61 if _crawl else 0.82                     # how far in front of his origin his front-most point is (his own units)
                        if _crawl:
                            giant_anim.start_now(GIANT_CRAWL_CLIP, JUMPSCARE_CRAWL_RATE, 0.2)    # already crawling the moment he appears
                        else:
                            giant_anim.hold("die", JUMPSCARE_DIE_T)           # the part of Die where he already lies on the ground
                        js_dist_end = JUMPSCARE_FACE_GAP + _front * giant_scale
                        giant_yaw = cam_yaw                                   # he faces the camera
                        js_t0 = _bn
                        giant_on = True
                        if scare_sound is not None:
                            scare_sound.play()                                # the same sound as night 2
                        print("Backrooms: the Lurker jumpscare!", JUMPSCARE_POSE)
                    elif _dk >= 3.0:
                        giant_on = False
                        br_phase, br_t1, br_vy = "fall2", _bn, 0.0
                        fade_target, fade_rate = 1.0, 1.7
                if giant_on:
                    giant_anim.update(dt)
                    _u = min(1.0, (_bn - js_t0) / max(JUMPSCARE_LUNGE_SEC, 1e-3))
                    _d = js_dist_end + JUMPSCARE_START_GAP * (1.0 - _u * _u)  # lunges at you: slow start, hits fast
                    _ahead = np.array([-math.sin(cam_yaw), 0.0, -math.cos(cam_yaw)], np.float32)
                    giant_pos = pos + _ahead * _d
                    giant_pos[1] = float(pos[1])
                    if _bn - js_t0 >= JUMPSCARE_LUNGE_SEC + JUMPSCARE_HOLD_SEC:    # Courage falls again
                        br_phase, br_t1, br_vy = "fall2", _bn, 0.0
                        fade_target, fade_rate = 1.0, 1.7
                        if yell_sound is not None:
                            yell_sound.play()
            elif br_phase == "black":
                giant_on = False
                if _bn - br_t1 >= BACKROOMS_BLACK_SEC:
                    # back in the basement, exactly where he was left - and night 3 begins
                    scene, br_phase, br_floor_gone, basement_task = "house", None, False, 3
                    pos[:] = br_return_pos
                    ground_y = br_return_gy
                    cam_yaw, pitch, cam_target_distance, heading = br_return_cam
                    cam_distance = cam_target_distance
                    jump_height, jump_velocity, br_vy = 0.0, 0.0, 0.0
                    try:
                        pygame.mixer.music.load(music_path)
                        pygame.mixer.music.set_volume(MUSIC_VOLUME)
                        pygame.mixer.music.play(-1, start=NIGHT_START_SEC)
                    except Exception:
                        try:
                            pygame.mixer.music.play(-1)
                        except Exception:
                            pass
                    game_t0 = music_start_pc = _bn - NIGHT_START_SEC
                    night_no, n1_over, next_song_t = 3, False, None
                    night_t0, sunrise_t0 = None, None
                    fade_target, fade_rate = 0.0, 0.9
                    print("Back in the basement - NIGHT 3")

        if JUMPSCARE_SILENT and scene == "backrooms" and br_phase in ("fall", "dark", "fall2", "black"):
            try:                                                # the Backrooms song fades away while he falls: the dark is silent
                pygame.mixer.music.set_volume(BACKROOMS_SONG_VOLUME * max(0.0, 1.0 - (_bn - br_fall0) / 0.7))
            except Exception:
                pass

        # ---- night: falls NIGHT_START_SEC seconds after the start, world fades to dark blue ----
        now_pc = time.perf_counter()
        if night_no in (1, 2) and not n1_over and sunrise_t0 is not None and now_pc - sunrise_t0 >= SUNRISE_SEC:
            n1_over = True                     # the sun has risen: take off the night (title, label, sound bar) ...
            night_t0 = None
            sl = song_length()                     # ... and wait for the song to finish
            next_song_t = music_start_pc + (math.floor((now_pc - music_start_pc) / sl) + 1) * sl
            print(f"Night {night_no} is over - waiting for the song to finish")
            if night_no == 1:
                muriel_task = 1                    # morning 2: go and talk to Muriel
            elif night_no == 2 and br_ready:
                basement_task = 1                  # the sun rose after night 2: "GO TO THE BASEMENT"
        if (night_no == 1 and n1_over and muriel_t0 is not None and now_pc - muriel_t0 >= NIGHT2_AFTER_MURIEL_SEC
                and basement_task not in (1, 2)):
            try:                                        # night 2 starts right now (the song jumps to the moment night falls)
                pygame.mixer.music.play(-1, start=NIGHT_START_SEC)
            except Exception:
                try:
                    pygame.mixer.music.play(-1)
                except Exception:
                    pass
            game_t0 = music_start_pc = now_pc - NIGHT_START_SEC
            night_no, n1_over, next_song_t = 2, False, None
            night_t0, sunrise_t0, muriel_t0 = None, None, None
            print(f"You talked to Muriel - night 2 comes after {NIGHT2_AFTER_MURIEL_SEC} seconds")
        if n1_over and next_song_t is not None and now_pc >= next_song_t and basement_task not in (1, 2):
            game_t0 = music_start_pc = next_song_t      # the song starts again: its first seconds are daytime, like at the very start
            night_no, n1_over, next_song_t = night_no + 1, False, None
            night_t0, sunrise_t0 = None, None
            print(f"The song started again - night {night_no} comes after", NIGHT_START_SEC, "seconds")
        if night_no == 3 and sunrise_t0 is not None and not n1_over and now_pc - sunrise_t0 >= SUNRISE_SEC:
            n1_over = True                     # the sun has risen: night 3 is over (the HUS song just keeps playing)
            night_t0 = None
        t_game = now_pc - game_t0
        if night_t0 is None and not n1_over and t_game >= NIGHT_START_SEC:
            night_t0 = NIGHT_START_SEC
            if night_no == 1:
                print(f"NIGHT {NIGHT_NUMBER} - HIDE!")
                say("THE BATHROOM THE BATHROOM", delay=NIGHT_TITLE_SEC)      # when "HIDE!" appears
            else:
                print(f"NIGHT {night_no}")
                if night_no == 2:
                    if muriel_task == 1:
                        muriel_task = 2        # night is here: the Muriel task is over
                    lurker_sit_said = False
                    if bell_sound is not None:
                        bell_sound.play()      # the bell rings the moment "NIGHT 2" appears
                    if lurker is not None:
                        lurker.reset()
                        for dr in doors:       # the front door is shut again, waiting for you to open it
                            if dr.name == LURKER_DOOR:
                                dr.press_close(pos)
                elif night_no == 3:
                    gun_taken, knock_done, key_msg_t0 = False, False, None
                    if lurker is not None and not lurker.active:
                        lurker.force_sit()                  # he stays in the kitchen, drinking, until the end of the game
                    if blind is not None:
                        blind.reset()
                    player_hp, hurt_t, hurt_flash, shot_cd = PLAYER_HEARTS, 0.0, 0.0, 0.0
                    if front_door is not None:
                        front_door.press_close(pos)         # the front door is shut and will not open yet
        night_age = (t_game - night_t0) if night_t0 is not None else -1.0
        night_amt = 0.0 if night_age < 0 else min(1.0, night_age / NIGHT_FADE_SEC)
        if night_no == 3 and night_age >= KNOCK_DELAY_SEC and not knock_done:
            knock_done = True
            if knock_sound is not None:
                knock_sound.play()             # knock-knock at the door

        # ---- sound bar: only while Courage is inside the hiding place at night ----
        hiding = night_no == 1 and night_age >= 0 and in_bathroom(pos)
        target_level = max(0.0, (mic.raw - MIC_NOISE_FLOOR) * MIC_GAIN)
        if keys[pygame.K_m]:
            target_level = max(target_level, 0.85)
        target_level = min(1.0, target_level)
        mic_level += (target_level - mic_level) * min(1.0, (25.0 if target_level > mic_level else 2.5) * dt)
        bar_alpha = min(1.0, bar_alpha + dt / 0.4) if hiding else max(0.0, bar_alpha - dt / 0.25)

        # ---- werewolf: appears outside the moment night falls; hears the sound bar, sees you, attacks ----
        if night_no == 1 and night_age >= 0 and not wolf.active:
            wolf.activate()
        wolf.armed = wolf.went_down and sum(1 for r, _ in chat.msgs if r == "user") - lights_msgs > chat_base   # you talked to ChatGPT
        wolf.outside = float(pos[2]) > front_z and float(pos[1]) < 3.0                           # ... and ran out of the house
        wolf.update(dt, pos, mic_level if hiding else 0.0)      # he only hears you inside the bathroom (where the bar is)
        # ---- night 3: the boss fight ----
        blind_aimed = False
        if blind is not None:
            fight_live = blind.active and blind.state != "dead" and finale_t0 is None
            if fight_live:
                shot_cd = max(0.0, shot_cd - dt)
                hurt_t = max(0.0, hurt_t - dt)
                hurt_flash = max(0.0, hurt_flash - dt / 0.6)
                if gun_taken and not blind.caught:
                    _fw = np.array([-math.sin(heading), 0.0, -math.cos(heading)], np.float32)
                    _tb = blind.pos - pos
                    _tb[1] = 0.0
                    _db = float(np.linalg.norm(_tb))
                    blind_aimed = (1e-4 < _db <= BLIND_FIGHT_RANGE
                                   and abs(float(blind.pos[1] - pos[1])) < 1.5
                                   and float(np.dot(_fw, _tb / _db)) >= math.cos(math.radians(BLIND_FIGHT_AIM_DEG))
                                   and blind.visible_from(pos))
            _lit_torch = ((torch_pos, torch_dir) if (fight_live and flash_taken and flash_on and scene == "house" and not computer_open) else None)
            # It all depends on WHERE YOU ARE, not on the doors:
            #  - you are OUTSIDE: he runs after you the moment he sees you (closing a door behind you changes nothing)
            #  - you are INSIDE and the doors are shut: he cannot get in, he runs around the house
            #  - you are INSIDE and a way in is open (front door / outside cellar door): he comes the moment he sees you
            # Once he is chasing he keeps chasing, unless you are inside and every way in is shut.
            _inside = bool(in_house_box(pos) and not in_house_box(blind.pos))                        # you are in the house, he is outside
            _way_in = bool((front_door is not None and front_door.is_open) or hatch.is_open)
            if blind.state == "prowl":
                _sees = bool(math.hypot(float(pos[0] - blind.pos[0]), float(pos[2] - blind.pos[2])) <= BLIND_SIGHT_RANGE and blind.visible_from(pos))
                _sheltered = not (_sees and (_way_in or not _inside))
            else:
                _sheltered = bool(_inside and not _way_in)
            _ev = None if (computer_open and BLIND_PAUSE_AT_COMPUTER) else blind.update(dt, pos, bool(fight_live and state == "run"), _lit_torch, _sheltered)
            if blind.pain_event:
                blind.pain_event = False
                if BLIND_PAIN_SOUND:
                    blind_scream(pain=True)                         # the light hit his face: he screams
            if blind.state == "tired":
                seen_tired = True
            if _ev == "claw" and fight_live and hurt_t <= 0.0 and not blind.caught:
                player_hp -= 1                                      # his claw landed
                hurt_t, hurt_flash = BLIND_HURT_COOLDOWN, 1.0
                if hit_sound is not None:
                    hit_sound.play()
                print(f"The Blind hit you - {player_hp} hearts left")
                if player_hp <= 0:
                    player_hp = 0
                    blind.caught = True                             # YOU LOST
                    try:
                        pygame.mixer.music.fadeout(1500)
                    except Exception:
                        pass
        if lurker is not None:
            # Play the Granny sting exactly when the 5-second door-opening wait ends
            # and the Lurker changes from standing still to sprinting.
            if (night_no == 2 and lurker.active and lurker.state == "delay"
                    and lurker.t + dt >= LURKER_DELAY_SEC and scare_sound is not None):
                scare_sound.play()
            lurker.update(dt, pos)
            if night_no == 2 and night_age >= 0:
                if lurker.state == "sit" and lurker.drinks >= 1 and lurker.song_end is None:      # he sat down and took his first sip: the morning comes in 5 s
                    lurker.song_end = now_pc + MORNING3_AFTER_SIP_SEC
                    print(f"Night 2: the sun rises {MORNING3_AFTER_SIP_SEC} seconds after his first sip")
                if sunrise_t0 is None and lurker.song_end is not None and now_pc >= lurker.song_end:
                    sunrise_t0 = time.perf_counter()            # the song ended: the morning rises (he stays sitting and drinking)
                    print("Night 2: the sun rises")
        # ---- house lights: typed at the computer; the inside of the house lights up and (night 1) the werewolf dies from it ----
        if night_age < 0:
            lights_on, lights_kill_t0, lights_cmd, lights_killed = False, None, False, False
        if chat.lights_signal:
            chat.lights_signal, lights_cmd = False, True
            lights_msgs += 1                                    # that message was for the lights, not "talking to ChatGPT" (does not arm the werewolf)
        if lights_cmd:
            lights_cmd = False
            if night_age >= 0 and sunrise_t0 is None and not lights_on:
                lights_on = True
                lights_kill_t0 = time.perf_counter() if night_no == 1 else None
                print("The house lights are ON")
        lights_amt += max(-dt / HOUSE_LIGHT_FADE_SEC, min(dt / HOUSE_LIGHT_FADE_SEC, (1.0 if lights_on else 0.0) - lights_amt))
        if lights_kill_t0 is not None and time.perf_counter() - lights_kill_t0 >= LIGHT_KILL_DELAY_SEC:
            if wolf.light_kill():
                lights_killed = True
            if lights_killed or wolf.state in ("dead", "attack") or wolf.caught:
                lights_kill_t0 = None
        if night_no == 1 and wolf.state == "dead" and sunrise_t0 is None:
            # His death alone does not start the sunrise: the sun rises the moment
            # Courage goes down to the first (ground) floor.
            if float(pos[1]) < sun_floor_y:
                sunrise_t0 = time.perf_counter()
        if sunrise_t0 is not None:                              # the sun rises: the sky turns from night to day
            night_amt = min(night_amt, max(0.0, 1.0 - (time.perf_counter() - sunrise_t0) / SUNRISE_SEC))
        lost_t = (max(lost_t, 0.0) + dt) if (wolf.caught or (blind is not None and blind.caught)) else -1.0

        # ---- computer: near it? ChatGPT answers arrive; "GO UP!" timer ----
        near_pc = (math.hypot(float(pos[0] - comp_world[0]), float(pos[2] - comp_world[2])) <= COMPUTER_REACH
                   and abs(float(pos[1]) - (float(comp_world[1]) - COMPUTER_FLOOR_DY)) < 1.0)
        chat.poll()
        if computer_open:
            open_t += dt
            if wolf.state == "attack" or wolf.caught:           # he got you: the screen goes away
                computer_open = False
                pygame.mouse.set_visible(False)
        if wolf.went_down and go_up_t0 is None:
            go_up_t0 = time.perf_counter()
        elif not wolf.went_down:
            go_up_t0 = None

        animator.set_state(state)
        animator.update(dt)
        G = glb.global_mats(*animator.pose())

        # Character faces the direction of travel. The mouse only orbits the camera.
        render_heading = heading + dance_yaw
        sit_scale_y = (0.68 if is_sitting else 1.0) * dance_squash  # simple scared crouch until a sit animation exists in the GLB
        model = (m_translate(pos + np.array([0.0, jump_height + dance_hop, 0.0], np.float32)) @ m_roty(render_heading + math.radians(90 + MODEL_YAW_DEG))
                 @ m_scale3(scale, scale * sit_scale_y, scale) @ m_translate(-center))

        # third-person camera behind him
        cam_dir = np.array([-math.sin(cam_yaw), 0.0, -math.cos(cam_yaw)], np.float32)
        eye = pos - cam_dir * (cam_distance * math.cos(pitch)) + np.array([0, CAM_HEIGHT * 0.4 + cam_distance * math.sin(pitch), 0], np.float32)
        target = pos + np.array([0, CHAR_HEIGHT * 0.55, 0], np.float32)
        # pull the camera in front of walls / roof / ground so it never ends up inside the house
        to_eye = eye - target
        dist = float(np.linalg.norm(to_eye))
        if dist > 1e-4 and br_phase not in ("fall", "dark", "fall2", "black"):
            eye = target + to_eye / dist * cur_col.ray_distance(target, to_eye / dist, dist)
        # FIRST PERSON: we are Courage's eyes. It flies out into third person when the dance starts (after the Blind is shot).
        fp_k += max(-dt / FP_BLEND_SEC, min(dt / FP_BLEND_SEC, (1.0 if (FIRST_PERSON and finale_t0 is None) else 0.0) - fp_k))
        fp_fov = 60.0
        if fp_k > 0.0:
            fp_sit += ((0.68 if is_sitting else 1.0) - fp_sit) * min(1.0, 10.0 * dt)     # the eyes go down when he sits scared (H)
            _el = -max(-FP_PITCH_LIMIT, min(FP_PITCH_LIMIT, pitch))                       # mouse down = look down
            _fe = pos + np.array([0.0, CHAR_HEIGHT * FP_EYE_K * fp_sit + jump_height, 0.0], np.float32)
            _fd = np.array([-math.sin(cam_yaw) * math.cos(_el), math.sin(_el), -math.cos(cam_yaw) * math.cos(_el)], np.float32)
            _k = fp_k * fp_k * (3.0 - 2.0 * fp_k)
            eye = eye + (_fe - eye) * _k
            target = target + (_fe + _fd - target) * _k
            fp_fov = 60.0 + (FP_FOV_DEG - 60.0) * _k
        # ---- sitting at the computer: the camera flies to the REAL monitor in the house and the chat is drawn on its glass ----
        comp_k += max(-dt / COMPUTER_FLY_SEC, min(dt / COMPUTER_FLY_SEC, (1.0 if computer_open else 0.0) - comp_k))
        if comp_k > 0.0:
            _ca, _cs = math.cos(math.radians(comp_tune["rot"])), math.sin(math.radians(comp_tune["rot"]))
            _cd = np.array([comp_dir0[0] * _ca + comp_dir0[2] * _cs, 0.0, -comp_dir0[0] * _cs + comp_dir0[2] * _ca], np.float32)
            _ce = comp_world + _cd * COMPUTER_CAM_DIST
            _k = comp_k * comp_k * (3.0 - 2.0 * comp_k)
            eye = eye + (_ce - eye) * _k
            target = target + (comp_world - target) * _k
            fp_fov = fp_fov + (COMPUTER_FOV - fp_fov) * _k
        fp_view = fp_k > 0.4 or comp_k > 0.3 or (scene == "backrooms" and br_phase in ("dark", "fall2"))     # no Courage model when we are his eyes / at the PC
        if scene == "backrooms" and br_phase in ("dark", "fall2"):
            eye = pos + np.array([0.0, CHAR_HEIGHT * JUMPSCARE_EYE_K, 0.0], np.float32)
            target = eye + cam_dir                                             # locked: looking the way the Lurker comes from
        if lurker is not None and lurker.shake > 0.0:           # the jumpscare shakes the screen
            eye = eye + (np.random.uniform(-1.0, 1.0, 3) * LURKER_SHAKE * lurker.shake).astype(np.float32)
        if br_shake > 0.0:                                      # the huge Lurker shakes the screen
            eye = eye + (np.random.uniform(-1.0, 1.0, 3) * GIANT_SHAKE * br_shake).astype(np.float32)
        view = look_at(eye, target)
        if computer_open and comp_k > 0.999:                    # where the monitor's glass is on the window: project its corners
            _f = target - eye
            _f = _f / max(1e-6, float(np.linalg.norm(_f)))
            _r = np.cross(_f, np.array([0.0, 1.0, 0.0], np.float32))
            _r = _r / max(1e-6, float(np.linalg.norm(_r)))
            _c = comp_world + _r * comp_tune["dx"] + np.array([0.0, comp_tune["dy"], 0.0], np.float32)
            _hw, _hh = COMPUTER_SCREEN_W * comp_tune["s"] * comp_tune["w"] / 2, COMPUTER_SCREEN_H * comp_tune["s"] * comp_tune["h"] / 2
            _P = perspective(math.radians(fp_fov), WINDOW_SIZE[0] / WINDOW_SIZE[1], 0.05, 500.0) @ view
            _xs, _ys = [], []
            for _sx_ in (-1, 1):
                for _sy_ in (-1, 1):
                    _q = _P @ np.array([*(_c + _r * _hw * _sx_ + np.array([0.0, _hh * _sy_, 0.0], np.float32)), 1.0], np.float32)
                    _xs.append((_q[0] / _q[3] * 0.5 + 0.5) * SW)
                    _ys.append((1.0 - (_q[1] / _q[3] * 0.5 + 0.5)) * SH)
            scr[:] = [min(_xs), min(_ys), max(_xs) - min(_xs), max(_ys) - min(_ys)]
            _hb = max(26.0, scr[3] * 0.085)
            x_rect = (scr[0] + scr[2] - _hb * 1.3 - 4, scr[1] + 4, _hb * 1.3, _hb - 8)
            set_chat_font(int(max(12, min(40, scr[3] / 16))))

        # Courage walks up to / passes by Eustace -> "Stupid dog!"  (once per visit; walk away to hear it again)
        if stupid_sound is not None and eustace_pos is not None:
            d_eu = math.hypot(float(pos[0]) - float(eustace_pos[0]), float(pos[2]) - float(eustace_pos[2]))
            if (d_eu < EUSTACE_NEAR and abs(float(pos[1]) - float(eustace_pos[1])) < 1.2
                    and stupid_armed and not computer_open and not wolf.caught):
                stupid_sound.play()
                stupid_armed = False
            elif d_eu > EUSTACE_NEAR * 1.3:
                stupid_armed = True

        _fog_on = (FOG_ENABLED and blind is not None and blind.active and blind.state != "dead"
                   and night_no == 3 and scene == "house" and finale_t0 is None)
        fog_amt += max(-dt / FOG_FADE_OUT_SEC, min(dt / FOG_FADE_IN_SEC, (1.0 if _fog_on else 0.0) - fog_amt))
        if scene == "backrooms":
            glClearColor(0.0, 0.0, 0.0, 1.0)
        else:
            _sky = [DAY_SKY[i] + (NIGHT_SKY[i] - DAY_SKY[i]) * night_amt for i in range(3)]
            glClearColor(*[_sky[i] + (FOG_COLOR[i] - _sky[i]) * fog_amt for i in range(3)], 1.0)     # the sky turns into the fog
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(prog)
        # the basement is dark; the flashlight (in his hand, light on) shows the way - the beam starts at his eyes and goes where he looks
        base_amt += ((1.0 if (scene == "house" and not computer_open and float(ground_y) < BASEMENT_DEPTH_Y) else 0.0) - base_amt) * min(1.0, 6.0 * dt)
        chat.has_flashlight = flash_taken
        if scene != "house":
            _where = "somewhere strange, not in the house"
        elif float(ground_y) < BASEMENT_DEPTH_Y:
            _where = "basement"
        else:
            _hy = float((inv_house_model @ np.array([pos[0], ground_y, pos[2], 1.0], np.float32))[1])     # floor height in house units
            _where = "attic (next to the computer)" if _hy > 4.2 else ("upstairs floor" if _hy > 1.2 else "ground floor")
        chat.game_state = (f"night {night_no}; Courage is in the {_where}; he {'already has' if flash_taken else 'does not have'} the flashlight yet"
                           f"{' (its light is on)' if (flash_taken and flash_on) else ''}")
        torch_on = flash_taken and flash_on and scene == "house" and not computer_open
        if fp_k > 0.5:
            torch_pos = np.asarray(eye, np.float32)
            torch_dir = np.asarray(target - eye, np.float32)
        else:
            torch_pos = pos + np.array([0.0, CHAR_HEIGHT * 0.7 + jump_height, 0.0], np.float32)
            torch_dir = np.array([-math.sin(heading), 0.0, -math.cos(heading)], np.float32)
        torch_dir = torch_dir / max(1e-6, float(np.linalg.norm(torch_dir)))
        glUniform1f(U["uBase"], base_amt)
        glUniform1f(U["uTorchOn"], 1.0 if torch_on else 0.0)
        glUniform3f(U["uTorchPos"], *[float(v) for v in torch_pos])
        glUniform3f(U["uTorchDir"], *[float(v) for v in torch_dir])
        glUniform4f(U["uTorchParam"], math.cos(math.radians(TORCH_CONE_DEG)), math.cos(math.radians(TORCH_CONE_DEG * 0.45)),
                    TORCH_RANGE, BASEMENT_DARKNESS)
        glUniform1f(U["uNight"], night_amt)
        glUniform1f(U["uNightK"], 1.0)
        glUniform1f(U["uFogAmt"], fog_amt if scene == "house" else 0.0)
        glUniform3f(U["uFogColor"], *FOG_COLOR)
        glUniform3f(U["uFogEye"], float(eye[0]), float(eye[1]), float(eye[2]))
        fog_out_k += max(-dt / FOG_OUTSIDE_FADE_SEC, min(dt / FOG_OUTSIDE_FADE_SEC, (0.0 if in_house_box(eye) else 1.0) - fog_out_k))
        glUniform2f(U["uFogRange"], FOG_START + (FOG_START_OUTSIDE - FOG_START) * fog_out_k, FOG_END + (FOG_END_OUTSIDE - FOG_END) * fog_out_k)
        glUniform1f(U["uLamp"], lights_amt if scene == "house" else 0.0)
        glUniform2f(U["uLampO"], float(col.o[0]), float(col.o[2]))
        glUniform2f(U["uLampSize"], col.nx * col.VS, col.nz * col.VS)
        glUniform1i(U["uLampTex"], 3)                       # texture unit 3 holds the "is there a roof above" map
        glUniformMatrix4fv(U["uProj"], 1, GL_TRUE, perspective(math.radians(fp_fov), WINDOW_SIZE[0] / WINDOW_SIZE[1], 0.05, 500.0) if (fp_k > 0.0 or comp_k > 0.0) else proj)
        glUniformMatrix4fv(U["uView"], 1, GL_TRUE, view)
        glUniform1i(U["uTex"], 0)

        if scene == "house":
            # A very slightly lower endless ground keeps the farmhouse's own terrain
            # visible instead of z-fighting with / being hidden by this background plane.
            glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, np.eye(4, dtype=np.float32))     # (the plane has a hole in world space now, so it must not follow Courage)
            glUniform1i(U["uMode"], 1)
            glUniform1i(U["uSkinned"], 0)
            glUniform1i(U["uHasTex"], 0)
            glUniform1f(U["uAlphaCut"], 0.0)
            glUniform4f(U["uColor"], 1, 1, 1, 1)
            glBindVertexArray(ground[0])
            glDrawElements(GL_TRIANGLES, ground[1], GL_UNSIGNED_INT, None)
            if desert is not None:                                   # cacti, rocks, dead trees, the road, the junkyard, dunes and mesas
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, np.eye(4, dtype=np.float32))
                glUniform1i(U["uMode"], 0)
                glUniform1i(U["uSkinned"], 0)
                glUniform1i(U["uHasTex"], 0)
                glUniform1f(U["uAlphaCut"], 0.0)
                glUniform4f(U["uColor"], 1, 1, 1, 1)
                glBindVertexArray(desert[0])
                glDrawElements(GL_TRIANGLES, desert[1], GL_UNSIGNED_INT, None)

            # Farmhouse and its surrounding scene stay fixed in the world while
            # Courage walks around and through its doorway.
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uCutOn"], 1)
            glUniform3f(U["uCutMin"], *cut_lo)
            glUniform3f(U["uCutMax"], *cut_hi)
            pillow_m = m_translate([pillow_off * PILLOW_SHIFT * c for c in PILLOW_RIGHT])
            hatch_m = hatch.house_mats()
            for hp in house.prims:
                if getattr(hp, "is_pillow", False):
                    extra_m = pillow_m
                elif getattr(hp, "hatch", None) is not None:
                    extra_m = hatch_m[hp.hatch]
                else:
                    extra_m = np.eye(4, dtype=np.float32)
                hm = house_model @ extra_m @ house_G[hp.node]
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, hm)
                glUniform1i(U["uSkinned"], 0)
                glUniform4f(U["uColor"], *hp.color)
                glUniform1f(U["uAlphaCut"], hp.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if hp.gl_tex else 0)
                if hp.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, hp.gl_tex)
                glBindVertexArray(hp.vao)
                glDrawElements(GL_TRIANGLES, hp.count, GL_UNSIGNED_INT, None)

            glUniform1i(U["uCutOn"], 0)

            # the gun under the pillow (it stays on the bed; the pillow slides off it)
            if gun_place is not None and not gun_taken:
                glUniform1i(U["uSkinned"], 0)
                for gp in gun_prims:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, gun_place @ gun_G[gp.node])
                    glUniform4f(U["uColor"], *gp.color)
                    glUniform1f(U["uAlphaCut"], gp.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if gp.gl_tex else 0)
                    if gp.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, gp.gl_tex)
                    glBindVertexArray(gp.vao)
                    glDrawElements(GL_TRIANGLES, gp.count, GL_UNSIGNED_INT, None)

            # the flashlight on the basement floor (a little lit, so you can find it in the dark)
            if fl_floor_m is not None and not flash_taken:
                glUniform1i(U["uMode"], 0)
                glUniform1i(U["uSkinned"], 0)
                glUniform1f(U["uBase"], base_amt * (1.0 - FLASHLIGHT_FLOOR_GLOW))
                for fp_ in fl_prims:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, fl_floor_m @ fl_G[fp_.node])
                    glUniform4f(U["uColor"], *fp_.color)
                    glUniform1f(U["uAlphaCut"], fp_.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if fp_.gl_tex else 0)
                    if fp_.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, fp_.gl_tex)
                    glBindVertexArray(fp_.vao)
                    glDrawElements(GL_TRIANGLES, fp_.count, GL_UNSIGNED_INT, None)
                glUniform1f(U["uBase"], base_amt)
            # the cup of water on the kitchen table (while the Deep Lurker holds it, it is drawn in his hand instead)
            if cup_place is not None and not (lurker is not None and lurker.has_cup):
                glUniform1i(U["uSkinned"], 0)
                for cp in cup_prims:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, cup_place @ cup_G[cp.node])
                    glUniform4f(U["uColor"], *cp.color)
                    glUniform1f(U["uAlphaCut"], cp.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if cp.gl_tex else 0)
                    if cp.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, cp.gl_tex)
                    glBindVertexArray(cp.vao)
                    glDrawElements(GL_TRIANGLES, cp.count, GL_UNSIGNED_INT, None)

            # Eustace and Muriel, sitting in their chairs
            for fmodel, fprims in seated_figs:
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, fmodel)
                glUniform1i(U["uSkinned"], 0)
                for fp in fprims:
                    glUniform4f(U["uColor"], *fp.color)
                    glUniform1f(U["uAlphaCut"], fp.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if fp.gl_tex else 0)
                    if fp.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, fp.gl_tex)
                    glBindVertexArray(fp.vao)
                    glDrawElements(GL_TRIANGLES, fp.count, GL_UNSIGNED_INT, None)

            # ---- doors: leaf + knob + the round O / C buttons (front and back of the leaf) ----
            near_door = min(interactive, key=lambda d: d.distance(pos), default=None)
            if near_door is not None and near_door.distance(pos) > DOOR_REACH:
                near_door = None
            pulse = 1.0 + 0.12 * math.sin(pygame.time.get_ticks() * 0.008)
            glUniform1i(U["uSkinned"], 0)

            def draw_geo(vao_count, model_m, mode, color, tex=0, alpha_cut=0.0):
                glUniform1i(U["uMode"], mode)
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, model_m)
                glUniform4f(U["uColor"], *color)
                glUniform1f(U["uAlphaCut"], alpha_cut)
                glUniform1i(U["uHasTex"], 1 if tex else 0)
                if tex:
                    glBindTexture(GL_TEXTURE_2D, tex)
                glBindVertexArray(vao_count[0])
                glDrawElements(GL_TRIANGLES, vao_count[1], GL_UNSIGNED_INT, None)

            for dr in doors:
                base, ud = dr.base_matrix()
                w, h, t = dr.w, dr.h, DOOR_THICK
                wood = DOOR_LEAF_COLOR
                draw_geo(cube, base @ m_translate([ud * w / 2, h / 2, 0]) @ m_scale3(w - 0.01, h - 0.01, t), 0, wood)
                if dr.front:                                          # door frame lining the hole cut in the front wall
                    depth, jam = 0.40, 0.05
                    frame = DOOR_FRAME_COLOR
                    cxm = 0.5 * (dr.x0 + dr.x1)
                    draw_geo(cube, m_translate([dr.x0 + jam / 2, dr.ybot + h / 2, dr.wz]) @ m_scale3(jam, h, depth), 0, frame)
                    draw_geo(cube, m_translate([dr.x1 - jam / 2, dr.ybot + h / 2, dr.wz]) @ m_scale3(jam, h, depth), 0, frame)
                    draw_geo(cube, m_translate([cxm, dr.ybot + h - jam / 2, dr.wz]) @ m_scale3(dr.w, jam, depth), 0, frame)
                kx, ky = ud * (w - BUTTON_SIZE * 0.7), h * 0.42
                draw_geo(cube, base @ m_translate([kx, ky, 0]) @ m_scale3(0.055, 0.055, t + 0.08), 0, DOOR_KNOB_COLOR)
                is_near = dr is near_door
                sc = BUTTON_SIZE * (pulse if is_near else 1.0)
                dim = (0.45, 0.45, 0.45, 1.0)                         # the button that does nothing right now is greyed
                col_o = (1, 1, 1, 1) if dr.target < 1.0 else dim
                col_c = (1, 1, 1, 1) if dr.target > 0.0 else dim
                for face, flip in ((t / 2 + 0.006, 0.0), (-(t / 2 + 0.006), math.pi)):
                    for y_off, tex, tint in ((BUTTON_SIZE * 1.3, tex_open, col_o), (-BUTTON_SIZE * 1.3, tex_close, col_c)):
                        m = base @ m_translate([kx, ky + y_off, face]) @ m_roty(flip) @ m_scale3(sc, sc, 1.0)
                        draw_geo(quad, m, 2, tint, tex, 0.3)
            # the O / C buttons of the outside basement door hang on the back wall above it
            hbase = m_translate(list((house_model @ np.array([*HATCH_BUTTONS, 1.0], np.float32))[:3])) @ m_roty(math.pi)
            dim = (0.45, 0.45, 0.45, 1.0)
            sc = BUTTON_SIZE * (pulse if hatch is near_door else 1.0)
            for y_off, tex, tint in ((BUTTON_SIZE * 1.3, tex_open, (1, 1, 1, 1) if hatch.target < 1.0 else dim),
                                     (-BUTTON_SIZE * 1.3, tex_close, (1, 1, 1, 1) if hatch.target > 0.0 else dim)):
                draw_geo(quad, hbase @ m_translate([0, y_off, 0]) @ m_scale3(sc, sc, 1.0), 2, tint, tex, 0.3)
            glUniform1i(U["uMode"], 0)

        else:
            # the Backrooms: just the model (in the dark void after the fall there is only Courage and the huge Lurker)
            glUniform1f(U["uNight"], 0.0)
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uSkinned"], 0)
            glUniform1i(U["uCutOn"], 0)
            if br_phase not in ("dark", "fall2", "black"):
                for bp in br_prims:
                    if br_floor_gone and bp.mat_name.startswith("Moquette"):
                        continue                                           # the floor has disappeared
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, br_mats[id(bp)])
                    glUniform4f(U["uColor"], bp.color[0] * BACKROOMS_BRIGHT, bp.color[1] * BACKROOMS_BRIGHT,
                                bp.color[2] * BACKROOMS_BRIGHT, bp.color[3])
                    glUniform1f(U["uAlphaCut"], bp.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if bp.gl_tex else 0)
                    if bp.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, bp.gl_tex)
                    glBindVertexArray(bp.vao)
                    glDrawElements(GL_TRIANGLES, bp.count, GL_UNSIGNED_INT, None)

        # Courage (not drawn in the dark: you are looking through his eyes)
        glUniform1i(U["uMode"], 0)
        joint_cache = {}
        for p in (() if fp_view else glb.prims):
            if p.skin is not None:
                if p.skin not in joint_cache:
                    joint_cache[p.skin] = glb.joint_matrices(p.skin, G)
                glUniformMatrix4fv(U["uJoints"], len(joint_cache[p.skin]), GL_TRUE, joint_cache[p.skin])
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, model)
                glUniform1i(U["uSkinned"], 1)
            else:
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, model @ G[p.node])
                glUniform1i(U["uSkinned"], 0)
            glUniform4f(U["uColor"], *p.color)
            glUniform1f(U["uAlphaCut"], p.alpha_cut)
            glUniform1i(U["uHasTex"], 1 if p.gl_tex else 0)
            if p.gl_tex:
                glBindTexture(GL_TEXTURE_2D, p.gl_tex)
            glBindVertexArray(p.vao)
            glDrawElements(GL_TRIANGLES, p.count, GL_UNSIGNED_INT, None)

        # Werewolf (his eyes glow: drawn unlit and without the night tint)
        wolf_vis = 1.0                                  # 1 = full size; after he dies he shrinks away to 0 and is not drawn
        if wolf.state == "dead" and lights_killed:          # the body lies there all night; when the sun comes he shrinks away
            wolf_vis = 1.0 if sunrise_t0 is None else max(0.0, 1.0 - max(0.0, time.perf_counter() - sunrise_t0 - 1.5) / WOLF_VANISH_SEC)
        elif wolf.state == "dead":
            wolf_vis = max(0.0, 1.0 - max(0.0, wolf.dead_t - wolf.anim.clips["die"].duration - WOLF_VANISH_DELAY) / WOLF_VANISH_SEC)
        if wolf.active and wolf_vis > 0.0 and scene == "house":
            wG = wglb.global_mats(*wolf.anim.pose())
            wmodel = (m_translate(wolf.pos) @ m_roty(wolf.yaw + math.radians(WOLF_MODEL_YAW_DEG))
                      @ m_scale(wscale * wolf_vis) @ m_translate(-wcenter))
            wjoint_cache = {}
            for p in wglb.prims:
                eyes = (p.mat_name == "Eye_Amber")
                glUniform1i(U["uMode"], 2 if eyes else 0)
                glUniform1f(U["uNightK"], 0.0 if eyes else WOLF_NIGHT_K)
                if p.skin is not None:
                    if p.skin not in wjoint_cache:
                        wjoint_cache[p.skin] = wglb.joint_matrices(p.skin, wG)
                    glUniformMatrix4fv(U["uJoints"], len(wjoint_cache[p.skin]), GL_TRUE, wjoint_cache[p.skin])
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, wmodel)
                    glUniform1i(U["uSkinned"], 1)
                else:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, wmodel @ wG[p.node])
                    glUniform1i(U["uSkinned"], 0)
                glUniform4f(U["uColor"], *p.color)
                glUniform1f(U["uAlphaCut"], p.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if p.gl_tex else 0)
                if p.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, p.gl_tex)
                glBindVertexArray(p.vao)
                glDrawElements(GL_TRIANGLES, p.count, GL_UNSIGNED_INT, None)
            glUniform1f(U["uNightK"], 1.0)
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uSkinned"], 0)

        # Deep Lurker (night 2): his glowing parts are drawn unlit
        if lurker is not None and lurker.active and scene == "house":
            lG = lglb.global_mats(*lurker.pose())
            lmodel = (m_translate(lurker.pos) @ m_roty(lurker.yaw + math.radians(LURKER_MODEL_YAW_DEG))
                      @ m_scale(lscale * max(0.001, 1.0 - _ease(lurker.vanish))) @ m_translate(-lcenter))
            ljoint_cache = {}
            for p in lglb.prims:
                glow = p.mat_name in ("Eye_Deep", "Glow_Lure")
                glUniform1i(U["uMode"], 2 if glow else 0)
                glUniform1f(U["uNightK"], 0.0 if glow else LURKER_NIGHT_K)
                if p.skin is not None:
                    if p.skin not in ljoint_cache:
                        ljoint_cache[p.skin] = lglb.joint_matrices(p.skin, lG)
                    glUniformMatrix4fv(U["uJoints"], len(ljoint_cache[p.skin]), GL_TRUE, ljoint_cache[p.skin])
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, lmodel)
                    glUniform1i(U["uSkinned"], 1)
                else:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, lmodel @ lG[p.node])
                    glUniform1i(U["uSkinned"], 0)
                lcol = p.color
                if LURKER_COLOR is not None and p.mat_name in ("Scales", "Fin"):
                    lcol = (*LURKER_COLOR, 1.0)
                elif LURKER_LURE_COLOR is not None and p.mat_name == "Glow_Lure":
                    lcol = (*LURKER_LURE_COLOR, 1.0)
                glUniform4f(U["uColor"], *lcol)
                glUniform1f(U["uAlphaCut"], p.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if p.gl_tex else 0)
                if p.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, p.gl_tex)
                glBindVertexArray(p.vao)
                glDrawElements(GL_TRIANGLES, p.count, GL_UNSIGNED_INT, None)
            glUniform1f(U["uNightK"], 1.0)
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uSkinned"], 0)
            if lurker.cup_local is not None and cup_place is not None:       # the cup of water in his hand
                cup_hand = lmodel @ lurker.cup_local @ m_scale(lurker_cup_k) @ m_translate([-1.224, -0.615, -0.888])
                for cp in cup_prims:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, cup_hand @ cup_G[cp.node])
                    glUniform4f(U["uColor"], *cp.color)
                    glUniform1f(U["uAlphaCut"], cp.alpha_cut)
                    glUniform1i(U["uHasTex"], 1 if cp.gl_tex else 0)
                    if cp.gl_tex:
                        glBindTexture(GL_TEXTURE_2D, cp.gl_tex)
                    glBindVertexArray(cp.vao)
                    glDrawElements(GL_TRIANGLES, cp.count, GL_UNSIGNED_INT, None)

        # the HUGE Deep Lurker crawling at Courage in the dark (Backrooms)
        if giant_on and giant_anim is not None and scene == "backrooms":
            gG = lglb.global_mats(*giant_anim.pose())
            gmodel = (m_translate(giant_pos) @ m_roty(giant_yaw + math.radians(LURKER_MODEL_YAW_DEG))
                      @ m_scale(lscale * giant_scale) @ m_translate(-lcenter))
            glUniform1f(U["uNight"], 1.0)                               # in the dark his body is dim, only the lure + eyes glow
            gjoint_cache = {}
            for p in lglb.prims:
                glow = p.mat_name in ("Eye_Deep", "Glow_Lure")
                glUniform1i(U["uMode"], 2 if glow else 0)
                glUniform1f(U["uNightK"], 0.0 if glow else JUMPSCARE_BODY_NIGHT_K)
                if p.skin is not None:
                    if p.skin not in gjoint_cache:
                        gjoint_cache[p.skin] = lglb.joint_matrices(p.skin, gG)
                    glUniformMatrix4fv(U["uJoints"], len(gjoint_cache[p.skin]), GL_TRUE, gjoint_cache[p.skin])
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, gmodel)
                    glUniform1i(U["uSkinned"], 1)
                else:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, gmodel @ gG[p.node])
                    glUniform1i(U["uSkinned"], 0)
                gcol = p.color
                if LURKER_LURE_COLOR is not None and p.mat_name == "Glow_Lure":
                    gcol = (*LURKER_LURE_COLOR, 1.0)
                glUniform4f(U["uColor"], *gcol)
                glUniform1f(U["uAlphaCut"], p.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if p.gl_tex else 0)
                if p.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, p.gl_tex)
                glBindVertexArray(p.vao)
                glDrawElements(GL_TRIANGLES, p.count, GL_UNSIGNED_INT, None)
            glUniform1i(U["uMode"], 0)
            glUniform1f(U["uNight"], 0.0)
            glUniform1f(U["uNightK"], 1.0)
            glUniform1i(U["uSkinned"], 0)

        # the Blind (night 3)
        if blind is not None and blind.active and scene == "house":
            bG = bglb.global_mats(*blind.anim.pose())
            bmodel = (m_translate(blind.pos) @ m_roty(blind.yaw + math.radians(BLIND_MODEL_YAW_DEG))
                      @ m_scale(bscale) @ m_translate(-bcenter))
            bjoint_cache = {}
            glUniform1i(U["uMode"], 0)
            glUniform1f(U["uNightK"], BLIND_NIGHT_K)
            for p in bglb.prims:
                if p.skin is not None:
                    if p.skin not in bjoint_cache:
                        bjoint_cache[p.skin] = bglb.joint_matrices(p.skin, bG)
                    glUniformMatrix4fv(U["uJoints"], len(bjoint_cache[p.skin]), GL_TRUE, bjoint_cache[p.skin])
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, bmodel)
                    glUniform1i(U["uSkinned"], 1)
                else:
                    glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, bmodel @ bG[p.node])
                    glUniform1i(U["uSkinned"], 0)
                _bc = list(p.color)
                if BLIND_SKIN_TINT is not None and p.mat_name == "Skin_Wet":
                    _bc[:3] = list(BLIND_SKIN_TINT)
                glUniform4f(U["uColor"], _bc[0] * BLIND_BRIGHT, _bc[1] * BLIND_BRIGHT, _bc[2] * BLIND_BRIGHT, _bc[3])
                glUniform1f(U["uAlphaCut"], p.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if p.gl_tex else 0)
                if p.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, p.gl_tex)
                glBindVertexArray(p.vao)
                glDrawElements(GL_TRIANGLES, p.count, GL_UNSIGNED_INT, None)
            glUniform1f(U["uNightK"], 1.0)
            glUniform1i(U["uSkinned"], 0)

        # the gun in Courage's hands (after you took it from the bed)
        if gun_taken and gun_place is not None and scene == "house":
            _fw = np.array([-math.sin(heading), 0.0, -math.cos(heading)], np.float32)
            _hand = pos + _fw * GUN_HELD_FWD + np.array([0.0, GUN_HELD_UP + jump_height, 0.0], np.float32)
            if hand_idx is not None:               # the gun follows his hand bone (so it moves with his arm)
                _hand = (model @ G[hand_idx])[:3, 3] + _fw * GUN_HAND_FWD + np.array([0.0, GUN_HAND_UP, 0.0], np.float32)
            held = (m_translate(_hand) @ m_roty(heading - math.pi / 2 + math.radians(GUN_HELD_YAW_DEG))
                    @ m_scale(GUN_HELD_LENGTH / 19.231) @ m_translate([0.318, -7.536, 1.447]))
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uSkinned"], 0)
            for gp in gun_prims:
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, held @ gun_G[gp.node])
                glUniform4f(U["uColor"], *gp.color)
                glUniform1f(U["uAlphaCut"], gp.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if gp.gl_tex else 0)
                if gp.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, gp.gl_tex)
                glBindVertexArray(gp.vao)
                glDrawElements(GL_TRIANGLES, gp.count, GL_UNSIGNED_INT, None)

        # the flashlight in Courage's hand (head toward where he looks)
        if flash_taken and fl_fix is not None and scene == "house" and not computer_open:
            _fw = np.array([-math.sin(heading), 0.0, -math.cos(heading)], np.float32)
            _hand = pos + _fw * GUN_HELD_FWD + np.array([0.0, GUN_HELD_UP + jump_height, 0.0], np.float32)
            if flash_hand_idx is not None:
                _hand = (model @ G[flash_hand_idx])[:3, 3] + _fw * GUN_HAND_FWD + np.array([0.0, GUN_HAND_UP, 0.0], np.float32)
            _r4 = np.eye(4, dtype=np.float32)
            _r4[:3, :3] = _rot_between([0.0, 0.0, 1.0], torch_dir)
            held_f = m_translate(_hand + torch_dir * (0.30 * FLASHLIGHT_HELD_LENGTH)) @ _r4 @ m_scale(FLASHLIGHT_HELD_LENGTH) @ fl_fix
            glUniform1i(U["uMode"], 0)
            glUniform1i(U["uSkinned"], 0)
            glUniform1f(U["uBase"], 0.0)                        # it is in his hand: never darkened
            glUniform1f(U["uTorchOn"], 0.0)
            for fp_ in fl_prims:
                glUniformMatrix4fv(U["uModel"], 1, GL_TRUE, held_f @ fl_G[fp_.node])
                glUniform4f(U["uColor"], *fp_.color)
                glUniform1f(U["uAlphaCut"], fp_.alpha_cut)
                glUniform1i(U["uHasTex"], 1 if fp_.gl_tex else 0)
                if fp_.gl_tex:
                    glBindTexture(GL_TEXTURE_2D, fp_.gl_tex)
                glBindVertexArray(fp_.vao)
                glDrawElements(GL_TRIANGLES, fp_.count, GL_UNSIGNED_INT, None)
            glUniform1f(U["uBase"], base_amt)
            glUniform1f(U["uTorchOn"], 1.0 if torch_on else 0.0)

        # ---- first person: a small cross in the middle while he holds the gun (turns red when it points at the Blind) ----
        if fp_k > 0.5 and gun_taken and finale_t0 is None and scene == "house" and not computer_open and not wolf.caught:
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            _cc = (1.0, 0.15, 0.1, 0.95) if blind_aimed else (1.0, 1.0, 1.0, 0.8)
            hud_rect(SW / 2 - 1.5, SH / 2 - 11, 3, 22, _cc)
            hud_rect(SW / 2 - 11, SH / 2 - 1.5, 22, 3, _cc)
            glEnable(GL_DEPTH_TEST)

        # ---- the boss fight HUD: your hearts (left), his hearts (right), his "tired" bar, hints, red flash when he hurts you ----
        if blind is not None and blind.active and finale_t0 is None and scene == "house" and not computer_open:
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            _hs, _gap = HEART_SIZE, HEART_SIZE + 8
            _pop = 1.0 + 0.35 * max(0.0, hurt_flash)
            hud_text("COURAGE", 34, (1.0, 1.0, 1.0), 30 + (PLAYER_HEARTS * _gap) / 2 - 4, 26)
            for _i in range(PLAYER_HEARTS):
                _full = _i < player_hp
                _c = (1.0, 0.12, 0.18, 1.0) if _full else (0.22, 0.22, 0.28, 0.8)
                _s = _hs * (_pop if (_i == player_hp and hurt_flash > 0.0) else 1.0)
                hud_rect(30 + _i * _gap + (_hs - _s) / 2, 48 + (_hs - _s) / 2, _s, _s, (0.0, 0.0, 0.0, 0.55), tex_heart)
                hud_rect(30 + _i * _gap + (_hs - _s) / 2 + 2, 48 + (_hs - _s) / 2 + 2, _s - 4, _s - 4, _c, tex_heart)
            _bx = SW - 30 - BLIND_HEARTS * _gap
            hud_text("THE BLIND", 34, (0.75, 1.0, 0.85), _bx + (BLIND_HEARTS * _gap) / 2 - 4, 26)
            for _i in range(BLIND_HEARTS):
                _full = _i < blind.hp
                _c = (0.55, 1.0, 0.45, 1.0) if _full else (0.22, 0.22, 0.28, 0.8)
                hud_rect(_bx + _i * _gap, 48, _hs, _hs, (0.0, 0.0, 0.0, 0.55), tex_heart)
                hud_rect(_bx + _i * _gap + 2, 50, _hs - 4, _hs - 4, _c, tex_heart)
            if blind.state in ("chase", "tired", "attack", "stagger") and not blind.caught:   # how much pain the light gives him
                _bw, _by = BLIND_HEARTS * _gap - 8, 48 + _hs + 14
                _k = 1.0 if blind.state == "tired" else max(0.0, min(1.0, blind.lit_t / BLIND_LIGHT_HOLD_SEC))
                hud_rect(_bx, _by, _bw, 10, (0.0, 0.0, 0.0, 0.6))
                _flash = 0.65 + 0.35 * math.sin(time.perf_counter() * 12.0) if blind.state == "tired" else 1.0
                hud_rect(_bx + 1, _by + 1, (_bw - 2) * _k, 8, (1.0, 0.65, 0.1, _flash))
                hud_text("PAIN", 24, (1.0, 0.75, 0.3), _bx + _bw + 4 - 28, _by + 24)
            if blind.caught:
                pass
            elif blind.state == "roar":
                hud_text("RUN!", 44, (1.0, 0.15, 0.1), SW / 2, 70, 1.0)
            elif blind.state == "tired":
                hud_text("HE IS IN PAIN - SHOOT HIM!", 40, (0.3, 1.0, 0.4), SW / 2, 70, 1.0)
            elif blind.state in ("chase", "attack") and not seen_tired and flash_taken:     # no hint about where the flashlight is: you ask the computer
                hud_text(("SHINE THE FLASHLIGHT ON HIS FACE!" if flash_on else "PRESS  F  - FLASHLIGHT ON, THEN SHINE IT ON HIS FACE!"),
                         32, (1.0, 0.85, 0.3), SW / 2, 70, 1.0)
            if hurt_flash > 0.0:
                hud_rect(0, 0, SW, SH, (0.75, 0.0, 0.0, 0.45 * hurt_flash))
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        # ---- on-screen text and sound bar (drawn on top of everything) ----
        if night_age >= 0:
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            big, big_col, big_a, big_scale, show_top = night_text_state(night_age, night_no)
            if big:
                hud_text(big, 34, big_col, SW / 2, 28, big_a)
            if night_no == 1 and wolf.went_down and go_up_t0 is not None and time.perf_counter() - go_up_t0 < 3.0:
                ga = min(1.0, (time.perf_counter() - go_up_t0) / 0.3)
                hud_text("GO UP!", 34, (0.2, 1.0, 0.35), SW / 2, 70, ga)
            if show_top:
                hud_text(f"NIGHT {night_no}", 34, (0.85, 0.9, 1.0), SW / 2, 28)
                pulse_a = 1.0
                if night_no != 1:
                    pass
                elif not wolf.went_down:
                    hud_text("HIDE!", 34, (1.0, 0.12, 0.1), SW / 2, 70, pulse_a)
                elif pos[1] < 4.5 and not wolf.armed:                # he went downstairs: it is safe, go to the computer
                    hud_text("GO UP!", 34, (0.2, 1.0, 0.35), SW / 2, 70, pulse_a)
            if lights_killed and sunrise_t0 is None and wolf.state == "dead":
                hud_text("THE LIGHTS KILLED HIM - GO DOWNSTAIRS", 34, (1.0, 0.85, 0.3), SW / 2, 70, 1.0)
            if night_no in (1, 2, 3) and sunrise_t0 is not None:
                sa = min(1.0, (time.perf_counter() - sunrise_t0) / 0.8)
                hud_text("THE LIGHTS KILLED HIM!" if (night_no == 1 and lights_on) else "THE SUN RISES!", 34, (1.0, 0.85, 0.3), SW / 2, 70, sa * (1.0 if time.perf_counter() - sunrise_t0 < 5.0 else 0.0))
            if lurker is not None and night_no == 2 and not lurker.active and sunrise_t0 is None:        # night 2: the very first thing to do
                hud_text("OPEN THE DOOR!", 34, (1.0, 0.12, 0.1), SW / 2, 70, 1.0)
            if night_no == 3 and key_msg_t0 is not None and time.perf_counter() - key_msg_t0 < KEY_MSG_SEC:
                hud_text("GO GET THE KEY FROM UP", 34, (1.0, 0.85, 0.2), SW / 2, 70, 1.0)
            if bar_alpha > 0.001:
                hud_thermometer(mic_level, bar_alpha, mic.source)
            if lost_t >= 0.0:
                fa = min(1.0, lost_t / 0.6)
                hud_rect(0, 0, SW, SH, (0.40, 0.0, 0.0, 0.55 * fa))
                hud_text("YOU LOST!", 34, (1.0, 0.15, 0.1), SW / 2, 28, fa)
                if lost_t >= LOST_PROMPT_SEC:
                    hud_text("FIGHT AGAIN?" if (blind is not None and blind.caught) else "REPLAY GAME?", 34, (1.0, 1.0, 1.0), SW / 2, 70)
                    hud_text("Y = YES        N = NO", 30, (0.85, 0.9, 1.0), SW / 2, 110)
            if lurker is not None and lurker.flash > 0.001:                         # he went right through you
                hud_rect(0, 0, SW, SH, (1.0, 0.95, 0.95, 0.85 * lurker.flash))
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        # ---- black screen for the falls in the Backrooms ----
        if fade_a > 0.002:
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            hud_rect(0, 0, SW, SH, (0.0, 0.0, 0.0, min(1.0, fade_a)))
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        # ---- Courage's subtitles (bottom of the screen) + the "talk to Muriel" / "go to the basement" prompts ----
        if lurker is not None and night_no == 2 and lurker.state == "sit" and not lurker_sit_said:
            lurker_sit_said = True              # the Lurker jumpscared you and sat down: Courage reacts
            say("Dear player. I knew you were a bad influence on me. Calm down, heart.", delay=1.0)
        _sn = time.perf_counter()
        if sub_cur and _sn >= sub_cur_end:
            sub_cur = False
        if not sub_cur and sub_q and sub_q[0][1] <= _sn:
            _item = sub_q.pop(0)
            sub_cur, sub_cur_text, sub_cur_end = True, _item[0], _sn + _item[2]
        if sub_cur or muriel_task == 1 or basement_task == 1:
            import textwrap
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            if muriel_task == 1:
                hud_text("TALK TO MURIEL  (T)", 34, (0.2, 1.0, 0.35), SW / 2, 70, 1.0)
            if basement_task == 1:
                hud_text("GO TO THE BASEMENT", 34, (0.2, 1.0, 0.35), SW / 2, 70, 1.0)
            if sub_cur:
                # Courage's subtitles sit at the BOTTOM of the screen (the last line is SUB_BOTTOM_MARGIN above the edge)
                _lines = textwrap.wrap(sub_cur_text, SUB_WRAP_CHARS)
                for _k, _l in enumerate(_lines):
                    hud_text(_l, SUB_FONT_SIZE, (1.0, 1.0, 1.0), SW / 2,
                             SH - SUB_BOTTOM_MARGIN - SUB_LINE_HEIGHT * 0.5 - (len(_lines) - 1 - _k) * SUB_LINE_HEIGHT)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        # ---- the credits: they move up slowly, from the bottom of the screen to the top, 23 s after he starts dancing ----
        if finale_t0 is not None and finale_phase >= 2 and time.perf_counter() - finale_dance_t0 >= CREDITS_DELAY_SEC:
            _ct = time.perf_counter() - finale_dance_t0 - CREDITS_DELAY_SEC
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            hud_rect(0, 0, SW, SH, (0.0, 0.0, 0.0, 0.7 * min(1.0, _ct / 2.0)))
            _last_y = SH + 60 + (len(CREDITS_LINES) - 1) * CREDITS_GAP
            _off = min(_ct * CREDITS_SPEED, _last_y - SH * 0.5)     # the last line stops in the middle of the screen
            for _i, (_txt, _sz, _col) in enumerate(CREDITS_LINES):
                _y = SH + 60 + _i * CREDITS_GAP - _off
                if _txt and -80 < _y < SH + 80:
                    hud_text(_txt.replace("{NAME}", player_name or "Gamer"), _sz, _col, SW / 2, _y)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        if computer_open or near_pc:
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            if computer_open:
                draw_computer(open_t)
            else:
                hud_text("PRESS  C  -  COMPUTER", 34, (0.85, 0.95, 1.0), SW / 2, 120)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        if flash_near():
            glDisable(GL_DEPTH_TEST)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUseProgram(hud_prog)
            glUniform1i(HU["uTex"], 0)
            hud_text("PRESS  F  -  TAKE THE FLASHLIGHT", 34, (1.0, 0.95, 0.6), SW / 2, 120)
            glDisable(GL_BLEND)
            glEnable(GL_DEPTH_TEST)

        if pause_req:                               # Esc: take a picture of this frame, stop the clock and the sounds, show the pause menu
            pause_req = False
            try:
                glPixelStorei(GL_PACK_ALIGNMENT, 1)
                _px = np.frombuffer(glReadPixels(0, 0, SW, SH, GL_RGB, GL_UNSIGNED_BYTE), dtype=np.uint8).reshape(SH, SW, 3)
                glPixelStorei(GL_PACK_ALIGNMENT, 4)
                glBindTexture(GL_TEXTURE_2D, pause_tex)
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, SW, SH, 0, GL_RGB, GL_UNSIGNED_BYTE, np.ascontiguousarray(np.flipud(_px)).tobytes())
                glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
                pause_tex_ok = True
            except Exception:
                pause_tex_ok = False                # (no picture: the pause menu just has a dark background)
            paused, pause_sel = True, 0
            _PAUSE["t0"] = _REAL_PERF()             # from now on the game clock stands still
            try:
                pygame.mixer.pause()
                pygame.mixer.music.pause()
            except Exception:
                pass
            pygame.mouse.set_visible(True)
            pygame.event.set_grab(False)

        pygame.display.flip()

    mic.close()
    pygame.quit()


if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_PATH)
    if not os.path.exists(model_path):
        sys.exit(f"Can't find '{model_path}'. Export Courage from Blender as GLB and put it next to this file "
                 f"(named {MODEL_PATH}), or run:  python courage_game.py yourfile.glb")
    run_game(model_path)