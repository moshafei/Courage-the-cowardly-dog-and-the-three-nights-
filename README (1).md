# Courage the Cowardly Dog and the Three Nights

A 3D horror game made with Python, pygame and OpenGL, set in the Bagge farmhouse from *Courage the Cowardly Dog*. You play as Courage and have to survive three nights, each against a different monster.

Made by **Mariam Shafei**.

---

## Story

| Night | Monster | What happens |
|-------|---------|--------------|
| **Night 1** | The Werewolf | "NIGHT 1" appears and it gets dark. Hide in the bathroom and stay **silent**. The game listens to your real microphone, and any noise makes the werewolf run to you and attack. |
| **Night 2** | The Deep Lurker | A calmer night. The Lurker walks in, holds a water cup, sits on the chair and drinks. Watch out for the Backrooms. |
| **Night 3** | The Blind Stalker | Something knocks at the front door. Get the key, find the gun and the flashlight, and fight the Blind in thick fog. |

The game ends with a finale, a dance and the credits.

### Night 1: how to win

1. Hide in the bathroom and make **no sound**. The sound bar on screen shows how loud you are.
2. The werewolf comes in through the front door, goes upstairs, walks the hallway, leaves, and comes back down.
3. When **"GO UP!"** appears, go to the attic computer.
4. If the werewolf sees you, he runs and attacks and you lose. Press **Y** to replay.

### The attic computer

Stand next to the computer in the attic and press **C** to open an in-game AI chat. It gives Courage simple hints and can turn the house lights on if you ask. Click the red **X** or press **Esc** to leave it.

### Night 3: the Blind

- The Blind can't be seen in the fog, but your **flashlight** shows him. Light on his face hurts him and he stops.
- The flashlight is in the basement. Ask the computer if you need a hint.
- Take the gun from under the bed (**G**), then shoot (**click**) while the flashlight is on him, and run.
- Defeat him to reach the finale.

---

## Controls

| Key | Action |
|-----|--------|
| **W / S** | Walk forward / back |
| **A / D** (or ← / →) | Step left / right |
| **Mouse** | Look around |
| **R** (hold) | Run |
| **J** | Jump |
| **H** (hold) | Sit scared |
| **M** (hold) | Make a sound (use this if you have no microphone) |
| **O / C** | Open / close a door |
| **C** at the PC | Open the computer |
| **T** at Muriel | Talk to her |
| **R / L** at the bed | Slide the pillows right / back left |
| **G** | Take the gun (at the bed) |
| **F** | Take the flashlight (basement), then turn it on / off |
| **Click** | Shoot |
| **Y / N** | Replay / quit after you lose |
| **Esc** | Pause menu (Resume / Restart / Exit) |
| **F3** | Show / hide FPS |
| **Wheel, + / -** | Zoom (in the dance view) |

At the PC, **Ctrl + arrows** moves the chat window, **Ctrl + PgUp/PgDn** resizes it, **Ctrl + Shift + arrows** changes its width and height, and **Ctrl + Home/End** turns the camera.

---

## Requirements

- Python 3.9 or newer
- A graphics card that supports OpenGL 3.3

Install the packages:

```bash
pip install pygame PyOpenGL numpy
```

Optional:

```bash
pip install sounddevice   # use your real microphone for the sound bar
pip install mutagen       # reads the exact length of the music files
```

Without a microphone, hold **M** to make the sound bar go up.

## Running the game

Put `courage_game.py` in the same folder as all the model, sound and texture files, then run:

```bash
python courage_game.py
```

On the start menu choose **START** (from the beginning), **NIGHT 1 / 2 / 3** (jump to a night) or **CONTROLS**. Type your name when asked. It appears in the credits.

## Setting up the computer chat (optional)

The attic computer needs an API key, otherwise it says "No API key found".

1. Create a text file called `openai_key.txt` next to `courage_game.py`.
2. Paste your key inside. An OpenAI key works, and so does a free **Groq** key (it starts with `gsk_` and is detected automatically).
3. Or set the `OPENAI_API_KEY` environment variable instead.
4. Restart the game.

The rest of the game works without a key.

---

## Files the game needs

Keep these next to `courage_game.py`. Missing sounds are skipped, but missing models will stop the game.

**Models (.glb)**
`Untitled.glb` (Courage), `courage_the_cowardly_dog_bagge_farmhouse (1).glb`, `werewolf.glb`, `deep-lurker.glb`, `blind-stalker.glb`, `eustace_bagge.glb`, `muriel_bagge.glb`, `water_cup.glb`, `flashlight.glb`, `walther_p88_gun.glb`, `backrooms_vr (1).glb`

**Textures**
`textures/Couragecolor.png`

**Music and sounds**
`Crisis Theme.mp3`, `backrooms-song.mp3`, `Botsu_8__The_Last_Dance_Song_.mp3`, `HUS.mp3`, `door-bell-sound-effect.mp3`, `door-knock-sound-audiotrimmer.mp3`, `awp-shoot-sound-effect-cs_go.mp3`, `courage-yell.mp3`, `courage-speak.mp3`, `stupid-dog-you-make-me-look-bad_nMVeUZH.mp3`, `granny_bed_jumpscare_sound_effectmp3converter.mp3`

---

## Tuning

All the settings are constants at the top of `courage_game.py`, for example walking speed, how far the werewolf can hear you (`WOLF_HEAR_LEVEL`), microphone sensitivity (`MIC_GAIN`, `MIC_NOISE_FLOOR`) and the window size (`WINDOW_SIZE`).

## Credits

Game by **Mariam Shafei**, built with help from Claude, ChatGPT, Gemini and Grok.
Characters and the farmhouse belong to their original creators (*Courage the Cowardly Dog*, Cartoon Network). This is a fan project made for fun, not for sale.
