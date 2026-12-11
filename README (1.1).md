# Courage and the Three Nights

A 3D horror-adventure fan game based on *Courage the Cowardly Dog*, written in Python with **pygame** and a hand-written **OpenGL 3.3 core** renderer. You play Courage in the Bagge farmhouse and survive three nights.

Made by: Mariam Shafei

> This is a student fan project. It is not affiliated with the creators of *Courage the Cowardly Dog*. The models, music and sound effects belong to their original owners.

---

## The story

| Stage | What happens |
|---|---|
| **Day** | Explore the farmhouse. Open and close the doors, meet Eustace and Muriel. |
| **Night 1: the werewolf** | Hide in the bathroom. A sound bar listens to your microphone, and if you are too loud the werewolf hears you. Use the computer in the attic and ask it to turn on the house lights. |
| **Night 2: the Deep Lurker** | Open the front door. The Lurker sprints into the kitchen, then sits down for a cup of water. |
| **Morning 3: the Backrooms** | Go down into the basement and you are pulled into the Backrooms. |
| **Night 3: the Blind** | Find the gun under the pillow, take it, and open the door. Find the flashlight in the foggy basement. Shine the flashlight on the Blind's face to make him tired, then shoot him. |
| **Finale** | Courage dances and the credits roll. |

## Features

- A custom **GLB model loader** with skeletons, bone animation and animation blending.
- **Skeletal animation** done on the CPU and skinning done in the vertex shader.
- **Custom GLSL shaders**: day and night, fog, the house lights, a flashlight cone and a dark basement.
- A **voxel collision grid** built from the house model (walls, stairs, doors that open and close).
- Three different monsters:
  - the **werewolf** finds the shortest route with Dijkstra's algorithm (`heapq`) and reacts to sight and sound,
  - the **Deep Lurker** is a scripted sequence with inverse kinematics for his arm,
  - the **Blind** is a boss with a state machine, a footstep-following chase and a flashlight weakness.
- **Microphone input**: your real noise matters on night 1 (press **M** if you have no microphone).
- A **computer with an AI chat**. The request runs in a background thread so the game never freezes.
- A separate **Backrooms** scene, a start menu, a pause menu, a name entry screen and scrolling credits.
- A flat 2D **HUD** (hearts, subtitles, sound bar, crosshair) drawn on top of the 3D scene.

## Requirements

- Python 3
- A graphics card and driver that support **OpenGL 3.3**
- Libraries:

```
pip install pygame PyOpenGL numpy
```

Optional:

```
pip install sounddevice mutagen
```

- `sounddevice` reads your microphone (without it the game tries pygame's audio capture, and then you can hold **M**).
- `mutagen` reads the music length (without it the game measures it another way).

## Files you need

Put these next to `courage_game.py` (the names are set at the top of the code, in the settings):

- **Models:** `Untitled.glb` (Courage), `courage_the_cowardly_dog_bagge_farmhouse (1).glb`, `werewolf.glb`, `deep-lurker.glb`, `blind-stalker.glb`, `backrooms_vr (1).glb`, `eustace_bagge.glb`, `muriel_bagge.glb`, `water_cup.glb`, `flashlight.glb`
- **Texture:** `textures/Couragecolor.png`
- **Sounds and music:** `Crisis Theme.mp3`, `HUS.mp3`, `Botsu_8__The_Last_Dance_Song_.mp3`, `door-knock-sound-audiotrimmer.mp3`, `door-bell-sound-effect.mp3`, `awp-shoot-sound-effect-cs_go.mp3`, `courage-yell.mp3`, `courage-speak.mp3`, `stupid-dog-you-make-me-look-bad_nMVeUZH.mp3` and the Lurker's scare sound

If a required model is missing, the game stops with a message. Missing optional files only print a note.

The first run takes longer, because the game builds the collision grid from the house model and saves it for the next runs.

## Running

```
python courage_game.py
```

To use a different Courage model:

```
python courage_game.py path/to/other.glb
```

The main menu lets you press **START** for the whole story, or jump straight to **NIGHT 1**, **NIGHT 2** or **NIGHT 3**. **CONTROLS** shows the keys.

## The computer (AI chat)

The computer in the attic talks to an AI service, so it needs **internet** and an **API key**.

1. Create a text file called `openai_key.txt` next to `courage_game.py`.
2. Paste your API key inside it. An OpenAI key works, and a key starting with `gsk_` is sent to Groq.
3. Or set the `OPENAI_API_KEY` environment variable instead.

Without a key the computer shows a message instead of answering. The behavior of the AI is set by `CHAT_SYSTEM_PROMPT` in the settings.

## Controls

| Key | Action |
|---|---|
| **Mouse** | Look around |
| **W / S / A / D** | Move |
| **R** (hold) | Run |
| **J** | Jump |
| **H** (hold) | Sit scared |
| **O / C** | Open / close the door you stand next to |
| **C** next to the computer | Open the computer chat (the red X or **Esc** leaves it) |
| **M** (hold) | Pretend to make a sound, if you have no microphone |
| **T** | Talk to Muriel (in the morning) |
| **R / L** next to the bed | Slide the pillow right / back (night 3) |
| **G** | Take the gun (night 3) |
| **F** | Pick up the flashlight, then switch it on and off |
| **Left click** | Shoot (night 3) |
| **Esc** | Pause menu: resume, restart, exit |
| **Y / N** | Replay / quit after you lose |
| **F3** | Show or hide the FPS counter |

## How the code is organized

Everything is in one file, `courage_game.py`, in this order:

1. Imports and the pause clock
2. **Settings**: every number, file name and position you can tune
3. Math helpers (matrices, rotation, camera)
4. The GLB loader, `Animator` and `Collision`
5. `Door` and `Hatch`
6. The **OpenGL shaders** (`VERT` and `FRAG`)
7. `MicMeter`, `Wolf`, `Lurker` and `Blind`
8. `ChatClient` (the AI computer)
9. The flat HUD shaders, mesh helpers and the desert builder
10. `run_game`: the setup, the main loop and the drawing

## Credits

Made by Mariam Shafei. Collaborators and helpers: Claude, ChatGPT, Gemini and Grok.
