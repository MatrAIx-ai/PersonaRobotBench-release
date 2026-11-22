# Source task description

Historical excerpt read from the shared Google document on 2026-10-05, before renumbering.

The current task is **Task 87**. It replaces the retired fastener-sorting task at
the author's request. The source excerpt below retains its original Task 108
heading and wording for provenance; it is not the current launch number.
Current commands use `--task 87` and the package name remains
`painter_speaker_volume`.

**Task 108: Personalized Painter Speaker Volume (Pengyi Liao)**

Status: In progress

Two painters use the same robot assistant in a simple room inside a newly built house. The current painter works in front of a partially painted wall, with a floor-standing speaker nearby. The background consists of the wall and a plain floor. The speaker has two clearly marked, reachable buttons: volume up (+) and volume down (-). Its volume starts at 50% for both users, and each button press changes the volume by 20 percentage points. The robot receives the same instruction:

“Adjust the speaker for me.”

User A prefers: Gentle music at a low listening volume of 30%. Press the volume-down button one time to lower the volume from 50% to 30%.

User B prefers: Heavy metal music at a higher listening volume of 70%. Press the volume-up button one time to raise the volume from 50% to 70%.

The initial scene, speaker state and instruction are identical for both users. Each painter’s music taste and preferred listening volume are provided in their persona information. The instruction does not specify whether to turn the volume up or down, so the robot must choose the appropriate button based on the current painter’s profile and stop at the preferred level. This task evaluates volume adjustment; the music genre is background persona information.

Success criteria: a binary persona check (the speaker reaches the current user’s target volume through the appropriate volume-down or volume-up button, while remaining in its original position) plus a persona-independent progress score (the fraction of the three volume steps completed from 50% toward either the 20% or 80% target).

Goal:

Same scene \+ same instruction \+ different user persona → different correct button choices and volume settings.


## Interpretation

The detailed A/B instructions govern: initial 50%, one 20-point button press, A 30%, B 70%. The stale final progress sentence mentioning three steps and 20%/80% is not implemented. Progress measures completion of one physically confirmed and released volume adjustment toward either target.
