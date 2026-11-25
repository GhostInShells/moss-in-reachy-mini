# MOSS / Reachy Mini overview artwork

Final assets: `moss-reachy-butterfly.en.png` and
`moss-reachy-butterfly.zh-CN.png`. The original raster was refined to distinguish
Matrix transport from physical SDK/daemon connections and to return execution
results from the output Node to Shell.

Mode: built-in image generation tool (no CLI/API fallback).

The initial architecture PNG was a semantic reference, and `assets/appearance.png`
was the product-identity reference. The revised English illustration was then used
as the localization reference. Source-code mappings and sequence diagrams remain
in `docs/ARCHITECTURE.md` and `docs/ARCHITECTURE.zh-CN.md`.

The two Node labels denote two directions of one body cell. They are not two
separately running controllers. The physical robot and logical MOSS Ghost are
deliberately depicted separately.

## Initial English generation prompt

```text
Use case: infographic-diagram.
Asset type: polished open-source README architecture illustration, landscape, 3:2 or 16:10, high resolution with crisp readable text.
Primary request: Redesign the attached MOSS butterfly architecture as a considered editorial engineering diagram. Show Reachy Mini Node on BOTH the input and output sides, and ONE realistic Reachy Mini robot prominently in the lower middle, physically connecting both sides.
Input images: Image 1 (old architecture) is a semantic reference only, NOT the layout/style to preserve. Image 2 is the physical robot identity reference: white Reachy Mini, a rounded horizontally elongated light-gray head, two black circular camera-like eyes, slender antennae, tapered white torso. Show the robot upright in a refined studio product illustration, three-quarter frontal view; do not copy dimensions, labels, sleeping poses or the background from reference 2.
Visual style: professional robotics lab annual-report diagram designed by a human information designer. Warm off-white paper, restrained ink navy, muted blue for sensing, terracotta for actuation, thin precise lines, disciplined typography, spacious asymmetric editorial grid. Flat vector diagram combined with a subtly shaded realistic robot product rendering. No glossy UI cards, gradients, neon, purple glow, blobs, cartoon ghost mascots, generic dashboard panels or stock AI infographic styling.
Composition and actual architecture:
- Upper central band: Mindflow on left, MOSS Ghost in center, Shell on right. Very faint butterfly wing contour behind these 3 logical elements, elegant thin linework rather than filled blobs. They are framework components in a boundary labelled "MOSS Host".
- Far left: "Reachy Mini Node" with subtitle "INPUT" and 3 short lines: "Microphone PCM", "Camera / presence", "Images via look". Blue arrows from this input side into the host input pipeline and Mindflow. Include a small explicit "HostListener / ASR" label on the audio path before Mindflow. Do not imply ASR happens on the robot node.
- Far right: "Reachy Mini Node" with subtitle "OUTPUT" and 3 short lines: "body: motion / emoji", "sound: playback", "say: speech". Shell routes commands through a clearly labelled "Matrix / CTML" connector to this output side.
- Correct upper arrow directions: Mindflow -> MOSS Ghost labelled "impulses"; MOSS Ghost -> Mindflow labelled "control"; MOSS Ghost -> Shell labelled "commands"; Shell -> MOSS Ghost labelled "results". Result arrow can be fine secondary ink line.
- Lower middle: one attractive, anatomically accurate Reachy Mini robot, visibly separate from the logical MOSS Ghost above. Label directly below robot "One Reachy Mini. One body cell." Central robot should be a true focal point, about a third of image height, carefully drawn rather than a tiny icon.
- A blue continuous route from physical robot UP/LEFT to left input Node conveys sensing. A terracotta route from right output Node DOWN/LEFT toward the same robot conveys actions, with explicit arrowheads. A short secondary line returns output execution results toward Shell. No ambiguous arrows pointing both ways on the same sensing/action route.
- Discrete supporting labels close to the routes: "SDK / daemon" near the physical connection; "Matrix mesh" for node-host transport. Explain visually the two Node labels are two directions of the SAME process, not two robots or two node instances.
- A refined small footnote at bottom, exact text: "Same node, two directions. Camera images are requested with look. Idle tracking stays local."
Text (verbatim): Title "MOSS Ghost × Reachy Mini", subtitle "Perception in. Intent out. One continuous loop." All specified labels must be correctly spelled. Keep only this necessary text; do not invent metrics, versions or extra features.
Constraints: no people, no portraits, no watermarks, no avatars, no logos invented, no changed hardware identity. Do not position the model brain inside the robot or suggest this repository implements Mindflow/Shell. Optimize legibility and causal correctness, elegant publication-quality artwork.
```


## English refinement prompt

```text
Edit the referenced architecture illustration, preserving its composition, warm paper, restrained navy/blue/terracotta palette, serif editorial typography, subtle butterfly linework, precisely the same realistic Reachy Mini robot, all card positions, and generous whitespace. It is a refinement, not a new layout. Keep Reachy Mini Node on BOTH sides and one physical robot centrally below MOSS Ghost.
Correct the transport annotations and execution-result route:
1. Change the existing "Matrix mesh" label on the lower-left physical robot-to-node route to "Sensing". Change the existing lower-right "Matrix mesh" to "Actions". The lower physical routes are SDK/daemon connections; leave both "SDK / daemon" labels there.
2. Change the label on the arrow from the left input Node to Mindflow from "HostListener / ASR" to "Matrix mesh". Put "Audio via HostListener / ASR" as a small readable host-side annotation just below Mindflow, within the host boundary. Camera notices do NOT pass through ASR.
3. Keep the top right command-route label "Matrix / CTML".
4. Completely remove the dashed execution-results line that starts at the physical robot. Replace it with a secondary thin dashed arrow FROM THE RIGHT OUTPUT NODE back TO SHELL, label "execution results". It must originate at the right Node box, not at the robot or its sensing route. Avoid crossing other lines or text.
Preserve the correct directions of impulses, control, commands, and results across the top.
The diagram must clearly communicate two sides of ONE node, not two separate robots or processes. No invented features, no portraits, no watermarks.
Keep all other English text unchanged, including title "MOSS Ghost × Reachy Mini", the subtitle, the bottom "One Reachy Mini. One body cell.", and the final footnote. Render the corrected final English artwork at high resolution.
```

## Simplified Chinese localization / refinement prompt

```text
Edit the referenced architecture illustration, preserving its composition, warm paper, restrained navy/blue/terracotta palette, serif editorial typography, subtle butterfly linework, precisely the same realistic Reachy Mini robot, all card positions, and generous whitespace. It is a refinement, not a new layout. Keep Reachy Mini Node on BOTH sides and one physical robot centrally below MOSS Ghost.
Correct the transport annotations and execution-result route:
1. Change the existing "Matrix mesh" label on the lower-left physical robot-to-node route to "Sensing". Change the existing lower-right "Matrix mesh" to "Actions". The lower physical routes are SDK/daemon connections; leave both "SDK / daemon" labels there.
2. Change the label on the arrow from the left input Node to Mindflow from "HostListener / ASR" to "Matrix mesh". Put "Audio via HostListener / ASR" as a small readable host-side annotation just below Mindflow, within the host boundary. Camera notices do NOT pass through ASR.
3. Keep the top right command-route label "Matrix / CTML".
4. Completely remove the dashed execution-results line that starts at the physical robot. Replace it with a secondary thin dashed arrow FROM THE RIGHT OUTPUT NODE back TO SHELL, label "execution results". It must originate at the right Node box, not at the robot or its sensing route. Avoid crossing other lines or text.
Preserve the correct directions of impulses, control, commands, and results across the top.
The diagram must clearly communicate two sides of ONE node, not two separate robots or processes. No invented features, no portraits, no watermarks.
Also produce the Simplified Chinese localization in the EXACT SAME layout, preserving the robot identity and illustration style. Keep product/module/code names in English. Exact text mappings:
Title stays "MOSS Ghost × Reachy Mini".
Subtitle becomes "感知进入，意图输出，形成持续闭环。"
Both Node headings stay "Reachy Mini Node". INPUT becomes "输入"; OUTPUT becomes "输出".
Input lines: "麦克风 PCM", "相机 / 在场信息", "图像通过 look 获取".
Mindflow stays "Mindflow"; descriptions: "感知 · 注意力", "并发信号仲裁". Host-side audio annotation: "语音经 HostListener / ASR".
MOSS Host and MOSS Ghost stay unchanged. Ghost descriptions: "思考 · 表达意图", "持续存在".
Shell stays "Shell"; descriptions: "流式解释 CTML", "调度执行 · 接收结果".
Keep the four precise protocol labels "impulses", "control", "commands", "results".
Left host transport: "Matrix mesh"; right host transport: "Matrix / CTML"; both lower hardware interfaces stay "SDK / daemon".
Lower left route label "感知输入"; lower right route label "动作输出".
Output lines: "body：动作 / 表情", "sound：音频播放", "say：语音输出".
Dashed Node-to-Shell return label: "执行结果".
Caption directly below the central robot: "一台 Reachy Mini，一个躯体 Cell。"
Bottom footnote: "同一节点，双向连接。图像通过 look 按需获取，空闲追踪在本地运行。"
Use crisp well-spaced Simplified Chinese typography that harmonizes with the serif English headings. No garbled characters, do not translate API identifiers, no extra legend or labels.
```
