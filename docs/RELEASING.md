# Release preparation

GitHub is the canonical code/issue/release home. Use Hugging Face as a demonstration
and discovery surface with a link to the same tagged source revision.
No public repository URL has been configured yet; replace this with verified URLs
only after the owner creates the destinations.

## Gates before public release

1. Verify the migrated implementation, MOSS scaffolding, appearance image and every
   expression/audio asset in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
   Root MIT adoption does not resolve missing upstream permissions.
2. Review current files and Git history for credentials and personal information.
   The local checker only recognizes a few high-confidence secret formats.
   Use a dedicated history scanner as well, and rotate any exposed credentials.
3. Export a clean source snapshot. Third-party motion/audio files are excluded;
   the runtime fetches pinned motion data into the external Hugging Face cache.
   Existing history contains tracked Ghost memories;
   `.gitignore` does not untrack them. Preserve private development history locally.
4. Install/test the exact candidate in a fresh environment. Record the
   [real-device checklist](HARDWARE_TESTING.md), including all NOT RUN items.
5. Set up issue reporting, private vulnerability reporting, branch protection and
   required offline CI on the new GitHub repository. Review workflow changes before
   merging; CI uses no model keys or robot access.
6. Tag the reviewed release, attach honest validation notes and use that same tag
   for the public demo. Never market a simulation smoke test as real-device proof.

## Prepare a public snapshot

Do not copy or push the entire development folder or use `git push --mirror`.
The local `.venv`, runtime logs, credentials, Ghost memories and `.git` are not
release source. Exporting a fresh snapshot also avoids publishing older internal
packages and private records still present in this repository's history.

The source inventory is about 5 MB, including the bilingual architecture illustrations.
Motion recordings are external dependencies: only their upstream revision and
hashes are stored in `configs/emotions.lock.json`. Do not vendor the downloaded
Hugging Face cache or recreate `configs/reachy_mini_emotions` in Git.
`check_publication.py` enforces an 8 MiB source budget in CI to catch accidental
large-file additions. This budget applies to the exported source, not local
virtual environments or existing Git history.

These commands create only local review files. They do not publish anything.
Use a new output path outside the current repository:

```bash
python3 scripts/check_publication.py
python3 scripts/export_public_source.py --output /tmp/reachy-mini-public-review
```

The exporter includes public source, configs, tests, documentation and workspace
scaffolding from tracked/nonignored files. It excludes existing Git history, dated
Ghost journals, personal profiles, runtime data, ignored credentials, custom
network profiles, legacy unused WAV pointers and internal workstream documents. It rejects symlinks and
recognizable secret patterns. `PUBLIC_SOURCE_MANIFEST.json` records hashes of the
exported files; it is an inventory, not a signed attestation.

Inspect the output manually. After confirming provenance and completing its notices,
initialize the exported folder as a separate Git repository. Stage and review its
contents before committing. Run `python3 scripts/check_publication.py --release`
there after Git initialization and staging: the checker uses Git's inventory.
An unresolved provenance marker deliberately blocks release. Do not remove the
marker merely to make the check pass.

Install and test the exported candidate separately so its environment does not
replace the working environment used for hardware integration. Root `main.py`,
`NODE.md`, configs and assets form the runnable node; an installed Python wheel
alone is not the full application bundle. Do not advertise a PyPI installation
workflow until resource packaging and an installed-package test exist.

## Hugging Face plan

This repository is a robot integration, not model weights or a training dataset.
Start with a **Static Space** for a consented real-device video, capability summary,
architecture, installation steps and a link to the tagged GitHub source. Clearly
state that visitors are watching a recording, not remotely driving your robot.

A static Space uses YAML metadata at the start of its own root `README.md`:

```yaml
---
title: Reachy Mini Node
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---
```

This is a configuration example, not a deployed demo. Put presentation assets in a
separate Space repository; do not push the full local development workspace there.
Add the applicable Space-content license only after checking rights. Never embed
model keys, local daemon endpoints, microphone streams or visitor-facing control
credentials in static JavaScript. If an interactive offline demonstration is added
later, label its simulated features precisely. Do not imply the status-only node
simulation can animate the robot or synthesize camera feeds.

A hosted Space does not automatically reach a robot on your private LAN. A future
live-control demo needs explicit authentication, network design and a device
operator; it is a separate engineering project.

Official references: [Space overview](https://huggingface.co/docs/hub/spaces-overview),
[static HTML](https://huggingface.co/docs/hub/spaces-sdks-static),
[configuration](https://huggingface.co/docs/hub/spaces-config-reference).

## Launch material

Publish one 45–60 second video showing a continuous working interaction: user request,
robot response/motion, camera view or tracking, then a single repeatable install/test
command. Use original or licensed music. Caption the exact hardware, software tag
and external services. Avoid cuts that imply lower latency than actually measured.

Suggested description:

> A MOSS body node for Reachy Mini: connect a MOSS Ghost to robot speech, motion,
> perception and media, with an offline mesh smoke test and documented hardware setup.

Suggested discovery topics: `reachy-mini`, `robotics`, `embodied-ai`, `moss`,
`python`, `human-robot-interaction`. Add only supported features to release copy.
Report adoption by successful fresh installs, reproduced demos and useful issues,
as well as stars. Do not add a success badge before a corresponding CI run exists.
