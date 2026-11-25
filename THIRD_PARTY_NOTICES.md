# Third-party provenance

The root MIT license covers project-owned contributions. It does not replace
licenses on imported material or establish ownership of third-party work.

| Material | Evidence currently available | Release action |
| --- | --- | --- |
| Hardware implementation migrated from `aivi/lynn-project`, revision `1317b1f2` | Attribution recorded by the original repository README; source license not included here | Confirm redistribution permission and preserve original copyright/license notices |
| External emotion recordings (not bundled) | Official `pollen-robotics/reachy-mini-emotions-library`, revision `85dd1b4e12b0dcb67119e495c44022e2b62c91cf`; its README declares Apache-2.0 | Download from upstream into the external HF cache; preserve upstream notices; `configs/emotions.lock.json` records hashes of all 81 previously used motions |
| `assets/appearance.png` | Bundled appearance image; no provenance record | Confirm authorship and redistribution rights |
| MOSS workspace scaffolding in `.moss/` | Framework-oriented templates; source license not recorded | Verify template provenance and retain applicable notices |
| Python dependencies in `uv.lock` | Packages are resolved from package indexes | Dependencies retain their own licenses; audit the locked distributions before binary redistribution |

**Publication status: provenance review pending.** This file is an inventory of
unresolved evidence, not a completed legal clearance or an upstream license.
Do not mark these items resolved until source links, versions, license text and
attributions are recorded here. Keep exact copies of required upstream notices.

Music fetched at runtime is user content and is not relicensed by this project.
Use original or explicitly licensed audio for demos and publish only consented
camera footage. Project and product names remain their owners' marks.

## External emotion assets

The recordings are fetched from the [official pinned dataset revision](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library/tree/85dd1b4e12b0dcb67119e495c44022e2b62c91cf).
All 81 downloaded motion files were verified byte-for-byte against the previously
bundled recordings. The pinned dataset README declares Apache-2.0 and is retained
in the external cache. Motion files, duplicate descriptions and audio are not
included in this repository or its public export. Runtime prefetch excludes audio.
Later dataset revisions resample motions; changing the pin requires separate review.

## Runtime local detection

The local face-box adapter calls the pinned Reachy Mini SDK's YuNet detector.
Model weights are not bundled or relicensed in this repository. The SDK fetches
its pinned revision from the [official model repository](https://huggingface.co/pollen-robotics/face_detection_yunet_2026may)
and caches it. Preserve the model's own terms if redistributing weights separately.

## Source-only preparation branch

Third-party motion/audio files are excluded from the public inventory. The
migrated implementation, scaffolding and appearance image still require the
provenance review above. Pushing a preparation branch to the existing internal
remote is not a completed public release or clearance of those items.
