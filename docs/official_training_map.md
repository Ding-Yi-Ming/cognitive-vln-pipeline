# Official MP3D training-map conversion

This is an independent, privileged **training-only** data preparation tool.
It never runs from autonomous capture, build, review, or official held-out evaluation.
It deliberately does not satisfy the existing reference-free evaluator's provenance gate.

Use the authorized Matterport3D Habitat archive with the existing
`scripts/prepare_official_mp3d.py` helper, and the original R2R-CE training annotation.
The official formats are documented in
[MP3D data organization](https://github.com/niessner/Matterport/blob/master/data_organization.md)
and [Habitat PathFinder](https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html).

Run in the existing simulation Python environment:

```bash
python -m cognitive_vln.semantic.official_training_map \
  --scene-root data/scene_datasets \
  --train-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --output artifacts/official-training-maps
```

For the 10/3 experiment add `--sample-scenes 13 --seed 173`. This orders the
training buildings by largest connected NavMesh island area, divides the list
into 13 equal-rank bins, and draws one building per bin using a local RNG.
`sampling.json` records all areas and the selected IDs before conversion. The
IP-HME manifest builder samples one validation building from each of three
area bands and checks that the sampled conversion is complete. No goals,
instructions, object counts or coverage scores participate in the draw.

Alternatively, repeat `--scene <training-scene-id>` to specify buildings.
Omit both options to convert every scene present in the training annotation. The output must be new/empty.
Some Habitat archives use `H - -` for an unnamed house. In that case the
converter takes the scan ID from the matching `<scan>/<scan>.house` path.
An explicit house name that differs from the training scene still fails.
No target positions or instructions are used to construct geometry; training
episode endpoints are used only in a final coverage audit. Keep the test split
and its maps outside the training input directory. The filename check is a guard,
not authentication of the annotation contents; use the original official train file.

Each scene exports `map.json` in the same schema-7 compact navigation protocol
as the captured maps, plus a separate `conversion-audit.json` and top-level manifest.
The map retains the training-only provenance gate, native topology, region membership,
landmark geometry (`landmark_extent`) and geometric approach candidates. It does not
carry historical views, review/confidence fields or raw observation evidence. The
conversion audit (including official levels and coverage) is stored separately, not
as model input. Generate fresh maps for each new experiment. The converter:

- Reads .house room labels, horizontal polygons, object OBBs, categories, room
  memberships, official levels and portals; rotates MP3D Z-up into Habitat Y-up.
  Invalid OBBs and excluded labels are separately audited; annotated polygons
  take priority over enclosing boxes.
- Rasterizes actual NavMesh triangles with separate height bands; requires
  bidirectional no-sliding Pathfinder steps for cell edges. Reuses Floor,
  geometry, refresh_dimensions and rebuild_route_graph. No duplicate radius
  erosion. Retains the largest verified component of the largest NavMesh island;
  dropped components and unmatched training endpoints are reported.
- Applies final-map noun validation and the [MP3D label mapping](https://github.com/niessner/Matterport/blob/master/metadata/category_mapping.tsv).
  Retains known fine classes beyond the detector prompts, matching family names
  such as bath cabinet, and lights explicitly annotated in the lighting group.
  Excludes junk regions and structural or ambiguous annotations. Records original
  synonyms and only unambiguous appearance modifiers present in the label. Room
  features list up to three categories from assigned instances, ordered by core
  status, frequency and name. Audits excluded labels and additional admissions.
  Retains known objects even without a nearby node. Same-room approach candidates
  use geometric proximity, not a fabricated RGB-D or visual proof.
- Binds official portals only to already verified crossing edges and exports
  semantic relations and high-level route evidence.

Limitations: official OBBs are not reconstructed instance surfaces; image-derived
attributes, ray/semantic-render visibility, captured frames, photo-confirmed
portal evidence and trace-backed full stair-flight records are not generated.
Approach visibility is not asserted; the audit records that it was not verified. Floor bands and OBB-derived
approaches are approximations; compare audit coverage to the real captured maps
before generating training labels. The stock reference-free evaluator continues
to reject these privileged maps. No policy training is performed by this tool.
