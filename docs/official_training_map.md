# Official MP3D training-map conversion

This is an independent, privileged **static-map training and reference** data preparation tool.
It never runs from autonomous capture, build, review, or official held-out evaluation.
It deliberately does not satisfy the existing reference-free evaluator's provenance gate.

Use the authorized Matterport3D Habitat archive with the existing
`scripts/prepare_official_mp3d.py` helper, and the original R2R-CE training annotation.
The official formats are documented in
[MP3D data organization](https://github.com/niessner/Matterport/blob/master/data_organization.md)
and [Habitat PathFinder](https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html).

## 完整转换与静态训练验收

在具备 Habitat-Sim 的服务器运行以下命令。先确认 mp3d 目录仅包含完整授权发行版的 90 栋建筑。每栋都要有同名 .house 和 .navmesh。地图输出使用一个新目录。

```bash
python -m cognitive_vln.semantic.official_training_map \
  --scene-root data/scene_datasets \
  --train-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --val-unseen-annotation data/r2r/R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz \
  --output artifacts/mp3d_reconverted

python -m cognitive_vln.static_map prepare \
  --maps artifacts/mp3d_reconverted --out prepared_reconverted
```

train 下保存 61 栋训练图。reference_only/val_unseen 保存 11 栋未见验证图。reference_only/test 保存从 90 栋中扣除前两组得到的 18 栋参考图。这里按发行版补集得到测试建筑，不使用测试任务标注。请勿混入额外场景。未见验证标注只取场景路径。只有训练集做起终点覆盖审计。参考图只用于静态保真评测，禁止用于自主导航评测建图。

三个清单均带 Git revision 和转换协议 official_mp3d_training_map_v3。prepare 拒绝旧图。区域中心和水平尺寸来自分区后的可通行网格，面积为可通行投影面积，不能解释为建筑套内面积。缺少高度和房间类型时保留未知。区域特征只统计最终导出成员。

接近点不使用物体顶部或底部与节点之间的高度差筛选。保留楼层分层、房间分配和地面通行检查。接近点按官方 OBB 水平投影计算，复用 NEAR_M 和最终同名竞争、方向去重及区域重绑定。检查现有节点可停、可通过和路径网格连边。NavMesh 已腐蚀，物体端点不在网格时按配置的机器人半径缩短检查段。该近似无法证明真实表面或视觉可见性。逐栋核对 conversion-audit.json 中的 approach_candidates、exported_approaches、entities_without_approach、removed_by_binding_competition 和 exported_entities_without_region。approach_stages 逐实例列出同房候选、安全节点、水平近邻、直线通行筛选和最终导出数量。approach_outcomes 按最终原因互斥统计。blocked_segment 表示水平近邻均未通过到投影最近点的直线检查，不能据此推断不存在绕行路径。完成后用新目录重新生成文本缓存。

## Training-only sampling

For a training-only run without the reference directories use:

```bash
python -m cognitive_vln.semantic.official_training_map \
  --scene-root data/scene_datasets \
  --train-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --output artifacts/official-training-maps
```

For a 13-building sample add `--sample-scenes 13 --seed 173`. This orders the
training buildings by largest connected NavMesh island area, divides the list
into 13 equal-rank bins, and draws one building per bin using a local RNG.
`sampling.json` records all areas and the selected IDs before conversion. No goals,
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
The map retains the split-specific provenance gate, native topology, region membership,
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
  Same-room approach candidates use geometric proximity. The final map drops
  objects with no node binding after same-name selection. The conversion audit
  records the original count in `entities` and the final counts in
  `exported_entities` and `unbound_entities_removed`.
- Binds official portals only to already verified crossing edges and exports
  semantic relations and high-level route evidence.

Limitations: official OBBs are not reconstructed instance surfaces; image-derived
attributes, ray/semantic-render visibility, captured frames, photo-confirmed
portal evidence and trace-backed full stair-flight records are not generated.
Approach visibility is not asserted; the audit records that it was not verified. Floor bands and OBB-derived
approaches are approximations; compare audit coverage to the real captured maps
before generating training labels. The stock reference-free evaluator continues
to reject these privileged maps. No policy training is performed by this tool.
