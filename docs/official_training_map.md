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

三个清单均带 Git revision 和转换协议 official_mp3d_training_map_v4。prepare 拒绝旧图。区域中心和水平尺寸来自分区后的可通行网格，面积为可通行投影面积，不能解释为建筑套内面积。缺少高度和房间类型时保留未知。区域特征只统计最终导出成员。

全量转换可指定 `--workers 4` 并行处理独立场景。主进程在每个集合全部完成后按输入顺序发布清单。清单和地图都记录正式导出的导航协议、区域归属和剪枝策略，三个集合须来自同一提交。

接近点沿用正式导出的安全节点检查、按水平距离逐格尝试、主点选择和最终去重。原始 HOUSE 只提供有向包围盒（OBB）。将八个角投影到 XZ 平面，按网格切分投影轮廓，保留每条边的最近投影点、顶点和各段中点。投影内部距离为零。到候选接触点的水平距离须在 `NEAR_M` 内，最近点受阻时可尝试其他格。节点取自同一官方房间的已连通地面，主点按到物体中心的水平距离选择。物体高度不作落点门限。NavMesh 已按机器人半径腐蚀，若接触点不在网格上，检查段按半径缩短。逐格核对通行和已验证连边，保留完整接触距离。

正式导出函数只执行一次节点同名竞争、方向去重、区域重绑定、实测反射检查和同区同层近邻合并。HOUSE 缺少反射检查所需的实测体素、掩膜和深度，OBB 无法提供这些证据。保留原始标注来源，不给接近点添加视觉验证标记。对最终图执行几何、区域双向连通检查，区域特征仅由最终成员计算。

逐栋查看 `conversion-audit.json`。每个物体的 `approach_stages` 依次记录同房、安全、水平近邻、直线通过、节点同名胜出、方向保留与最终接近点数。`alternate_contact` 统计通过其他投影格找到接触点的节点数。`approach_outcomes` 按实例互斥计数，`blocked_segment` 表示没有合格的直线接触段，仍可能有绕行路径。`binding_competition` 与 `nearby_duplicate` 分列，后者的代表及反射记录见 `pruning`。最终物体与接近点总数取 `exported_entities` 和 `exported_approaches`。完成后用新目录重新生成文本缓存。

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
