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

三个清单均带 Git revision 和转换协议 official_mp3d_training_map_v9。prepare 拒绝旧图。区域中心和水平尺寸来自分区后的可通行网格，面积为可通行投影面积，不能解释为建筑套内面积。缺少高度和房间类型时保留未知。区域特征只统计最终导出成员。

全量转换可指定 `--workers 4` 并行处理独立场景。主进程在每个集合全部完成后按输入顺序发布清单。清单和地图都记录正式导出的导航协议、区域归属和剪枝策略，三个集合须来自同一提交。

同一官方实例可以绑定多个已有几何节点。最近合格点先确定所属区域，再依据实测表面和方向选择主点与备选点。先筛选地面高度与所属地面相差不超过 0.45 米、已连通且允许通行和停车的节点。房间编号只帮助判断楼层，允许选择相邻房间内没有隔墙的点。一般使用房间水平多边形的标高，缺失时才用房间底部标高。物体悬挂高度不充当地面高度。

楼梯间可能只有底部的地面多边形。对于楼梯间、缺少房间或物体高度与房间范围冲突的情况，使用附近可走地面。只考虑比物体底部低至多 3 米或高至多 0.45 米的节点，取距物体中心水平最近的节点高度，等距时取较高的踏步。随后仍执行同样的地面、墙面和安全落点筛选。阶段统计中缺少局部地面时 `floor_y` 为空。

按节点到物体定向包围盒水平投影的最短距离选择。投影内部为零，等距时依次按中心水平距离和节点编号决定。优先检查三米内的节点，找不到合适点时扩大同层搜索，超出三米的参考点单列统计。用 `<scan>_semantic.ply` 中的墙面三角形检查连线，穿墙则排除。若窗户等物体的包围盒被墙挡住，再尝试同一实例朝向室内的实测顶点。

同一扫描的物体表面按 2.5 厘米体素整理，使用建图程序的实测表面筛选、同层同区判断和 35° 方向去重。补点须距实测表面不超过 1.10 米且不穿墙，地面中间有家具或缺口不妨碍关联。所有节点都须安全可停，关联不增加通行边，也不证明视觉可见。最近参考点和所有补点都不能改变实际导航的成功判定。

所有具名地标均尝试绑定，包括门窗、栏杆和楼梯。同名实例竞争后仍可共用最后的合格点。门窗的关联不产生通道，跨区通道仍需真实通行证据。没有合格点的具名地标保留在 `context_landmarks`。墙、天花板、屋顶、普通地面仅用于几何，地毯、壁钟、吊扇等具名物品保留。离线地图使用真实墙面网格，相机建图使用深度观测估算的墙面。

逐栋查看 `conversion-audit.json`。每个候选物体的 `approach_stages` 记录同房、同层、安全和局部候选数量，因墙面落选的节点以及选中节点的距离和表面接触点。`approach_outcomes` 按实例汇总。`exported_entities` 统计已绑定的物体数，`exported_approaches` 统计全部绑定关系。每个实例的 `landings` 按主点、备选点顺序逐点核对，索引中的每一对物体和节点都应与导出一致。重新生成导航图、文本和导航数据索引后，再用 `keypoint_human_pool.py` 构建监督。导航输入只使用 61 栋训练楼和 11 栋未见验证楼。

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
  erosion. All verified islands and detached components are audited separately.
- Applies final-map noun validation and the [MP3D label mapping](https://github.com/niessner/Matterport/blob/master/metadata/category_mapping.tsv).
  Retains known fine classes beyond the detector prompts, matching family names
  such as bath cabinet, and lights explicitly annotated in the lighting group.
  Excludes junk regions and structural or ambiguous annotations. Records original
  synonyms and only unambiguous appearance modifiers present in the label. Room
  features list up to three categories from assigned instances, ordered by core
  status, frequency and name. Audits excluded labels and additional admissions.
  Each eligible annotated instance uses its nearest safe,
  same-storey landing within three metres without crossing a marked wall.
  Several instance IDs may share a landing. Unbound named landmarks remain
  in `context_landmarks`. Only verified geometry edges permit motion.
- Binds official portals only to already verified crossing edges and exports
  semantic relations and high-level route evidence.

Limitations: official OBBs are not reconstructed instance surfaces; image-derived
attributes, ray/semantic-render visibility, captured frames, photo-confirmed
portal evidence and trace-backed full stair-flight records are not generated.
Approach visibility is not asserted; the audit records that it was not verified. Floor bands and OBB-derived
approaches are approximations; compare audit coverage to the real captured maps
before generating training labels. The stock reference-free evaluator continues
to reject these privileged maps. No policy training is performed by this tool.
