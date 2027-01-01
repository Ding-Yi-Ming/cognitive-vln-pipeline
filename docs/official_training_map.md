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

离线物体绑定使用 `mp3d_object_ground_surface_v10`。用 `requirements-sim.txt` 中的 Numba 加速同一墙面网格上的批量相交检查。结构墙来自 `<scan>_semantic.ply` 的真实三角面。程序不加载相机图像，不检验视角、表面朝向或可见性，不要求物体与节点之间的地面连续可走。

先为每个实例确定一份共用的地面证据。用实际表面顶点的高度下界和周围 NavMesh 栅格比较，计入物体到地面的水平间距和高度差。沿用 0.45 米的地面高度容差。若底部低于最低可走地面且低到没有任何现有节点能匹配，只使用正好落在最低地面容差内的实测顶点。物体整体低于该范围时不强行绑定。搜索覆盖家具下方的网格缺口，比较重叠楼层时检查隔墙的台阶，必要时扩大范围到门外。节点不参与生成地面样本。坡地和楼梯允许相邻高度连续变化，范围限定在局部地面。审计中的 `support_y` 和 `support_range` 记录推断结果，`floor_y` 记录最终主点的实际标高。高悬物、跨层结构或缺失网格仍需人工复核。

在同一地面上筛选已连通、允许通行和停车的已有节点，按到实测表面最近的无穿墙水平距离排序。最近顶点被墙遮挡时继续搜索其他实测顶点。3 米仅用于首轮加速，范围内找不到合格落点时扩大同层搜索。1.10 米内保留多方向候选，按原有 35° 去重。没有近点时保留最近的合规参考点。跨开放区域边界允许多个绑定点，物体归属跟随最终主点。连线中间有家具不影响关联。绑定不增加通行边，也不改变导航成功判定。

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
