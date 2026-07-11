# 桃花源记 — 浮层素材清单（v2：纯场景，无书法）

> **原则变更**：全部书法浮层移除。每张浮层必须是具象场景——画面上有具体的物、空间、人。
> 不与粒子系统重复（Ch02 粒子已做花瓣飘落，浮层不再做花瓣飘落）。
> 不与背景图重复（背景已做全景，浮层做特写/局部/不同视角）。

---

## 素材原则

1. **全场景**：无书法、无文字。每张图是具体场景。
2. **不与粒子重复**：粒子层（水流/花瓣/金涌）已提供动态纹理，浮层不重复其内容。
3. **不与背景重复**：背景图是全屏全景，浮层是特写/局部/不同角度。
4. **每章 2-4 张**，每张在叙事中有不可替代的视觉信息。
5. **暗空间光绘**：全部暗底，主体发光。宋人山水/工笔基底，强化光感。

---

## 一、逐章浮层明细

### Ch01 · 缘溪行（2 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 1 | `overlay_boat.png` | "一叶小舟。渔人独坐。注意陶渊明选的人——不是文人、不是官员。一个干活的人。" | 一叶扁舟，渔人独坐船中。舟在画面下部，上方大量留黑。人物渺小——不是英雄，是劳动者。 | ✅ 保留，待确认画风 |
| 2 | `overlay_wuling.png` | "武陵，今天湖南常德一带。山水交错。看这河道——溪水是活的，流动、拐弯、带来未知。" | 武陵山水地势——不是地图，是山水画语言的"地形图"。暗底金色线条勾勒山势与水系，像宋人山水长卷中的远景局部。 | 🔄 替换内容（原为地图风格） |

---

### Ch02 · 桃花林（3 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 3 | `overlay_blossom_close.png` | "注意这个'夹'字。两岸夹着溪水，桃花从远到近压过来。你在船上，头顶是花，脚下水面也是花。" | 一枝桃花特写，从画面边缘伸入。花瓣层叠，半透明内发光。暗底。"压过来"的迫近感。 | ✅ 保留，待确认画风 |
| 4 | `overlay_forest_panorama.png` | "'中无杂树。'一棵别的树都没有。极致的纯粹。大自然不会长成这样——这不是野生桃林。有人种了这些树，种了一百多米。" | 溪岸桃林全景——纵向纵深，两岸全是桃花，从近到远绵延不绝。没有一棵杂树。不是"好看的花海"——是"纯粹到不自然的桃林"，暗藏人工痕迹。 | 🆕 新增 |
| 5 | `overlay_stream_pink.png` | "一个静，一个动。草是静止的鲜绿，花瓣在风里旋转翻飞。溪水倒映着这一切——水也是粉的。" | 低角度水面——暗水之上漂浮粉色花瓣，水波微漾，粉色光在水中折射。不是俯拍"一池花瓣"——是"从水面高度看出去"，能看到对岸暗影。 | ✅ 保留，待确认画风 |

**移除**：`overlay_petals_falling.png` — 粒子系统已在 Canvas 层做花瓣飘落，浮层再做就是重复。

---

### Ch03 · 山洞（3 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 6 | `overlay_distant_light.png` | "'仿佛若有光。'这五个字——不是'有光'，是'仿佛'。一个暧昧的、不确定的、隐约的光点。" | 画面中一点极小的暖光，四周全黑。光斑暧昧——介于"存在"和"幻觉"之间。不是一盏灯，不是一个洞口——就是一个光点。 | ✅ 保留 |
| 7 | `overlay_abandoned_boat.png` | "'便舍船。'渔人把船丢了。没有犹豫——'便'字带过。船是他唯一的家当，他的生计。第一个不可逆的决定。" | 从洞外回望——一叶空舟泊在岸边，山洞入口在画面深处透出微光。船还在，人已不在。船是唯一被光照亮的物体——强调"被留下的"。 | 🆕 新增（替换 `overlay_rock_texture.png`） |
| 8 | `overlay_narrow_passage.png` | "'初极狭，才通人。'刚刚够一个人侧着身子挤进去。岩石贴着胸口和后背——呼吸变得很浅。" | 极窄岩缝——两侧岩壁几乎贴合，仅一线微光从深处渗入。画面被岩石挤压到只剩中间一条窄缝。不是"一条隧道"——是"身体的极限空间"。 | 🆕 新增（替换 `overlay_callig_narrow.png`） |

**移除**：`overlay_rock_texture.png`（抽象纹理，叙事无力）、`overlay_callig_narrow.png`（书法）。

---

### Ch04 · 豁然开朗（2 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 9 | `overlay_fields.png` | "'有良田美池桑竹之属'——良田、美池、桑树、竹子。全部是实用的东西。陶渊明没有描写宫殿琼楼。他描写的是一个运转中的农业村落。" | 良田阡陌纵横，美池倒映天光。暗底暖光——田埂的几何线条在暗调中发光。不是"蓝天绿田"——是"黄昏或黎明，大地被低角度光照亮纹理"。 | ✅ 保留，待确认画风 |
| 10 | `overlay_houses.png` | "这不是仙境。这是一群普通人在过普通的日子。但他们与世隔绝了六百年。" | 整齐排列的农舍——茅草屋顶、土墙。暗夜中窗和门缝透出暖光。不是"古镇旅游照"——是"暗夜中有人在里面生活的房子"。 | ✅ 保留，待确认画风 |

**移除**：`overlay_callig_open.png`（书法。三段式过渡动画已承载"豁然开朗"的视觉冲击）。

---

### Ch05 · 桃花源（4 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 11 | `overlay_farming.png` | "'阡陌交通，鸡犬相闻。'...'其中往来种作。'人们在田间来来往往——没有神仙、没有法术，就是干活。" | 远景/中景，田间小径纵横交错，农人在其中往来耕作。人物渺小，是田园风景的一部分。田间小路在暗底上像发光的脉络。 | ✅ 保留，待确认画风 |
| 12 | `overlay_villagers.png` | "'男女衣着，悉如外人。'这个细节是陶渊明的天才。他们穿的衣服跟外面一样——这就是一群普通人。如果穿秦朝古装，那就是时间冻结的仙境了。" | 几个村民的中景——穿着晋朝普通农家服饰（粗布短褐），在村中走路或交谈。衣服的"普通感"是重点——不是华丽古装，是劳动者的日常穿着。 | 🆕 新增（替换 `overlay_mulberry_bamboo.png`） |
| 13 | `overlay_elder_child.png` | "'黄发垂髫，并怡然自乐。'老人和孩子——都自得其乐。看一个社会好不好，不用看 GDP。就看老人和孩子过得怎么样。" | 老人倚树闲坐或缓步，孩童在旁嬉戏。不是摆拍"天伦之乐"——是日常的、不被镜头注意的自足。暗底暖光，人物不大。 | ✅ 保留 |
| 14 | `overlay_banquet.png` | "但紧接着的反应——'便要还家，设酒杀鸡作食。'不是警惕、不是审问。杀鸡。摆酒。一个陌生人——最高规格。" | 农家简朴宴席——木桌上一只熟鸡、一壶酒、粗碗。暗底暖光。不是"丰盛大餐"——是"真诚的简朴"。食材和器皿的普通感最重要。 | ✅ 保留 |

**移除**：`overlay_mulberry_bamboo.png`（植物，与"衣着"叙事不匹配）、`overlay_callig_village.png`（书法）、`overlay_callig_time.png`（书法）。

---

### Ch06 · 归来（3 张）

| # | 文件名 | 出场时刻 | 画面内容 | 状态 |
|---|--------|---------|---------|------|
| 15 | `overlay_farewell.png` | "'不足为外人道也。'不是'不许说'——是'不值得'。没有威胁、没有要求。只是觉得说了也没什么意义。全篇最无奈、也最温柔的一句话。" | 村落渐远的背影——几间农舍在雾中半隐，或一只正在闭合的柴门。不是"挥手告别"——是"门轻轻关上了"。暖光正在消退，灰蓝正在渗入。 | 🆕 新增（替换 `overlay_callig_return.png`） |
| 16 | `overlay_markers.png` | "渔人一出来就开始做记号。'处处志之'——到处留下标记。那么急切地想抓住这条路。但你越做记号，越证明你已经开始忘了。" | 散落的标记——断枝、石堆——正在被草木吞没。标记物模糊，几乎和荒野融为一体。不是"清晰的路标"——是"即将消失的痕迹"。 | ✅ 保留 |
| 17 | `overlay_forgotten_path.png` | "'后遂无问津者。'从此再没有人去问路了。全篇结束——没有总结、没有抒情、没有'这个故事告诉我们'。" | 空寂的河岸——一条小径通向水边，渡口无人。雾气从水面升起，路径在雾中消失。没有船、没有人、没有"结尾"——只是一个被遗忘的渡口。 | 🆕 新增（替换 `overlay_callig_end.png`） |

**移除**：`overlay_callig_return.png`（书法）、`overlay_callig_end.png`（书法）。

---

## 二、素材汇总

| 状态 | 数量 | 明细 |
|------|------|------|
| ✅ 保留（待确认画风） | 10 | `boat`, `blossom_close`, `stream_pink`, `distant_light`, `fields`, `houses`, `farming`, `elder_child`, `banquet`, `markers` |
| 🔄 替换内容（同名） | 1 | `wuling`（地图→山水地势） |
| 🆕 新增 | 6 | `forest_panorama`, `abandoned_boat`, `narrow_passage`, `villagers`, `farewell`, `forgotten_path` |
| ❌ 移除 | 11 | `petals_falling`, `rock_texture`, `mulberry_bamboo`, `callig_stream`, `callig_forest`, `callig_narrow`, `callig_open`, `callig_village`, `callig_time`, `callig_return`, `callig_end` |

**总计：17 张浮层**（从 22 张精简为 17 张），其中 7 张需要新出图（1 替换 + 6 新增）。

---

## 三、需要新出图的 7 张素材 — AI 提示词

### 通用风格说明

所有图片共享以下要求，不在每张提示词中重复：
- **暗底**：背景为黑色或极暗色调。不存在白底/浅底。
- **发光感**：主体不是被外部光源照亮，而是自身在暗空间中发光。
- **宋人山水/工笔基底**：古典中国绘画风格，但强化明暗对比和光感。
- **人物存在感极弱**：有人物时，人物渺小、剪影化、不出现面部特写。
- **透明背景 PNG**：浮层需要透明背景（除全幅场景外），以便叠加在暗空间舞台上。

---

### 1. `overlay_wuling.png` — Ch01 武陵山水地势

**替换原因**：原图为"地图"风格，示意性线条破坏宋人山水的沉浸感。改为山水画语言的"地形图"。

**内容**：武陵（今湖南常德）山水交错的地势——溪流蜿蜒穿行于群山之间，几条支流汇入主溪。这不是现代地图，而是宋人山水长卷中的"远景地形"——你能看出山势走向、水流路径，但它首先是山水画，其次才是地理信息。

**构图**：俯瞰或高远视角。溪流在画面中蜿蜒如发光的丝带（暗底上的暖金色线条）。群山以皴法渲染，远近层次分明。画面可以被解读为"这是一片山水交错的地域"，但不是用标注和线条来实现。

**色调**：暗蓝灰基底，溪流暖金微光，山体以墨色为主、局部赭石。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese Song dynasty landscape painting, aerial view of a mountainous river region (Wuling, Hunan), winding streams cutting through dark mountains like glowing golden threads, mountains rendered with ink wash texture strokes (cunfa), layered depth from near to far, the terrain readable as geography but painted as art — no map symbols, no labels, no borders. Dark atmospheric background, streams glowing with faint warm gold light, mist between mountain layers. Transparent background (dark edges fading to black). The feeling of looking down at a vast river landscape from a high vantage point." |
| **ZH** | "宋人山水高远视角，武陵（湖南常德）山水交错地势，溪流如发光金线蜿蜒穿行于暗色群山之间。山体以皴法渲染，远近层次分明。不出现地图符号、标注、边界——是山水画，但能看出地形走向。暗底，溪流暖金微光，山间薄雾。透明背景（边缘渐黑）。高远俯瞰感。" |

---

### 2. `overlay_forest_panorama.png` — Ch02 桃林全景

**新增原因**：Ch02 需要一张全景展示"夹岸数百步，中无杂树"的纯粹性。与背景图 `forest.png`（全屏远景）不同，浮层以"河道纵深"视角强调两岸桃花的"夹"和"纯粹无杂"。

**内容**：一条溪流从近处延伸至远方，两岸全是桃花——从近到远，绵延不绝。没有一棵别的树。桃花在暗底上发光，粉色从两岸向中间"夹"紧溪水。水面倒映粉色。纵深感极强——观者仿佛站在溪流起点望向远方。

**构图**：纵向透视——溪流在画面中央或略偏，从下方延伸至远方消失点。两岸桃花层层叠叠向远处收缩。不是"一片粉色"——而是有纵深、有节奏、近大远小。

**色调**：暗基底，桃花粉暖发光，水是暗的但倒映粉光。远处的桃花更朦胧（被雾气柔化）。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese Song dynasty landscape style, a winding stream extending from foreground to distant vanishing point, both banks densely lined with glowing pink peach blossom trees — ONLY peach trees, no other species. The blossoms press in from both sides creating a tunnel-like effect over the water. Pink petals glow against the dark atmospheric background. Strong depth perspective — blossoms large and detailed near, soft and misty in the distance. Water reflects pink light. The feeling is not 'pretty flowers' but 'an unnaturally pure forest — someone planted this.' Dark background, luminous blossoms, transparent edges." |
| **ZH** | "宋人山水风格，溪流从近处延伸至远方消失点，两岸全是桃花——仅桃树，无杂树。桃花在暗底上发光，从两岸向中央'夹'紧溪水，形成隧道般的纵深。近处桃花大而清晰，远处朦胧。水面倒映粉光。不是'好看的花海'——是'纯粹到不自然的桃林，暗示人工种植'。暗底，桃花发光，透明边缘。" |

---

### 3. `overlay_abandoned_boat.png` — Ch03 被弃的空船

**替换原因**：原 `overlay_rock_texture.png` 是抽象岩石纹理，无法承载"便舍船"的情绪重量——渔人放弃了唯一的家当，第一个不可逆的决断。

**内容**：从洞外回望——一叶空舟泊在溪岸边，船中无人。山洞入口在画面深处，隐约透出一线暖光。船是被留下的——它是画面中唯一被微光照亮的物体。周围全是暗的。船很小，洞口的微光更小——两个尺度之间的张力。

**构图**：低角度，船在画面中下部或偏侧。视线越过船，望向深处的洞口微光。船体被来自洞口方向的微光照亮轮廓。大量留黑。

**色调**：极暗——船体深棕近黑，仅轮廓被暖光勾勒。洞口微光暖金。其他全黑。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese ink wash painting style, an empty small fishing boat moored at a dark riverbank, seen from outside a cave entrance. The boat is small and alone — the fisherman has abandoned it. In the deep background, a cave opening emits a tiny point of warm golden light. The boat's edge catches this faint light — the only illuminated object in the scene. Everything else is near-total darkness. The feeling is abandonment, an irreversible decision. Low angle, the boat in lower portion of frame, cave light tiny and distant. Dark background, transparent edges." |
| **ZH** | "宋人水墨风格，一叶空舟泊在暗色溪岸边，洞外回望视角。舟中无人——渔人已弃船而去。画面深处山洞入口透出一线暖金微光。船体轮廓被来自洞口方向的微光勾勒——是画面中唯一被照亮的物体。其余全黑。情绪：不可逆的决断，被留下的东西。低角度，舟在画面下部，洞口微光极小且远。暗底，透明边缘。" |

---

### 4. `overlay_narrow_passage.png` — Ch03 极窄岩缝

**新增原因**：原为书法"初极狭，才通人"。需要一张让人感到"身体被挤压"的场景图。

**内容**：极窄的岩石裂缝——两侧岩壁几乎贴合，仅中间一线微光从深处渗入。岩壁表面湿润，微光在粗糙表面上反射。空间感极度压缩——观者感到肩膀和胸口被岩石贴着。不是"一条隧道"——是"刚刚够一个人侧身挤进去的缝"。

**构图**：竖构图或窄幅——画面本身就是"窄"的。岩壁占画面左右两侧绝大部分，中间一条细长的光亮缝隙。缝隙在深处微微弯曲，看不到尽头——暗示"复行数十步"。

**色调**：岩壁深灰近黑，湿痕微光（极淡的暖色反射）。缝隙深处的光暖金偏白。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese ink painting aesthetic, an extremely narrow rock crevice — two dark rock walls pressing in from both sides, leaving only a thin vertical slit of faint warm light in the center. The rock surfaces are dark, slightly wet, catching minimal light reflections. The space feels claustrophobic — barely wide enough for one person to squeeze through sideways. The light at the far end is ambiguous and distant. Not a tunnel — a crack in the mountain. Strong vertical composition, the frame itself feels compressed. Near total darkness on the rock faces, a thread of warm gold-white light in the crevice. Transparent/dark background." |
| **ZH** | "水墨质感，极窄岩缝——两侧暗色岩壁几乎贴合，中间仅一线微光渗入。岩壁深灰近黑，表面微湿，极淡暖色反光。极度压迫的空间感——刚刚够一人侧身挤入。不是隧道——是山体的裂缝。竖构图，画面本身被压窄。岩壁近全黑，缝隙深处暖金偏白微光。透明/暗背景。" |

---

### 5. `overlay_villagers.png` — Ch05 村民衣着

**替换原因**：原 `overlay_mulberry_bamboo.png` 是桑树竹子，但口播在讲"男女衣着，悉如外人"（衣服）。必须改为展示"穿普通衣服的普通人"。

**内容**：几个村民的中景——穿着晋朝农家日常服饰（粗布短褐，非丝绸长袍），在村中走路或站着交谈。衣服的普通感是核心——不是华丽的、不是"古人cosplay"、不是秦朝古装。就是普通劳动者穿着耐脏的粗布衣服。人物不是肖像——面部不要成为焦点。

**构图**：中景，人物在画面中偏下，上部留黑。2-3人即可，不需要人群。人物之间有自然的距离——在交谈，但没有刻意看向镜头。

**色调**：暗底，人物被暖光照亮轮廓。衣服的粗布纹理可见——褐色、灰色、暗蓝。暖光来自画面外（仿佛村里某处有灯火）。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese genre painting style (Fengsu Hua), medium shot of 2-3 villagers in a rural settlement, wearing simple everyday Jin dynasty peasant clothing — coarse hemp or cotton short robes in earth brown, grey, and dark blue tones. These are working people, not nobles — the clothes are plain, practical, slightly worn. They stand or walk naturally, in quiet conversation. No one looks at the viewer. The ordinariness of the clothing is the entire point. Dark background, figures lit by warm ambient light from off-frame (as if from a nearby house), their silhouettes softly glowing against the darkness. Not a portrait — the faces are not the focus. Transparent background at edges." |
| **ZH** | "中国古代风俗画风格，2-3个村民中景，穿着晋朝普通农家服饰——粗布短褐，褐色/灰色/暗蓝色调。劳动者日常穿着，朴素、实用、微旧。人物自然站立或行走交谈，不看镜头。衣服的'普通感'是核心——不是华丽古装，不是cosplay。暗底，人物被画面外的暖光照亮轮廓，在暗背景上柔和发光。不是肖像——面部不是焦点。透明边缘。" |

---

### 6. `overlay_farewell.png` — Ch06 不足为外人道也

**新增原因**：原为书法"不足为外人道也"。需要一张传达"温柔的拒绝/无奈的关门"的场景。

**内容**：一扇半掩的柴门——正在被轻轻合上。门缝中透出暖光，门外已是灰蓝的暗。不是"砰地关上"——是"轻轻带了一下"。或者：从村中向外看的视角——几间农舍在薄雾中渐远，暖光在消退，灰蓝在渗透。核心情绪是"不值得说"——温柔的、无奈的、不强求的。

**构图**：柴门方案——门占画面中央，半掩状态，门缝中是暖光（村里的生活还在继续），门外是黑暗（渔人即将回到的世界）。或村落渐远方案——低角度，村落轮廓在雾气中半隐，暖光渐弱。

**色调**：暖金（门缝/村落）正在被灰蓝（门外/雾气）侵蚀。两种色调的交界处是画面的情绪锚点。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese ink wash painting aesthetic, a rustic wooden gate half-closed, being gently pulled shut. Through the narrow gap, warm golden light spills from inside — life continuing within. Outside the gate, everything fades into grey-blue darkness and mist. The gate is not slamming shut — it's being softly, reluctantly closed. The key emotion is 'it's not worth telling outsiders' — gentle, helpless, not harsh. The boundary between warm light (inside) and cool darkness (outside) is the emotional anchor. Dark background, glowing light through the gap, mist encroaching from the edges. Transparent background." |
| **ZH** | "宋人水墨意境，一扇柴门半掩，正在被轻轻合上。门缝中暖金灯光溢出——里面的生活仍在继续。门外，一切正消融为灰蓝暗色和雾气。不是'砰地关上'——是轻轻地、无奈地合拢。核心情绪：'不值得对外人说'——温柔、无奈、不强求。暖光与冷暗的交界处是情绪锚点。暗底，门缝透光，边缘雾气侵入。透明背景。" |

---

### 7. `overlay_forgotten_path.png` — Ch06 后遂无问津者

**新增原因**：原为书法"后遂无问津者"。需要一张传达"被遗忘/无人再来"的场景。

**内容**：空寂的河岸渡口——一条小径通向水边，渡口无人。没有船。没有脚印。雾气从水面升起，小径在雾中消失。这可能是任何一条溪流的任何一处河岸——但没有人再从这里出发去寻找什么了。"问津"的字面意思是"询问渡口"——画面就是一个无人可问的渡口。

**构图**：水平构图。水面在画面上部或中部，雾气从水面垂落。一条小径从画面下方延伸至水边，在雾中渐隐。渡口可能有一根朽木桩或一块踏脚石——曾经有人使用的痕迹，但已被苔藓覆盖。

**色调**：灰蓝+灰白雾。极暗。唯一的光是水面微弱的反光（没有明确光源，只是"蒙蒙亮"）。没有暖色——金色已燃尽。

| | Prompt |
|---|--------|
| **EN** | "Ancient Chinese ink wash landscape, an empty riverbank ferry crossing — a narrow path leading to the water's edge and disappearing into dense mist. No boat. No footprints. No person. A weathered wooden post or stepping stone at the crossing point, covered in moss — evidence that people once came here, long ago. Mist rises from the water, swallowing everything. The path fades into nothing. Grey-blue and pale grey tones, extremely dark atmosphere. A faint diffuse glow on the water surface — no clear light source, just the last remnant of light. No warm tones — all gold has burned out. The feeling is finality without drama — a place that has been forgotten. Transparent/dark background." |
| **ZH** | "宋人水墨山水，空寂的河岸渡口——一条小径通向水边，在浓雾中消失。无船、无脚印、无人。渡口处有一根被苔藓覆盖的朽木桩或踏脚石——曾经有人来过，很久以前。雾气从水面升起，吞没一切。小径消失在雾中。灰蓝+灰白色调，极暗。水面有极微弱的漫反射光——没有明确光源，最后的余光。无暖色——金色已燃尽。情绪：不戏剧化的终结，一个被遗忘的地方。透明/暗背景。" |

---

## 四、保留但需确认画风的 10 张

以下图片保留使用，但需人类工程师确认其画风符合"暗空间光绘"基准。如果当前图片是明亮/白底/写实风格，则需重新出图。

| # | 文件名 | 章 | 检查点 |
|---|--------|----|--------|
| 1 | `overlay_boat.png` | Ch01 | 暗底？小舟是发光轮廓还是明亮写实？人物是剪影还是可见细节？ |
| 2 | `overlay_blossom_close.png` | Ch02 | 暗底？花瓣是内发光还是普通粉色？ |
| 3 | `overlay_stream_pink.png` | Ch02 | 暗底水面？花瓣是发光点还是普通粉色块？ |
| 4 | `overlay_distant_light.png` | Ch03 | 是否只有一个光点？还是画了很多东西？越简洁越有力 |
| 5 | `overlay_fields.png` | Ch04 | 暗底暖光黄昏/黎明？还是蓝天绿田白日？ |
| 6 | `overlay_houses.png` | Ch04 | 暗夜暖窗？还是白天明亮古镇？ |
| 7 | `overlay_farming.png` | Ch05 | 暗底暖光？人物极小？ |
| 8 | `overlay_elder_child.png` | Ch05 | 自然不摆拍？暗底暖光？人物不过大？ |
| 9 | `overlay_banquet.png` | Ch05 | 简朴感？暗底暖光？不是丰盛大餐？ |
| 10 | `overlay_markers.png` | Ch06 | 标记模糊/即将消失？还是清晰的人造物？ |

---

## 五、从 JSONL 移除的 11 张

以下文件不再被任何剧本引用，可从 pil-image.jsonl 中移除注册：

```
overlay_petals_falling.png    — 粒子系统已做花瓣飘落，重复
overlay_rock_texture.png      — 抽象纹理，替换为 abandoned_boat
overlay_mulberry_bamboo.png   — 植物，替换为 villagers
overlay_callig_stream.png     — 书法，全部移除
overlay_callig_forest.png     — 书法，全部移除
overlay_callig_narrow.png     — 书法，全部移除
overlay_callig_open.png       — 书法，全部移除
overlay_callig_village.png    — 书法，全部移除
overlay_callig_time.png       — 书法，全部移除
overlay_callig_return.png     — 书法，全部移除
overlay_callig_end.png        — 书法，全部移除
```

---

## 六、连带改动

1. **6 章剧本** — 所有 `overlay_callig_*`、`overlay_petals_falling`、`overlay_rock_texture`、`overlay_mulberry_bamboo` 的 locator 引用需更新为新文件名
2. **pil-image.jsonl** — 移除 11 张废弃图片的注册，新增 6 张图片的注册
3. **`overlay_wuling.png`** — 文件名不变，但图片内容替换，JSONL 中的 description 需更新

---

## 七、视频素材清单（v3 新增）

桃花源记的核心命题是"连续动画"——但当前 6 章全部是静态图。视频素材在以下位置能大幅提升动态感。

### 视频原则

1. **暗底**：与图片素材一致，黑色或极暗背景
2. **循环无痕**：所有视频为无缝循环，时长 8-15 秒，首尾帧自然衔接
3. **无声**：视频不包含音频轨，BGM 由独立的音频通道控制
4. **主体发光**：画面中的主体在暗空间中自发光，不是被外部光源照亮
5. **慢速**：全部视频为慢动作/延时感，每分钟帧数低，配合古典节奏
6. **格式**：MP4 (H.264)，1080p，8-15s 循环

---

### V1. Ch01 缘溪行 — 溪水流淌（背景视频）

**用途**：章首背景视频，替代 `stream.png`。溪水从近到远、从右向左缓缓流过。

**定位**：`set_background_video locator="local-video://workspace-assets/stream_flow.mp4"`

**画面**：低角度溪水——暗色水面从画面右下流向左下，水面有极微弱的月光/天光反射。两岸暗影压边。水流缓慢但持续——"缘溪行"的节奏就是水流的速度。

**构图**：低角度水平构图。水面占画面 60%，上方是暗色远岸轮廓。水流方向从左下到右下（渔人逆流而上，水从远处流来）。

**色调**：极暗蓝灰基底。水面一线微弱的蓝白反光。无暖色。

| | Prompt |
|---|--------|
| **EN** | "A seamless looping video, 10 seconds. Low-angle view of a dark mountain stream flowing slowly from upper-left to lower-right. The water surface catches faint moonlight or skylight — subtle blue-white reflections on an otherwise near-black surface. Dark silhouettes of riverbanks frame the edges. The mood is calm, solitary, the beginning of a journey. Extremely dark palette — deep indigo and charcoal, with only the thinnest silver-blue glints on moving water. Slow motion. 1080p. No camera movement. Dark background throughout. Cinematic but understated." |
| **ZH** | "10秒无缝循环视频。低角度暗色溪水从左上缓缓流向右下。水面有极微弱的月光/天光反射——暗蓝白微光在近乎全黑的水面上。两岸暗影压边。情绪：宁静、孤独、旅程的开始。极暗调——深靛蓝+炭黑，仅水面有极淡的银蓝微光。慢动作。1080p。无镜头运动。全暗背景。电影感但克制。" |

---

### V2. Ch02 桃花林 — 花瓣飘落（浮层视频）

**用途**："落英缤纷"——全文最视觉化的四个字，必须是动态的。浮层视频在光晕前景飘落。

**定位**：`append_overlay_videos locator="local-video://workspace-assets/petals_falling.mp4"`

**画面**：从画面顶部缓缓飘落粉色花瓣，在暗空间中旋转、飘荡。花瓣自身发出柔和的粉暖光——不是"被照亮的花瓣"，是"发光的花瓣"。背景全黑透明。花瓣密度从稀疏到中等，不要铺满——留出"空气感"。飘落速度慢，每片花瓣有自己的旋转节奏。

**构图**：竖屏比例（适合浮层）。花瓣从上方进入，飘落至下方退出。画面上部花瓣多（刚落下），下部渐稀。无地面——花瓣消失于暗空间底部。

**色调**：暗黑背景（透明）。花瓣粉白-桃红，自身发光——暖粉内发光 + 边缘微透。不是"粉色物件在暗底上"——是"花瓣在黑暗中发出粉光"。

| | Prompt |
|---|--------|
| **EN** | "A seamless looping video, 12 seconds. Gentle pink-white peach blossom petals falling slowly through complete darkness, as if glowing from within. Each petal rotates at its own pace, drifting and swaying. Sparse to medium density — enough to feel the 'falling petals' but not so dense it becomes a snowstorm. The petals emit soft warm pink luminescence — they are the only light source against total black background. Vertical composition (portrait ratio for overlay use). No ground visible — petals emerge from top and fade into darkness at bottom. Slow, hypnotic, poetic. Transparent/black background. 1080p." |
| **ZH** | "12秒无缝循环视频。粉白桃红色花瓣在完全黑暗中缓缓飘落，花瓣自身发出柔和的暖粉光——是黑暗中唯一的光源。每片花瓣有自己的旋转速度，飘荡摇摆。密度稀疏到中等——有'落英缤纷'的感觉但不是暴风雪。竖构图（适合浮层）。花瓣从上方进入，在底部渐隐于暗空间。无地面。缓慢、催眠、诗意。透明/黑色背景。1080p。" |

---

### V3. Ch03 山洞 — 洞穴微光呼吸（背景视频）

**用途**：章首背景视频，替代 `cave.png`。极暗的洞穴内部，远处有一个微光点在呼吸——"山有小口，仿佛若有光"。

**定位**：`set_background_video locator="local-video://workspace-assets/cave_light.mp4"`

**画面**：几乎全黑的画面。画面深处（中央偏上）有一个极小的暖色光点——缓慢呼吸（明暗交替，周期约 5-6 秒）。光点周围有极淡的光晕扩散。其余 95% 的画面全黑或近黑——暗示洞穴岩壁的微弱纹理。不是"能看清的洞穴"——是"几乎看不清的黑暗，只有远处一点光"。

**构图**：全屏。光点位置固定（中央偏上，约 1/3 处）。不需要镜头运动——固定画面。

**色调**：97% 纯黑 + 3% 暖金微光。光点暖金偏白。光晕极淡。无任何其他颜色。

| | Prompt |
|---|--------|
| **EN** | "A seamless looping video, 10 seconds. Near-total darkness — a cave interior where 97% of the frame is pure black. In the distance (centered, slightly above midpoint), a tiny warm golden-white point of light breathes slowly — brightening and dimming over a 5-6 second cycle. The light is ambiguous: not a clear cave opening, not a lantern — just 'as if there is light' (仿佛若有光). Faintest warm glow diffusion around the light point. Subtle charcoal-textured rock walls barely visible at the very edges. Fixed frame, no movement. Extremely dark, mysterious, inviting and threatening at once. 1080p." |
| **ZH** | "10秒无缝循环视频。几乎全黑——洞穴内部，画面 97% 纯黑。画面深处（中央偏上）一个极小的暖金偏白光点缓慢呼吸——5-6秒周期明暗交替。光是暧昧的：不是清晰的洞口、不是灯笼——就只是'仿佛有光'。光点周围极淡暖光晕扩散。画面极边缘有勉强可见的炭黑岩壁纹理。固定画面，无运动。极暗、神秘、诱惑与威胁并存。1080p。" |

---

### V4. Ch05 桃花源 — 田园慢航拍（背景视频）

**用途**：章首背景视频，替代 `village.png`。"土地平旷，屋舍俨然"——让桃花源真正"活"起来。

**定位**：`set_background_video locator="local-video://workspace-assets/village_life.mp4"`

**画面**：极缓慢的航拍/平移——暗调黄昏或黎明，一片平坦的农田上分布着几间农舍。田间小径发光如脉络。农舍窗户透出暖光。远处有极淡的晨雾/暮霭。镜头极其缓慢地从左向右平移。画面中可能有一两个极小的人影在田间——但不明显，融入风景。

**构图**：水平全景感。地面占画面 65%，天空（暗调）占 35%。地平线在画面下方 1/3 处。镜头缓慢平移，速度低到几乎不易察觉。

**色调**：暗底。大地深赭+暗绿（田野），暖金（窗光+田埂发光线条），灰蓝（天空+远雾）。整体暗暖。不是"蓝天绿田"——是"黄昏/黎明，暗调中的暖金点"。

| | Prompt |
|---|--------|
| **EN** | "A seamless looping video, 15 seconds. Extremely slow panoramic drift over a flat agricultural landscape at dusk or dawn — dark earthy tones with warm golden glimmers. A few simple farmhouses with warm amber light glowing from their windows. Field paths criss-cross the land like faint luminous veins. Distant mist softens the horizon. One or two tiny figures may be present in the fields — barely noticeable, blending into the landscape. The camera drifts so slowly from left to right it is almost imperceptible — the feeling of looking at a living painting. Dark warm palette — deep umber, muted green, warm gold, grey-blue mist. No bright sky. 1080p." |
| **ZH** | "15秒无缝循环视频。极缓慢的航拍/平移——黄昏或黎明时分的平坦田野，暗调暖金微光。几间农舍窗户透出暖琥珀光。田间小径如发光脉络交错。远处薄雾柔化地平线。可能有一两个极小人影在田间——几乎不可见，融入风景。镜头极慢从左向右平移，慢到几乎不易察觉——一幅活着的水墨画。暗暖调——深赭、暗绿、暖金、灰蓝雾。无明亮天空。1080p。" |

---

### 视频素材汇总

| # | 文件名 | 章 | 类型 | 时长 | 定位 |
|---|--------|----|------|------|------|
| V1 | `stream_flow.mp4` | Ch01 | 背景视频 | 10s | 替代 `stream.png` |
| V2 | `petals_falling.mp4` | Ch02 | 浮层视频 | 12s | "落英缤纷"动态花瓣 |
| V3 | `cave_light.mp4` | Ch03 | 背景视频 | 10s | 替代 `cave.png`，呼吸光点 |
| V4 | `village_life.mp4` | Ch05 | 背景视频 | 15s | 替代 `village.png`，田园慢航拍 |

---

*版本 v3。2026-07-01。新增视频素材清单，光灵已移除。*
