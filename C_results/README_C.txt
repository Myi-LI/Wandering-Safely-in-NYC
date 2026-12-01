C 部分：路线模型、结果与 D2 交接
运行日期：2026-11-22

1. 范围与交付
已完成 workplan 第 3 节主分析：3 个训练折 × 3 组起终点 × 2 个时段，共 18 个场景，每场景保留 shortest、all_day、time_adjusted，合计 54 条路线记录。同路记录按不同 route_id 保留。
results/route_summary.csv：路线长度、绕路百分比、是否与最短路或全天路线相同、所选 alpha、参考强度、两套训练期暴露值。
results/route_edges.csv：实际行走方向的有序街段；edge_order 从 1 开始；完整使用街段，length_used_km 等于原始 length_km。from_node、to_node 记录行走方向，source_key 保留源表 key。
results/routes.geojson：EPSG:4326，经纬度顺序；54 个 LineString，与表按 route_id 对齐。
results/scenarios.csv：18 个场景定义，可交 D2；detour_cap=0.2 表示最多多走 20%。
results/candidate_scan.csv：包含基线 alpha=0 和 7 个扫描值、暴露、可行性与去重标志。
results/validation_checks.csv：54 条路线的连通性、长度、上限、无重复街段与几何端点检查。
results/run_metadata.json：输入文件 SHA256、大小、包版本与运行设定。
results/route_preview.png：F3 周末凌晨三组起终点路线预览，灰色为周边路网。
run_c_routes.py：可复跑脚本。

2. 模型方法（可用于报告）
以 modeling_streets_v1.gpkg 的 segments 图层构建无向多重图，以 u、v 为节点端点，保留平行街段及其 segment_id、源 key。统一采用 length_km 作为长度。对 F1、F2、F3 分别仅使用对应训练折评分。将 Robbery 和 Felony assault 各赋 0.5 权重，加权平均得到街段每公里强度；街段暴露为强度乘以街段公里数。全天评分 eb_rate 在每折、街段、罪名的 8 个时段中一致，检查一致后去重使用。指定时段使用 time_adjusted_eb_rate，不重复乘时段系数。
先用 Dijkstra 取得距离最短路线，再分别以全天和时段评分使用代价 L + alpha * E / R 生成候选，R 为全网长度加权的街段强度中位数。alpha 扫描 0.25、0.5、1、2、4、8、16，并纳入最短路作为 alpha=0 候选。按有序 segment_id 去重，只保留长度不超过最短路 1.20 倍的候选，选取该评分下总暴露最低者；暴露相同先选较短路线，再按街段编号稳定决胜。若无更优可行候选，保留最短路。该方案是候选扫描方法，不保证找到所有满足长度约束的路径中的全局最优解。
几何按实际走向排列并拼接，检查端点间隙小于 0.1 米，再使用 WGS84 UTM 18N 逆变换导出经纬度。

3. 首轮核验与主要结果
F3 × 上西区 × 周末凌晨：最短路 1.195559 km，20% 上限 1.434670 km；全天和时段备选相同，均为 1.432992 km，增加约 237.43 米，绕路 19.8596%。指定时段的训练期年化加权暴露由 9.455355 降至 3.398327，下降约 64.06%。
18 个场景中，每类备选均有 10 个场景偏离最短路、8 个场景保持最短路。全天备选和时段备选在 17 个场景中相同；唯一不同为 F2 × 下城 × 工作日下午，该场景时段评分下相对最短路的暴露下降约 31.14%，全天备选约下降 31.01%。
F3 × 周末凌晨：中城三条路线相同，长度约 1.266233 km；下城备选约 1.603618 km，绕路 16.7563%，指定时段训练评分暴露下降约 44.95%。

4. 计量解释与 D2 接口
本交付的暴露是训练期评分导出的年化、罪名等权加权指标，不是实际留出期报案数，也不是一次出行发生犯罪的概率。权重之和为 1；若另采用两个罪名各权重 1，所有暴露数值变为两倍，但本模型的归一化代价和路线选择不变。
all_day_annualized_exposure：同一条固定路线按全天强度评分。
time_adjusted_annualized_exposure：同一条固定路线按该场景时段强度评分，尚未乘留出年日历时段份额。
time_adjusted_exposure_per_km：后一项除以路线公里数。
F1/F2/F3 的留出年分别是 2023/2024/2025。D2 可使用 scenarios.csv 和 route_summary.csv 关联 route_edges.csv，再按 fold、segment_id、is_weekend、time_period 关联 D1 的 holdout_counts.csv。观察计数每条路线内每街段只计一次；普通两罪名合计与这里的 0.5/0.5 加权指标应分列标识。没有使用留出期数据选路。
主分析未做 D1 的计数验证或 D2 的 10% 绕路、六类罪名权重敏感性；这些属于 workplan 的后续分工。

5. 复跑
环境：Python 3；pandas、numpy、networkx、matplotlib。完整包版本见 results/run_metadata.json。
从项目根目录运行：
python C_results/run_c_routes.py --root . --out C_results/results
脚本递归定位 modeling_streets_v1.gpkg 与 b1_b2_time_adjusted_scores.csv，请确保根目录下每种输入只有所需版本。
脚本直接读取 SQLite/GeoPackage 和标准二维 LineString WKB，不依赖 GeoPandas；只支持本次已验证的 EPSG:32618 图层与 11,667 条街段，输入不符合时会终止检查。
当前 IDE 为 GitHub Remote Repositories 虚拟目录，运行产物先保存在 /private/tmp/nyc_c_delivery；复制到实际本地项目后可正常复跑。若产物写入 IDE 的本地缓存，仍需由用户在源代码管理中检查、提交，不能视为已推送到 GitHub。
