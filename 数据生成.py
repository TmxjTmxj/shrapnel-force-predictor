import numpy as np
import pandas as pd


def generate_shrapnel_data():
    """
    生成200组弹片训练数据，按照4:3:3比例分配：
    - 重叠区（图二和图一共有范围）：80组
    - 图一独有区（仅图一有，图二无）：60组
    - 图二边缘区（图二范围边缘）：60组
    """
    # --------------------------
    # 请根据实际图一和图二范围修改以下参数
    # --------------------------
    # 图二已有数据范围（示例，需替换为实际值）
    fig2_thickness = [0.3, 0.6]  # 图二厚度范围(mm)
    fig2_angle = [8, 20]  # 图二角度范围(°)
    fig2_distance = [0.3, 0.8]  # 图二距离范围(mm)

    # 图一检测数据范围（示例，需替换为实际值）
    fig1_thickness = [0.25, 0.45]  # 图一厚度范围(mm)
    fig1_angle = [5, 12]  # 图一角度范围(°)
    fig1_distance = [0.2, 0.5]  # 图一距离范围(mm)
    # --------------------------

    # 1. 计算重叠区范围（图二和图一的交集）
    overlap_thickness = [
        max(fig1_thickness[0], fig2_thickness[0]),
        min(fig1_thickness[1], fig2_thickness[1])
    ]
    overlap_angle = [
        max(fig1_angle[0], fig2_angle[0]),
        min(fig1_angle[1], fig2_angle[1])
    ]
    overlap_distance = [
        max(fig1_distance[0], fig2_distance[0]),
        min(fig1_distance[1], fig2_distance[1])
    ]

    # 2. 生成重叠区数据（80组）- 强化共有规律
    overlap_data = []
    for _ in range(80):
        thickness = np.round(np.random.uniform(overlap_thickness[0], overlap_thickness[1]), 2)
        angle1 = np.round(np.random.uniform(overlap_angle[0], overlap_angle[1]), 1)
        distance1 = np.round(np.random.uniform(overlap_distance[0], overlap_distance[1]), 2)
        angle2 = np.round(np.random.uniform(overlap_angle[0], overlap_angle[1]), 1)
        distance2 = np.round(np.random.uniform(overlap_distance[0], overlap_distance[1]), 2)
        overlap_data.append([thickness, angle1, distance1, angle2, distance2])

    # 3. 生成图一独有区数据（60组）- 针对性覆盖检测范围
    fig1_unique_data = []
    for _ in range(60):
        # 确保参数在图一范围内但不在图二范围内
        while True:
            thickness = np.round(np.random.uniform(fig1_thickness[0], fig1_thickness[1]), 2)
            angle1 = np.round(np.random.uniform(fig1_angle[0], fig1_angle[1]), 1)
            distance1 = np.round(np.random.uniform(fig1_distance[0], fig1_distance[1]), 2)

            # 检查是否在图二范围外
            if (thickness < fig2_thickness[0] or thickness > fig2_thickness[1]) or \
                    (angle1 < fig2_angle[0] or angle1 > fig2_angle[1]) or \
                    (distance1 < fig2_distance[0] or distance1 > fig2_distance[1]):
                break

        angle2 = np.round(np.random.uniform(fig1_angle[0], fig1_angle[1]), 1)
        distance2 = np.round(np.random.uniform(fig1_distance[0], fig1_distance[1]), 2)
        fig1_unique_data.append([thickness, angle1, distance1, angle2, distance2])

    # 4. 生成图二边缘区数据（60组）- 强化已有训练基础的边缘
    fig2_edge_data = []
    edge_ratio = 0.2  # 取图二范围边缘20%区域
    for _ in range(60):
        # 厚度取边缘
        if np.random.random() < 0.5:
            thickness = np.round(np.random.uniform(fig2_thickness[0],
                                                   fig2_thickness[0] + edge_ratio * (
                                                               fig2_thickness[1] - fig2_thickness[0])), 2)
        else:
            thickness = np.round(
                np.random.uniform(fig2_thickness[1] - edge_ratio * (fig2_thickness[1] - fig2_thickness[0]),
                                  fig2_thickness[1]), 2)

        # 角度取边缘
        if np.random.random() < 0.5:
            angle1 = np.round(np.random.uniform(fig2_angle[0],
                                                fig2_angle[0] + edge_ratio * (fig2_angle[1] - fig2_angle[0])), 1)
        else:
            angle1 = np.round(np.random.uniform(fig2_angle[1] - edge_ratio * (fig2_angle[1] - fig2_angle[0]),
                                                fig2_angle[1]), 1)

        # 距离取边缘
        if np.random.random() < 0.5:
            distance1 = np.round(np.random.uniform(fig2_distance[0],
                                                   fig2_distance[0] + edge_ratio * (
                                                               fig2_distance[1] - fig2_distance[0])), 2)
        else:
            distance1 = np.round(
                np.random.uniform(fig2_distance[1] - edge_ratio * (fig2_distance[1] - fig2_distance[0]),
                                  fig2_distance[1]), 2)

        angle2 = np.round(np.random.uniform(fig2_angle[0], fig2_angle[1]), 1)
        distance2 = np.round(np.random.uniform(fig2_distance[0], fig2_distance[1]), 2)
        fig2_edge_data.append([thickness, angle1, distance1, angle2, distance2])

    # 合并所有数据并创建DataFrame
    all_data = overlap_data + fig1_unique_data + fig2_edge_data
    df = pd.DataFrame(all_data, columns=[
        '厚度(mm)', '1角度(°)', '1距离(mm)', '2角度(°)', '2距离(mm)'
    ])

    # 打乱顺序
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


# 生成200组数据
training_data = generate_shrapnel_data()

# 保存为Excel文件
training_data.to_excel('shrapnel_training_data_200.xlsx', index=False)
print("已生成200组训练数据，保存为 'shrapnel_training_data_200.xlsx'")
print("数据分布：")
print(f"重叠区（图二和图一共用范围）：80组")
print(f"图一独有区（仅图一有）：60组")
print(f"图二边缘区（图二范围边缘）：60组")
