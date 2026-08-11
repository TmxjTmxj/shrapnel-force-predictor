from force_predictor import ForcePredictor
import pandas as pd
import os


def clear_screen():
    """清屏函数"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """打印标题"""
    print("=" * 50)
    print("        🤖 AI力�?�预测系�?")
    print("=" * 50)
    print()


def single_prediction(predictor):
    """单个预测"""
    print("\n--- 单个数据预测 ---")
    try:
        H = float(input("请输入厚�? H: "))
        S1 = float(input("请输入面�? S1: "))
        S2 = float(input("请输入面�? S2: "))

        print("\n正在预测...")
        force = predictor.predict(H=H, S1=S1, S2=S2)

        print("\n" + "=" * 30)
        print(f"📊 输入参数:")
        print(f"   厚度 H = {H}")
        print(f"   面积 S1 = {S1}")
        print(f"   面积 S2 = {S2}")
        print(f"\n🎯 预测结果:")
        print(f"   �?大力 Force = {force:.2f}")
        print("=" * 30)

    except ValueError:
        print("�? 输入错误！请输入数字�?")
    except Exception as e:
        print(f"�? 预测出错: {e}")


def batch_prediction(predictor):
    """批量预测"""
    print("\n--- 批量数据预测 ---")
    print("请准备一个Excel文件，包�? H, S1, S2 三列")

    file_path = input("请输入Excel文件路径: ").strip('"').strip("'")

    if not os.path.exists(file_path):
        print(f"�? 文件不存�?: {file_path}")
        return

    try:
        # 读取数据
        new_data = pd.read_excel(file_path)
        print(f"\n读取�? {len(new_data)} 条数�?")

        # �?查列�?
        required_cols = ['H', 'S1', 'S2']
        missing_cols = [col for col in required_cols if col not in new_data.columns]

        if missing_cols:
            print(f"�? 缺少�?: {missing_cols}")
            print(f"   文件中的�?: {list(new_data.columns)}")
            return

        # 批量预测
        results = predictor.batch_predict(new_data)

        # 保存结果
        output_file = file_path.replace('.xlsx', '_预测结果.xlsx')
        results.to_excel(output_file, index=False)
        print(f"\n�? 预测完成！结果已保存�?: {output_file}")

        # 显示前几个结�?
        print("\n全部预测结果:")
        print(results[['H', 'S1', 'S2', 'Predicted_Force']])

    except Exception as e:
        print(f"�? 批量预测出错: {e}")


def manual_input_batch(predictor):
    """手动输入多组数据"""
    print("\n--- 手动输入多组数据 ---")

    data_list = []
    while True:
        try:
            print(f"\n�? {len(data_list) + 1} 组数�?:")
            H = float(input("  H = "))
            S1 = float(input("  S1 = "))
            S2 = float(input("  S2 = "))
            data_list.append({'H': H, 'S1': S1, 'S2': S2})

            more = input("\n继续添加数据�?(y/n): ").lower()
            if more != 'y':
                break

        except ValueError:
            print("�? 请输入有效的数字�?")

    if data_list:
        # 创建DataFrame并预�?
        df = pd.DataFrame(data_list)
        results = predictor.batch_predict(df)

        print("\n" + "=" * 50)
        print("预测结果:")
        print(results.to_string(index=False))
        print("=" * 50)

        # 询问是否保存
        save = input("\n是否保存结果到Excel�?(y/n): ").lower()
        if save == 'y':
            output_file = 'manual_predictions.xlsx'
            results.to_excel(output_file, index=False)
            print(f"�? 已保存到: {output_file}")


def show_model_info(predictor):
    """显示模型信息"""
    print("\n--- 模型信息 ---")
    print(f"当前使用模型: {predictor.best_model_name}")
    print(f"特征�?: {predictor.feature_cols}")
    print(f"目标�?: {predictor.target_col}")

    if hasattr(predictor, 'results_df'):
        print("\n�?有模型�?�能对比:")
        print(predictor.results_df.to_string(index=False))


def main():
    """主程�?"""
    # 配置文件路径
    MODEL_PATH = r'force_prediction_model.pkl'
    DATA_PATH = r'shuju.xlsx'

    # 加载模型
    print_header()
    print("正在加载模型...")

    try:
        predictor = ForcePredictor(DATA_PATH)
        predictor.load_model(MODEL_PATH)
        print(f"�? 模型加载成功！使用的�?: {predictor.best_model_name}")
    except Exception as e:
        print(f"�? 模型加载失败: {e}")
        print("\n请确�?:")
        print(f"1. 模型文件存在: {MODEL_PATH}")
        print(f"2. 数据文件存在: {DATA_PATH}")
        input("\n按回车键�?�?...")
        return

    # 主菜单循�?
    while True:
        print("\n" + "-" * 40)
        print("请�?�择功能:")
        print("1. 🎯 预测单个数据")
        print("2. 📊 批量预测（Excel文件�?")
        print("3. ✏️  手动输入多组数据")
        print("4. ℹ️  查看模型�?4�?")
        print("5. 🚪 �?�?")
        print("-" * 40)

        choice = input("\n请输入�?�项 (1-5): ").strip()

        if choice == '1':
            single_prediction(predictor)
        elif choice == '2':
            batch_prediction(predictor)
        elif choice == '3':
            manual_input_batch(predictor)
        elif choice == '4':
            show_model_info(predictor)
        elif choice == '5':
            print("\n👋 再见�?")
            break
        else:
            print("�? 无效选项，请重新选择")

        if choice in ['1', '2', '3', '4']:
            input("\n按回车键继续...")


if __name__ == "__main__":
    main()