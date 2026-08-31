from force_predictor import ForcePredictor
import pandas as pd
import os


def clear_screen():
    """娓呭睆鍑芥暟"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """鎵撳嵃鏍囬"""
    print("=" * 50)
    print("        馃 AI鍔涘?奸娴嬬郴缁?")
    print("=" * 50)
    print()


def single_prediction(predictor):
    """鍗曚釜棰勬祴"""
    print("\n--- 鍗曚釜鏁版嵁棰勬祴 ---")
    try:
        H = float(input("璇疯緭鍏ュ帤搴? H: "))
        S1 = float(input("璇疯緭鍏ラ潰绉? S1: "))
        S2 = float(input("璇疯緭鍏ラ潰绉? S2: "))

        print("\n姝ｅ湪棰勬祴...")
        force = predictor.predict(H=H, S1=S1, S2=S2)

        print("\n" + "=" * 30)
        print(f"馃搳 杈撳叆鍙傛暟:")
        print(f"   鍘氬害 H = {H}")
        print(f"   闈㈢Н S1 = {S1}")
        print(f"   闈㈢Н S2 = {S2}")
        print(f"\n馃幆 棰勬祴缁撴灉:")
        print(f"   鏈?澶у姏 Force = {force:.2f}")
        print("=" * 30)

    except ValueError:
        print("鉂? 杈撳叆閿欒锛佽杈撳叆鏁板瓧銆?")
    except Exception as e:
        print(f"鉂? 棰勬祴鍑洪敊: {e}")


def batch_prediction(predictor):
    """鎵归噺棰勬祴"""
    print("\n--- 鎵归噺鏁版嵁棰勬祴 ---")
    print("璇峰噯澶囦竴涓狤xcel鏂囦欢锛屽寘鍚? H, S1, S2 涓夊垪")

    file_path = input("璇疯緭鍏xcel鏂囦欢璺緞: ").strip('"').strip("'")

    if not os.path.exists(file_path):
        print(f"鉂? 鏂囦欢涓嶅瓨鍦?: {file_path}")
        return

    try:
        # 璇诲彇鏁版嵁
        new_data = pd.read_excel(file_path)
        print(f"\n璇诲彇鍒? {len(new_data)} 鏉℃暟鎹?")

        # 妫?鏌ュ垪鍚?
        required_cols = ['H', 'S1', 'S2']
        missing_cols = [col for col in required_cols if col not in new_data.columns]

        if missing_cols:
            print(f"鉂? 缂哄皯鍒?: {missing_cols}")
            print(f"   鏂囦欢涓殑鍒?: {list(new_data.columns)}")
            return

        # 鎵归噺棰勬祴
        results = predictor.batch_predict(new_data)

        # 淇濆瓨缁撴灉
        output_file = file_path.replace('.xlsx', '_棰勬祴缁撴灉.xlsx')
        results.to_excel(output_file, index=False)
        print(f"\n鉁? 棰勬祴瀹屾垚锛佺粨鏋滃凡淇濆瓨鍒?: {output_file}")

        # 鏄剧ず鍓嶅嚑涓粨鏋?
        print("\n鍏ㄩ儴棰勬祴缁撴灉:")
        print(results[['H', 'S1', 'S2', 'Predicted_Force']])

    except Exception as e:
        print(f"鉂? 鎵归噺棰勬祴鍑洪敊: {e}")


def manual_input_batch(predictor):
    """鎵嬪姩杈撳叆澶氱粍鏁版嵁"""
    print("\n--- 鎵嬪姩杈撳叆澶氱粍鏁版嵁 ---")

    data_list = []
    while True:
        try:
            print(f"\n绗? {len(data_list) + 1} 缁勬暟鎹?:")
            H = float(input("  H = "))
            S1 = float(input("  S1 = "))
            S2 = float(input("  S2 = "))
            data_list.append({'H': H, 'S1': S1, 'S2': S2})

            more = input("\n缁х画娣诲姞鏁版嵁锛?(y/n): ").lower()
            if more != 'y':
                break

        except ValueError:
            print("鉂? 璇疯緭鍏ユ湁鏁堢殑鏁板瓧锛?")

    if data_list:
        # 鍒涘缓DataFrame骞堕娴?
        df = pd.DataFrame(data_list)
        results = predictor.batch_predict(df)

        print("\n" + "=" * 50)
        print("棰勬祴缁撴灉:")
        print(results.to_string(index=False))
        print("=" * 50)

        # 璇㈤棶鏄惁淇濆瓨
        save = input("\n鏄惁淇濆瓨缁撴灉鍒癊xcel锛?(y/n): ").lower()
        if save == 'y':
            output_file = 'manual_predictions.xlsx'
            results.to_excel(output_file, index=False)
            print(f"鉁? 宸蹭繚瀛樺埌: {output_file}")


def show_model_info(predictor):
    """鏄剧ず妯″瀷淇℃伅"""
    print("\n--- 妯″瀷淇℃伅 ---")
    print(f"褰撳墠浣跨敤妯″瀷: {predictor.best_model_name}")
    print(f"鐗瑰緛鍒?: {predictor.feature_cols}")
    print(f"鐩爣鍒?: {predictor.target_col}")

    if hasattr(predictor, 'results_df'):
        print("\n鎵?鏈夋ā鍨嬫?ц兘瀵规瘮:")
        print(predictor.results_df.to_string(index=False))


def main():
    """涓荤▼搴?"""
    # 閰嶇疆鏂囦欢璺緞
    MODEL_PATH = r'force_prediction_model.pkl'
    DATA_PATH = r'shuju.xlsx'

    # 鍔犺浇妯″瀷
    print_header()
    print("姝ｅ湪鍔犺浇妯″瀷...")

    try:
        predictor = ForcePredictor(DATA_PATH)
        predictor.load_model(MODEL_PATH)
        print(f"鉁? 妯″瀷鍔犺浇鎴愬姛锛佷娇鐢ㄧ殑鏄?: {predictor.best_model_name}")
    except Exception as e:
        print(f"鉂? 妯″瀷鍔犺浇澶辫触: {e}")
        print("\n璇风‘淇?:")
        print(f"1. 妯″瀷鏂囦欢瀛樺湪: {MODEL_PATH}")
        print(f"2. 鏁版嵁鏂囦欢瀛樺湪: {DATA_PATH}")
        input("\n鎸夊洖杞﹂敭閫?鍑?...")
        return

    # 涓昏彍鍗曞惊鐜?
    while True:
        print("\n" + "-" * 40)
        print("璇烽?夋嫨鍔熻兘:")
        print("1. 馃幆 棰勬祴鍗曚釜鏁版嵁")
        print("2. 馃搳 鎵归噺棰勬祴锛圗xcel鏂囦欢锛?")
        print("3. 鉁忥笍  鎵嬪姩杈撳叆澶氱粍鏁版嵁")
        print("4. 鈩癸笍  鏌ョ湅妯″瀷淇?4鎭?")
        print("5. 馃毆 閫?鍑?")
        print("-" * 40)

        choice = input("\n璇疯緭鍏ラ?夐」 (1-5): ").strip()

        if choice == '1':
            single_prediction(predictor)
        elif choice == '2':
            batch_prediction(predictor)
        elif choice == '3':
            manual_input_batch(predictor)
        elif choice == '4':
            show_model_info(predictor)
        elif choice == '5':
            print("\n馃憢 鍐嶈锛?")
            break
        else:
            print("鉂? 鏃犳晥閫夐」锛岃閲嶆柊閫夋嫨")

        if choice in ['1', '2', '3', '4']:
            input("\n鎸夊洖杞﹂敭缁х画...")


if __name__ == "__main__":
    main()